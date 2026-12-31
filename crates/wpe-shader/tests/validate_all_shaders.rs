use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ahash::AHashMap;
use serde_json::Value;
use wpe_core::{default_assets_dir, default_workshop_dir, AssetResolver};
use wpe_shader::{transpile, transpile_cached, ShaderDiskCache, ShaderInput};

fn find_glslang_validator() -> Option<PathBuf> {
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate = dir.join("glslangValidator");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    for p in ["/usr/bin/glslangValidator", "/usr/local/bin/glslangValidator"] {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

/// Compile BOTH vertex + fragment stages AND link them together in one `glslangValidator -l` call.
fn validate_glsl_pair(
    validator: &Path,
    tmp_dir: &Path,
    seq: usize,
    vert: &str,
    frag: &str,
) -> Result<(), String> {
    let vpath = tmp_dir.join(format!("s_{seq}.vert"));
    let fpath = tmp_dir.join(format!("s_{seq}.frag"));
    std::fs::write(&vpath, vert).map_err(|e| format!("write vert failed: {e}"))?;
    std::fs::write(&fpath, frag).map_err(|e| format!("write frag failed: {e}"))?;

    let output = Command::new(validator)
        .arg("-l")
        .arg(&vpath)
        .arg(&fpath)
        .output()
        .map_err(|e| format!("failed to run glslangValidator -l: {e}"))?;

    let _ = std::fs::remove_file(&vpath);
    let _ = std::fs::remove_file(&fpath);

    if output.status.success() {
        Ok(())
    } else {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("{stdout}{stderr}"))
    }
}

fn collect_material_shader_uses(resolver: &AssetResolver) -> Vec<(String, AHashMap<String, i32>)> {
    let mut results = Vec::new();
    let mut json_paths: BTreeSet<String> = BTreeSet::new();

    for pkg in &resolver.pkgs {
        for f in pkg.list_files() {
            if f.ends_with(".json") {
                json_paths.insert(f.to_string());
            }
        }
    }
    collect_loose_files(&resolver.root_dir, &resolver.root_dir, &mut |rel| {
        if rel.ends_with(".json") {
            json_paths.insert(rel.to_string());
        }
    });

    for path in json_paths {
        if let Ok(content) = resolver.read_string(&path) {
            let clean = wpe_core::strip_bom(&content);
            if let Ok(val) = serde_json::from_str::<Value>(clean) {
                extract_passes_from_json(&val, &mut results);
            }
        }
    }
    results
}

fn extract_passes_from_json(val: &Value, out: &mut Vec<(String, AHashMap<String, i32>)>) {
    match val {
        Value::Object(map) => {
            if let Some(passes) = map.get("passes").and_then(|v| v.as_array()) {
                for pass in passes {
                    if let Some(shader) = pass.get("shader").and_then(|v| v.as_str()) {
                        let mut combos = AHashMap::new();
                        if let Some(cobj) = pass.get("combos").and_then(|v| v.as_object()) {
                            for (k, cv) in cobj {
                                if let Some(n) = cv.as_i64() {
                                    combos.insert(k.clone(), n as i32);
                                } else if let Some(b) = cv.as_bool() {
                                    combos.insert(k.clone(), if b { 1 } else { 0 });
                                }
                            }
                        }
                        out.push((shader.to_string(), combos));
                    }
                }
            }
            for v in map.values() {
                extract_passes_from_json(v, out);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                extract_passes_from_json(v, out);
            }
        }
        _ => {}
    }
}

fn collect_loose_files(base: &Path, dir: &Path, cb: &mut impl FnMut(&str)) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_loose_files(base, &p, cb);
        } else if let Ok(rel) = p.strip_prefix(base) {
            if let Some(s) = rel.to_str() {
                cb(&s.replace('\\', "/"));
            }
        }
    }
}

fn resolve_shader_pair(resolver: &AssetResolver, shader_name: &str) -> Option<(String, String)> {
    let norm = shader_name.replace('\\', "/");
    let norm = norm.trim_start_matches('/');
    let base = norm.strip_prefix("shaders/").unwrap_or(norm);
    let vert_candidates = [
        format!("shaders/{base}.vert"),
        format!("{base}.vert"),
        format!("shaders/effects/{base}.vert"),
    ];
    let frag_candidates = [
        format!("shaders/{base}.frag"),
        format!("{base}.frag"),
        format!("shaders/effects/{base}.frag"),
    ];
    let v = vert_candidates
        .iter()
        .find_map(|c| resolver.read_string(c).ok())?;
    let f = frag_candidates
        .iter()
        .find_map(|c| resolver.read_string(c).ok())?;
    Some((v, f))
}

struct ValidationJob {
    label: String,
    is_builtin: bool,
    vertex_glsl: String,
    fragment_glsl: String,
}

#[test]
fn test_all_workshop_and_builtin_shaders_compile() {
    let Some(validator) = find_glslang_validator() else {
        eprintln!("skipping validate_all_shaders: glslangValidator not found on system");
        return;
    };
    let workshop_dir = default_workshop_dir();
    let assets_dir = default_assets_dir();
    if !workshop_dir.is_dir() || !assets_dir.is_dir() {
        eprintln!(
            "skipping validate_all_shaders: Steam Workshop/assets dirs not found ({}, {})",
            workshop_dir.display(),
            assets_dir.display()
        );
        return;
    }

    let mut workshop_scenes = 0usize;
    let mut static_count = 0usize;
    let mut jobs: Vec<ValidationJob> = Vec::new();
    let mut transpile_failures: Vec<String> = Vec::new();

    let mut scene_dirs: Vec<PathBuf> = std::fs::read_dir(&workshop_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    scene_dirs.sort();

    for scene_dir in &scene_dirs {
        let scene_id = scene_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        let Ok(resolver) = AssetResolver::new(scene_dir.clone(), None, assets_dir.clone()) else {
            continue;
        };

        let mut shader_bases: BTreeSet<String> = BTreeSet::new();
        for pkg in &resolver.pkgs {
            for f in pkg.list_files() {
                if let Some(stem) = f.strip_suffix(".frag") {
                    shader_bases.insert(stem.to_string());
                } else if let Some(stem) = f.strip_suffix(".vert") {
                    shader_bases.insert(stem.to_string());
                }
            }
        }
        collect_loose_files(scene_dir, scene_dir, &mut |rel| {
            if let Some(stem) = rel.strip_suffix(".frag") {
                shader_bases.insert(stem.to_string());
            } else if let Some(stem) = rel.strip_suffix(".vert") {
                shader_bases.insert(stem.to_string());
            }
        });

        let mat_uses = collect_material_shader_uses(&resolver);
        if !shader_bases.is_empty() || !mat_uses.is_empty() {
            workshop_scenes += 1;
        }

        let mut tested_keys: BTreeSet<(String, Vec<(String, i32)>)> = BTreeSet::new();

        for (sname, combos) in mat_uses {
            let mut sorted: Vec<(String, i32)> =
                combos.iter().map(|(k, &v)| (k.clone(), v)).collect();
            sorted.sort();
            if !tested_keys.insert((sname.clone(), sorted)) {
                continue;
            }
            let Some((vsrc, fsrc)) = resolve_shader_pair(&resolver, &sname) else {
                continue;
            };
            let input = ShaderInput {
                shader_name: &sname,
                vertex_src: &vsrc,
                fragment_src: &fsrc,
                combos: &combos,
                tex_formats: [0; 9],
            };
            match transpile(&input, Some(&resolver)) {
                Ok(out) => {
                    if out.deps.is_static() {
                        static_count += 1;
                    }
                    jobs.push(ValidationJob {
                        label: format!("WORKSHOP {scene_id} :: {sname} (combos={combos:?})"),
                        is_builtin: false,
                        vertex_glsl: out.vertex_glsl,
                        fragment_glsl: out.fragment_glsl,
                    });
                }
                Err(e) => {
                    transpile_failures.push(format!("WORKSHOP {scene_id} :: {sname} err: {e}"));
                }
            }
        }

        for base in shader_bases {
            let short = base.strip_prefix("shaders/").unwrap_or(&base).to_string();
            if !tested_keys.insert((short.clone(), Vec::new())) {
                continue;
            }
            let Some((vsrc, fsrc)) = resolve_shader_pair(&resolver, &short) else {
                continue;
            };
            let empty_combos = AHashMap::new();
            let input = ShaderInput {
                shader_name: &short,
                vertex_src: &vsrc,
                fragment_src: &fsrc,
                combos: &empty_combos,
                tex_formats: [0; 9],
            };
            match transpile(&input, Some(&resolver)) {
                Ok(out) => {
                    if out.deps.is_static() {
                        static_count += 1;
                    }
                    jobs.push(ValidationJob {
                        label: format!("WORKSHOP {scene_id} :: {short} (default)"),
                        is_builtin: false,
                        vertex_glsl: out.vertex_glsl,
                        fragment_glsl: out.fragment_glsl,
                    });
                }
                Err(e) => {
                    transpile_failures.push(format!("WORKSHOP {scene_id} :: {short} err: {e}"));
                }
            }
        }
    }

    // Built-in WE shaders
    let builtin_resolver =
        AssetResolver::new(assets_dir.clone(), None, assets_dir.clone()).unwrap();
    let builtin_shaders_dir = assets_dir.join("shaders");
    let mut builtin_names: BTreeSet<String> = BTreeSet::new();
    for ent in std::fs::read_dir(&builtin_shaders_dir).unwrap().flatten() {
        let p = ent.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("frag") {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                let vert_p = builtin_shaders_dir.join(format!("{stem}.vert"));
                if vert_p.is_file() {
                    builtin_names.insert(stem.to_string());
                }
            }
        }
    }

    for name in &builtin_names {
        // Skip geometry-shader-dependent particle pairs when testing vert+frag only
        if name == "flatpoint" || name == "genericparticle" || name == "genericropeparticle" {
            continue;
        }
        let Some((vsrc, fsrc)) = resolve_shader_pair(&builtin_resolver, name) else {
            continue;
        };
        let combos = AHashMap::new();
        let input = ShaderInput {
            shader_name: name,
            vertex_src: &vsrc,
            fragment_src: &fsrc,
            combos: &combos,
            tex_formats: [0; 9],
        };
        match transpile(&input, Some(&builtin_resolver)) {
            Ok(out) => {
                jobs.push(ValidationJob {
                    label: format!("BUILTIN {name}"),
                    is_builtin: true,
                    vertex_glsl: out.vertex_glsl,
                    fragment_glsl: out.fragment_glsl,
                });
            }
            Err(e) => {
                transpile_failures.push(format!("BUILTIN {name} err: {e}"));
            }
        }
    }

    // Also test all built-in WE effect shaders under assets/effects/<name>/shaders/effects/
    let effects_dir = assets_dir.join("effects");
    if effects_dir.is_dir() {
        let mut eff_dirs: Vec<PathBuf> = std::fs::read_dir(&effects_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        eff_dirs.sort();
        for eff_dir in eff_dirs {
            let eff_shaders = eff_dir.join("shaders").join("effects");
            if !eff_shaders.is_dir() {
                continue;
            }
            let eff_name = eff_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("effect");
            let eff_resolver =
                AssetResolver::new(eff_dir.clone(), None, assets_dir.clone()).unwrap();
            let mut frags: Vec<PathBuf> = std::fs::read_dir(&eff_shaders)
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("frag"))
                .collect();
            frags.sort();
            for fp in frags {
                let vp = fp.with_extension("vert");
                if !vp.is_file() {
                    continue;
                }
                let stem = fp.file_stem().and_then(|s| s.to_str()).unwrap_or("shader");
                let Ok(vsrc) = std::fs::read_to_string(&vp) else {
                    continue;
                };
                let Ok(fsrc) = std::fs::read_to_string(&fp) else {
                    continue;
                };
                let combos = AHashMap::new();
                let sname = format!("effects/{eff_name}/{stem}");
                let input = ShaderInput {
                    shader_name: &sname,
                    vertex_src: &vsrc,
                    fragment_src: &fsrc,
                    combos: &combos,
                    tex_formats: [0; 9],
                };
                match transpile(&input, Some(&eff_resolver)) {
                    Ok(out) => {
                        jobs.push(ValidationJob {
                            label: format!("BUILTIN_EFFECT {sname}"),
                            is_builtin: true,
                            vertex_glsl: out.vertex_glsl,
                            fragment_glsl: out.fragment_glsl,
                        });
                    }
                    Err(e) => {
                        transpile_failures.push(format!("BUILTIN_EFFECT {sname} err: {e}"));
                    }
                }
            }
        }
    }

    let tmp_dir = std::env::temp_dir().join(format!("wpe_shader_val_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let workshop_total = jobs.iter().filter(|j| !j.is_builtin).count();
    let builtin_total = jobs.iter().filter(|j| j.is_builtin).count();
    let workshop_passed = AtomicUsize::new(0);
    let builtin_passed = AtomicUsize::new(0);
    let next_idx = AtomicUsize::new(0);
    let ws_failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let bi_failures: Mutex<Vec<String>> = Mutex::new(Vec::new());

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);

    std::thread::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs.len() {
                    break;
                }
                let job = &jobs[idx];
                match validate_glsl_pair(
                    &validator,
                    &tmp_dir,
                    idx,
                    &job.vertex_glsl,
                    &job.fragment_glsl,
                ) {
                    Ok(()) => {
                        if job.is_builtin {
                            builtin_passed.fetch_add(1, Ordering::Relaxed);
                        } else {
                            workshop_passed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Err(err) => {
                        let msg = format!("{}\n{err}", job.label);
                        if job.is_builtin {
                            bi_failures.lock().unwrap().push(msg);
                        } else {
                            ws_failures.lock().unwrap().push(msg);
                        }
                    }
                }
            });
        }
    });

    let _ = std::fs::remove_dir_all(&tmp_dir);

    let ws_pass = workshop_passed.load(Ordering::Relaxed);
    let bi_pass = builtin_passed.load(Ordering::Relaxed);
    let ws_fail = ws_failures.into_inner().unwrap();
    let bi_fail = bi_failures.into_inner().unwrap();

    println!(
        "\n=== wpe-shader validation summary ===\n\
         Workshop scenes scanned: {workshop_scenes}\n\
         Workshop shader pairs:   {ws_pass}/{workshop_total} passed ({static_count} static)\n\
         Built-in shader pairs:   {bi_pass}/{builtin_total} passed\n"
    );

    if !transpile_failures.is_empty() {
        println!("--- Transpile failures ({}) ---", transpile_failures.len());
        for f in &transpile_failures {
            println!("{f}\n");
        }
    }
    if !ws_fail.is_empty() {
        println!("--- WORKSHOP failures ({}) ---", ws_fail.len());
        for f in &ws_fail {
            println!("{f}\n");
        }
    }
    if !bi_fail.is_empty() {
        println!("--- BUILTIN failures ({}) ---", bi_fail.len());
        for f in &bi_fail {
            println!("{f}\n");
        }
    }

    assert!(transpile_failures.is_empty(), "transpile errors occurred");
    assert!(
        ws_fail.is_empty(),
        "{} workshop shader pairs failed validation ({ws_pass}/{workshop_total} passed)",
        ws_fail.len()
    );
    assert!(
        bi_fail.is_empty(),
        "{} built-in shader pairs failed validation ({bi_pass}/{builtin_total} passed)",
        bi_fail.len()
    );
}

#[test]
fn test_disk_cache_roundtrip() {
    let tmp = std::env::temp_dir().join(format!("wpe_shader_cache_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache = ShaderDiskCache::new(tmp.clone());

    let combos = AHashMap::new();
    let input = ShaderInput {
        shader_name: "cache_test",
        vertex_src: "attribute vec3 a_Position; attribute vec2 a_TexCoord; varying vec2 v_TexCoord; void main() { gl_Position = vec4(a_Position, 1.0); v_TexCoord = a_TexCoord; }",
        fragment_src: "uniform sampler2D g_Texture0; varying vec2 v_TexCoord; void main() { gl_FragColor = texSample2D(g_Texture0, v_TexCoord); }",
        combos: &combos,
        tex_formats: [0; 9],
    };

    let first = transpile_cached(&input, None, &cache).unwrap();
    assert!(first.deps.is_static());
    assert_eq!(first.deps.textures, vec![0]);

    let second = transpile_cached(&input, None, &cache).unwrap();
    assert_eq!(first.cache_key, second.cache_key);
    assert_eq!(first.vertex_glsl, second.vertex_glsl);
    assert_eq!(first.fragment_glsl, second.fragment_glsl);

    let _ = std::fs::remove_dir_all(&tmp);
}
