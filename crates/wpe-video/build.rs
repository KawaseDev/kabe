fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        build_macos();
    } else {
        build_linux();
    }
}

fn build_macos() {
    println!("cargo:rerun-if-changed=src/video_shim_macos.m");

    let mut build = cc::Build::new();
    build
        .file("src/video_shim_macos.m")
        .opt_level(2)
        .flag("-fobjc-arc")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-declarations");
    build.compile("wpe_video_shim");

    for fw in [
        "Foundation",
        "AVFoundation",
        "CoreMedia",
        "CoreVideo",
        "Accelerate",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}

fn build_linux() {
    println!("cargo:rerun-if-changed=src/video_shim.c");

    let libs = [
        "libavformat",
        "libavcodec",
        "libavutil",
        "libswscale",
        "libva",
        "libva-drm",
    ];

    // First pass: collect include paths without emitting link metadata yet so
    // the static shim archive is placed BEFORE the shared system libraries on
    // the linker command line (required under GNU ld --as-needed).
    let mut include_paths = Vec::new();
    for lib in &libs {
        let probed = pkg_config::Config::new()
            .cargo_metadata(false)
            .probe(lib)
            .unwrap_or_else(|e| panic!("Failed to find system library `{lib}` via pkg-config: {e}"));
        for path in probed.include_paths {
            if !include_paths.contains(&path) {
                include_paths.push(path);
            }
        }
    }

    let mut build = cc::Build::new();
    build
        .file("src/video_shim.c")
        .opt_level(2)
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wno-unused-parameter");

    for inc in &include_paths {
        build.include(inc);
    }

    build.compile("wpe_video_shim");

    // Second pass: emit linker flags AFTER libwpe_video_shim.a.
    for lib in &libs {
        pkg_config::Config::new()
            .cargo_metadata(true)
            .probe(lib)
            .unwrap_or_else(|e| panic!("Failed to emit link metadata for `{lib}`: {e}"));
    }
}
