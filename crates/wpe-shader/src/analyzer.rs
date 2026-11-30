use serde::{Deserialize, Serialize};

/// Static dependency analysis of a transpiled vertex + fragment shader pair.
/// Used by the Static Layer Caching optimizer and FBO downsampling heuristics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderDeps {
    pub reads_time: bool,
    pub reads_frametime: bool,
    pub reads_audio: bool,
    pub reads_pointer: bool,
    pub reads_parallax: bool,
    pub reads_bones: bool,
    pub is_blur_or_bloom: bool,
    /// Sorted, deduplicated list of referenced `g_Texture{0..8}` slots.
    pub textures: Vec<usize>,
}

impl ShaderDeps {
    /// Returns `true` if this shader's output depends only on static textures/uniforms
    /// (no time, frametime, audio, pointer, parallax, or skeletal/morph animation).
    pub fn is_static(&self) -> bool {
        !self.reads_time
            && !self.reads_frametime
            && !self.reads_audio
            && !self.reads_pointer
            && !self.reads_parallax
            && !self.reads_bones
    }
}

/// Analyze transpiled vertex and fragment GLSL sources to compute [`ShaderDeps`].
pub fn analyze_shader(shader_name: &str, vertex_glsl: &str, fragment_glsl: &str) -> ShaderDeps {
    let mut deps = ShaderDeps::default();

    let lower_name = shader_name.to_ascii_lowercase();
    if lower_name.contains("blur")
        || lower_name.contains("bloom")
        || lower_name.contains("glow")
        || lower_name.contains("bokeh")
        || lower_name.contains("downsample")
        || lower_name.contains("kawase")
    {
        deps.is_blur_or_bloom = true;
    }

    let mut tex_mask = 0u16;

    for src in [vertex_glsl, fragment_glsl] {
        let stripped = strip_comments(src);
        for line in stripped.lines() {
            let trimmed = line.trim_start();
            // Skip preprocessor directives when checking runtime usage (except #define bodies)
            if trimmed.starts_with('#') && !trimmed.starts_with("#define") {
                continue;
            }
            let is_uniform_decl = trimmed.starts_with("uniform ");

            for ident in iter_identifiers(trimmed) {
                // Always track texture slots whether declared or sampled
                if let Some(slot) = parse_exact_texture_slot(ident) {
                    tex_mask |= 1u16 << slot;
                }

                // Skip pure `uniform <type> <name>;` declarations for dynamic-read flags so
                // unused uniforms left outside `#if` blocks don't falsely disable static caching.
                if is_uniform_decl {
                    continue;
                }

                match ident {
                    "g_Time" | "g_Daytime" => deps.reads_time = true,
                    "g_Frametime" => deps.reads_frametime = true,
                    "g_Bones" | "g_BonesAlpha" | "g_MorphWeights" | "g_MorphOffsets"
                    | "g_MorphBoneTransform" => deps.reads_bones = true,
                    "blur3" | "blur7" | "blur13" | "blur3a" | "blur7a" | "blur13a"
                    | "blurRadial3a" | "blurRadial7a" | "blurRadial13a" => {
                        deps.is_blur_or_bloom = true;
                    }
                    _ => {
                        if ident.starts_with("g_AudioSpectrum") {
                            deps.reads_audio = true;
                        } else if ident.starts_with("g_Pointer") {
                            deps.reads_pointer = true;
                        } else if ident.starts_with("g_Parallax") {
                            deps.reads_parallax = true;
                        }
                    }
                }
            }
        }
    }

    for slot in 0..=8usize {
        if (tex_mask & (1u16 << slot)) != 0 {
            deps.textures.push(slot);
        }
    }

    deps
}

fn parse_exact_texture_slot(ident: &str) -> Option<usize> {
    let rest = ident.strip_prefix("g_Texture")?;
    if rest.len() == 1 {
        let b = rest.as_bytes()[0];
        if b.is_ascii_digit() {
            let slot = (b - b'0') as usize;
            if slot <= 8 {
                return Some(slot);
            }
        }
    }
    None
}

fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            out.push(' ');
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn iter_identifiers(s: &str) -> impl Iterator<Item = &str> {
    let bytes = s.as_bytes();
    let mut pos = 0;
    std::iter::from_fn(move || {
        while pos < bytes.len() {
            let b = bytes[pos];
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = pos;
                pos += 1;
                while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_')
                {
                    pos += 1;
                }
                return Some(&s[start..pos]);
            }
            pos += 1;
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_static_vs_dynamic_analysis() {
        let static_frag = r#"
            uniform sampler2D g_Texture0;
            uniform float g_Time; // declared but unused
            in vec2 v_TexCoord;
            out vec4 _wpe_fragColor;
            void main() {
                _wpe_fragColor = texture(g_Texture0, v_TexCoord);
            }
        "#;
        let deps = analyze_shader("genericimage4", "", static_frag);
        assert!(deps.is_static());
        assert_eq!(deps.textures, vec![0]);

        let dyn_frag = r#"
            uniform sampler2D g_Texture0;
            uniform sampler2D g_Texture2;
            uniform float g_Time;
            uniform vec2 g_PointerPosition;
            void main() {
                float t = g_Time + g_PointerPosition.x;
                vec4 a = texture(g_Texture0, vec2(t)) + texture(g_Texture2, vec2(0.0));
            }
        "#;
        let deps2 = analyze_shader("effects/blur_h", "", dyn_frag);
        assert!(!deps2.is_static());
        assert!(deps2.reads_time);
        assert!(deps2.reads_pointer);
        assert!(deps2.is_blur_or_bloom);
        assert_eq!(deps2.textures, vec![0, 2]);
    }
}
