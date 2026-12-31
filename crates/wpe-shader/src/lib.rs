pub mod analyzer;
pub mod cache;
mod hlsl;
mod macros;
pub mod metadata;
pub mod preprocessor;
pub mod transpiler;
mod typefix;

pub use analyzer::{analyze_shader, ShaderDeps};
pub use cache::{compute_cache_key, ShaderDiskCache, SHADER_CACHE_VERSION_TAG};
pub use metadata::{parse_metadata, ComboDef, ShaderMetadata, UniformDefault, UniformMeta};
pub use preprocessor::{
    build_macro_table, expand_includes_for_metadata, extract_pair_metadata, normalize_source,
    preprocess_stage, resolve_include, PreprocessedStage,
};
pub use transpiler::{transpile, transpile_cached, ShaderInput, TranspiledShader, FRAGMENT_COPY_PREFIX};
