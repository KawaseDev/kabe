fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    println!("cargo:rerun-if-changed=src/macos_host.m");

    let mut build = cc::Build::new();
    build
        .file("src/macos_host.m")
        .opt_level(2)
        .flag("-fobjc-arc")
        .flag_if_supported("-Wall")
        .flag_if_supported("-Wextra")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-deprecated-declarations");
    build.compile("wpe_macos_host");

    for fw in [
        "Foundation",
        "AppKit",
        "QuartzCore",
        "CoreGraphics",
        "CoreVideo",
        "IOSurface",
        "AVFoundation",
        "CoreMedia",
        "IOKit",
    ] {
        println!("cargo:rustc-link-lib=framework={fw}");
    }
}
