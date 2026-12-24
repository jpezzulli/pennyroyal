use std::path::PathBuf;
use std::process::Command;

const HEADERS: &[&str] = &[
    "libavformat/avformat.h",
    "libavcodec/avcodec.h",
    "libavutil/avutil.h",
    "libavutil/buffer.h",
    "libavutil/dict.h",
    "libavutil/error.h",
    "libavutil/hwcontext.h",
    "libavutil/pixdesc.h",
    "libavutil/rational.h",
    "libswscale/swscale.h",
];

fn add_root(roots: &mut Vec<PathBuf>, root: PathBuf) {
    if !root.as_os_str().is_empty() && !roots.contains(&root) {
        roots.push(root);
    }
}

fn pkg_config_roots() -> Vec<PathBuf> {
    let Ok(output) = Command::new("pkg-config")
        .args([
            "--cflags-only-I",
            "libavformat",
            "libavcodec",
            "libavutil",
            "libswscale",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let mut roots = Vec::new();
    let cflags = String::from_utf8_lossy(&output.stdout);
    let mut args = cflags.split_whitespace().peekable();
    while let Some(arg) = args.next() {
        if arg == "-I" {
            if let Some(path) = args.next() {
                add_root(&mut roots, PathBuf::from(path));
            }
        } else if let Some(path) = arg.strip_prefix("-I") {
            add_root(&mut roots, PathBuf::from(path));
        }
    }
    roots
}

fn multiarch_root() -> Option<PathBuf> {
    let output = Command::new("cc").arg("-print-multiarch").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let multiarch = String::from_utf8_lossy(&output.stdout);
    let multiarch = multiarch.trim();
    if multiarch.is_empty() || multiarch.contains('/') {
        return None;
    }
    Some(PathBuf::from("/usr/include").join(multiarch))
}

fn include_roots() -> Vec<PathBuf> {
    let mut roots = pkg_config_roots();
    if let Some(paths) = std::env::var_os("C_INCLUDE_PATH") {
        for path in std::env::split_paths(&paths) {
            add_root(&mut roots, path);
        }
    }
    for root in [
        "/usr/include",
        "/usr/include/ffmpeg",
        "/usr/local/include",
        "/usr/local/include/ffmpeg",
    ] {
        add_root(&mut roots, PathBuf::from(root));
    }
    if let Some(root) = multiarch_root() {
        add_root(&mut roots, root.clone());
        add_root(&mut roots, root.join("ffmpeg"));
    }
    roots
}

fn headers_available(roots: &[PathBuf]) -> bool {
    HEADERS
        .iter()
        .all(|header| roots.iter().any(|root| root.join(header).is_file()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rustc-check-cfg=cfg(penny_video)");
    println!("cargo:rerun-if-changed=src/multi_modality/video/shim.c");
    println!("cargo:rerun-if-env-changed=C_INCLUDE_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");

    let roots = include_roots();
    if !headers_available(&roots) {
        return Ok(());
    }

    let mut build = cc::Build::new();
    build
        .file("src/multi_modality/video/shim.c")
        .flag_if_supported("-std=c11")
        .warnings(true);
    for root in &roots {
        build.include(root);
    }
    build.compile("penny_video_shim");

    println!("cargo:rustc-cfg=penny_video");
    if matches!(std::env::var("CARGO_CFG_TARGET_OS").as_deref(), Ok("linux")) {
        println!("cargo:rustc-link-lib=dylib=dl");
    }
    for header in HEADERS {
        for root in &roots {
            let path = root.join(header);
            if path.is_file() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    Ok(())
}
