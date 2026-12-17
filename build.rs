use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=native/include/m5x_metal.h");
    println!("cargo:rerun-if-changed=native/src/engine.mm");
    println!("cargo:rerun-if-changed=native/src/metal_ctx.hpp");
    println!("cargo:rerun-if-changed=native/src/safetensors.hpp");
    println!("cargo:rerun-if-changed=native/src/arm64_hot.h");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("engine.o");
    let lib_path = out_dir.join("libm5x_metal_core.a");

    let status = Command::new("clang++")
        .args([
            "-O3",
            "-std=c++20",
            "-fobjc-arc",
            "-march=armv8.6-a+bf16",
            "-I", "native/include",
            "-I", "native/src",
            "-c", "native/src/engine.mm",
            "-o", obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke clang++");
    assert!(status.success(), "clang++ failed compiling native/src/engine.mm");

    let ar = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(ar.success(), "ar failed creating libm5x_metal_core.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=m5x_metal_core");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
