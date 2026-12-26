use std::{env, path::PathBuf, process::Command};
fn run(c: &mut Command) {
    let status = c.status().expect("native Q4 build tool unavailable");
    assert!(status.success(), "native Q4 build failed: {:?}", c);
}
fn tool(name: &str, target: &str, host: &str, default: &str) -> String {
    let key = format!("{}_{}", name, target.replace('-', "_"));
    for k in [key.clone(), format!("TARGET_{}", name), name.to_owned()] {
        println!("cargo:rerun-if-env-changed={k}");
        if let Ok(v) = env::var(&k) { return v; }
    }
    assert!(target == host, "cross compilation: set {key}");
    default.to_owned()
}
fn main() {
    println!("cargo:rerun-if-changed=npu/q4_adaptive.c");
    println!("cargo:rerun-if-changed=npu/q4_adaptive.h");
    if env::var_os("CARGO_FEATURE_NATIVE_Q4").is_none() { return; }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let host = env::var("HOST").unwrap(); let target = env::var("TARGET").unwrap();
    let cc = tool("CC", &target, &host, "cc");
    let ar = tool("AR", &target, &host, "ar");
    let obj = out.join("q4_adaptive.o");
    run(Command::new(cc).args(["-std=c11","-O3","-fno-fast-math","-ffp-contract=off","-c","npu/q4_adaptive.c","-o"]).arg(&obj));
    run(Command::new(ar).arg("crs").arg(out.join("libhexora_q4.a")).arg(&obj));
    println!("cargo:rustc-link-search=native={}",out.display());
    println!("cargo:rustc-link-lib=static=hexora_q4");
}
