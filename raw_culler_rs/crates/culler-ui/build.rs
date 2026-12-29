fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-arg=-Wl,-U,_OBJC_CLASS_$_MLComputePlan");
        println!("cargo:rustc-link-arg=-Wl,-U,_OBJC_CLASS_$_MLOptimizationHints");
        println!("cargo:rustc-link-arg=-Wl,-w");
    }
    slint_build::compile("ui/app.slint").expect("Failed to compile Slint UI (ui/app.slint)");
}
