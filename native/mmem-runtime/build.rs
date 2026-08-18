fn main() {
    // libzmq uses Windows security descriptor helpers for its TCP wake-up
    // socket. The C build does not emit this system-library directive on the
    // MSVC target, so make the native binary link explicitly.
    if cfg!(windows) {
        println!("cargo:rustc-link-lib=advapi32");
    }
}

