use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    if !env::args_os().skip(1).eq(["--version"]) {
        eprintln!("Run blink --version to check the build.");
        return ExitCode::from(2);
    }

    println!(concat!("blink ", env!("CARGO_PKG_VERSION")));
    ExitCode::SUCCESS
}
