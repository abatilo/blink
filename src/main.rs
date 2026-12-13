mod checkpoint;
mod download;
mod gpu;

use anyhow::{Result, bail};
use std::{env, thread};

fn main() -> Result<()> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let [command] = arguments.as_slice() else {
        bail!("expected one command");
    };
    match command.as_str() {
        "--version" => println!(concat!("blink ", env!("CARGO_PKG_VERSION"))),
        "index" => checkpoint::index()?,
        "check" => gpu::Device::open()?.check()?,
        "standby" => loop {
            thread::park()
        },
        _ => bail!("unsupported command {command}"),
    }
    Ok(())
}
