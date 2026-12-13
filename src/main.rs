mod checkpoint;
mod download;
mod engine;
mod gpu;
mod loader;
mod plan;
mod predict;
mod tokenizer;

use anyhow::{Result, bail};
use std::{env, thread};

fn main() -> Result<()> {
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let Some((command, options)) = arguments.split_first() else {
        bail!("expected one command");
    };
    match command.as_str() {
        "predict" => predict::run(options)?,
        "load" => {
            let settings = plan::Settings::parse(options)?;
            let (device, weights) = loader::load(settings)?;
            weights.verify_device(&device)?;
        }
        _ if !options.is_empty() => bail!("unexpected arguments"),
        "--version" => println!(concat!("blink ", env!("CARGO_PKG_VERSION"))),
        "encode" => tokenizer::encode_input()?,
        "index" => checkpoint::index()?,
        "check" => gpu::Device::open()?.check()?,
        "standby" => loop {
            thread::park()
        },
        _ => bail!("unsupported command {command}"),
    }
    Ok(())
}
