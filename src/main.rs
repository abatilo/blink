mod chat;
mod checkpoint;
mod download;
mod engine;
mod gpu;
mod loader;
mod output;
mod plan;
mod predict;
mod relay;
mod server;
mod tokenizer;
mod tools;

use anyhow::{Result, bail};
use std::{env, sync::LazyLock, thread, time::Instant};

static PROCESS_START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn main() -> Result<()> {
    LazyLock::force(&PROCESS_START);
    let arguments = env::args().skip(1).collect::<Vec<_>>();
    let Some((command, options)) = arguments.split_first() else {
        bail!("expected one command");
    };
    match command.as_str() {
        "relay" if options.is_empty() || options == ["--wait"] => {
            relay::submit(!options.is_empty())?
        }
        "serve" => server::run(options)?,
        "predict" => predict::run(options)?,
        "score" => predict::score(options)?,
        "load" => {
            let settings = plan::Settings::parse(options)?;
            let (device, weights) = loader::load(settings)?;
            weights.verify_device(&device)?;
        }
        _ if !options.is_empty() => bail!("unexpected arguments"),
        "--version" => println!(concat!("blink ", env!("CARGO_PKG_VERSION"))),
        "encode" => tokenizer::encode_input()?,
        "decode" => predict::decode()?,
        "index" => checkpoint::index()?,
        "check" => gpu::Device::open()?.check()?,
        "standby" => loop {
            thread::park()
        },
        _ => bail!("unsupported command {command}"),
    }
    Ok(())
}
