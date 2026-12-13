use anyhow::{Context, Result, ensure};
use std::io::{self, BufRead, BufReader, Write};
use std::time::{Duration, Instant};

const SERVER: &str = "http://127.0.0.1:8080";

pub fn submit(wait: bool) -> Result<()> {
    let mut message = String::new();
    io::stdin().read_line(&mut message)?;
    ensure!(!message.is_empty(), "expected a chat request");
    std::thread::spawn(|| {
        let mut signal = String::new();
        match io::stdin().read_line(&mut signal) {
            Ok(0) => {}
            Ok(_) if signal.trim_end() == "cancel" => std::process::exit(0),
            _ => std::process::exit(2),
        }
    });
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_read(Duration::from_secs(90))
        .build();
    let deadline = Instant::now() + Duration::from_secs(180);
    if wait {
        loop {
            match agent.get(&format!("{SERVER}/ready")).call() {
                Ok(response) if response.status() == 200 => break,
                Err(ureq::Error::Status(503, _)) | Err(ureq::Error::Transport(_)) => {}
                _ => anyhow::bail!("invalid readiness response"),
            }
            ensure!(
                Instant::now() < deadline,
                "model readiness deadline exceeded"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    let response = match agent
        .post(&format!("{SERVER}/v1/chat/completions"))
        .set("Content-Type", "application/json")
        .send_string(&message)
    {
        Ok(response) | Err(ureq::Error::Status(_, response)) => response,
        Err(error) => return Err(error).context("contact the local server"),
    };
    let mut output = io::stdout().lock();
    writeln!(output, "{}", response.status())?;
    output.flush()?;
    let mut reader = BufReader::new(response.into_reader());
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 {
        output.write_all(line.as_bytes())?;
        output.flush()?;
        line.clear();
    }
    Ok(())
}
