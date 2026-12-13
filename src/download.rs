use anyhow::{Context, Result, bail, ensure};
use std::io::{self, Read};
use std::thread;
use std::time::Duration;
use ureq::{Agent, AgentBuilder, Request, Response};

pub fn client(workers: usize) -> Agent {
    AgentBuilder::new()
        .https_only(true)
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(25))
        .max_idle_connections(workers)
        .max_idle_connections_per_host(workers)
        .build()
}

fn retry<T>(
    request: impl Fn() -> Request,
    mut read: impl FnMut(Response) -> Result<T>,
) -> Result<T> {
    for attempt in 0..3 {
        let failure = match request().call() {
            Ok(response) => match read(response) {
                Ok(output) => return Ok(output),
                Err(error) if error.is::<io::Error>() => error,
                Err(error) => return Err(error),
            },
            Err(ureq::Error::Status(status, _)) => {
                ensure!(matches!(status, 408 | 429 | 500..=599), "HTTP {status}");
                anyhow::anyhow!("HTTP {status}")
            }
            Err(ureq::Error::Transport(error)) => anyhow::anyhow!("transport {:?}", error.kind()),
        };
        if attempt == 2 {
            return Err(failure);
        }
        eprintln!("retry={} cause={failure}", attempt + 1);
        thread::sleep(Duration::from_millis(500 << attempt));
    }
    unreachable!()
}

pub struct Remote {
    client: Agent,
    url: String,
    bytes: usize,
}

impl Remote {
    pub fn resolve(client: &Agent, url: &str, bytes: usize) -> Result<Self> {
        retry(
            || client.head(url),
            |response| {
                ensure!(
                    response.status() == 200,
                    "HEAD status {}",
                    response.status()
                );
                let length: usize = response
                    .header("Content-Length")
                    .context("missing length")?
                    .parse()?;
                ensure!(length == bytes, "unexpected object length {length}");
                Ok(Self {
                    client: client.clone(),
                    url: response.get_url().into(),
                    bytes,
                })
            },
        )
    }

    pub fn read(&self, offset: usize, destination: &mut [u8]) -> Result<()> {
        self.stream(offset, destination.len(), |reader| {
            reader.read_exact(destination)?;
            Ok(())
        })
    }

    pub fn stream(
        &self,
        offset: usize,
        length: usize,
        mut consume: impl FnMut(&mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            length != 0 && offset <= self.bytes && length <= self.bytes - offset,
            "invalid range"
        );
        let end = offset + length - 1;
        let range = format!("bytes={offset}-{end}");
        let expected = format!("bytes {offset}-{end}/{}", self.bytes);
        retry(
            || self.client.get(&self.url).set("Range", &range),
            |response| read_range(response, &expected, &mut consume),
        )
        .with_context(|| format!("download {range}"))
    }
}

fn read_range(
    response: Response,
    expected: &str,
    consume: impl FnOnce(&mut dyn Read) -> Result<()>,
) -> Result<()> {
    ensure!(
        response.status() == 206,
        "range status {}",
        response.status()
    );
    ensure!(
        response.header("Content-Range") == Some(expected),
        "wrong Content-Range"
    );
    let mut reader = response.into_reader();
    consume(&mut reader)?;
    if reader.read(&mut [0])? != 0 {
        bail!("unexpected bytes after range");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_require_exact_positions_and_lengths() {
        let expected = "bytes 3-5/6";
        let mut buffer = [0; 3];
        for (status, header, body) in [
            (200, expected, "abc"),
            (206, "bytes 0-2/6", "abc"),
            (206, expected, "ab"),
            (206, expected, "abcd"),
            (206, expected, "abc"),
        ] {
            let response: Response =
                format!("HTTP/1.1 {status} test\r\nContent-Range: {header}\r\n\r\n{body}")
                    .parse()
                    .unwrap();
            let result = read_range(response, expected, |reader| {
                reader.read_exact(&mut buffer)?;
                Ok(())
            });
            assert_eq!(
                result.is_ok(),
                status == 206 && header == expected && body == "abc"
            );
        }
        assert_eq!(&buffer, b"abc");
    }
}
