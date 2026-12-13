use crate::download::{self, Remote};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::time::Instant;

pub const MIB: usize = 1 << 20;
pub const BLOCK: usize = 16 * MIB;
pub const TEXT_BYTES: usize = 33_421_621_788;

#[derive(Deserialize)]
pub struct Checkpoint {
    repository: String,
    revision: String,
    pub shards: Vec<Shard>,
}

#[derive(Deserialize)]
pub struct Shard {
    pub name: String,
    pub bytes: usize,
    sha256: String,
    pub header_bytes: usize,
    pub header_sha256: String,
    pub spans: Vec<[usize; 2]>,
}

impl Checkpoint {
    pub fn pinned() -> Result<Self> {
        Self::parse(include_str!("../model/checkpoint.json"))
    }

    fn parse(data: &str) -> Result<Self> {
        let checkpoint: Self = serde_json::from_str(data)?;
        let mut total = 0;
        for shard in &checkpoint.shards {
            let mut previous = shard.header_bytes;
            for &[begin, end] in &shard.spans {
                ensure!(
                    begin >= previous && begin < end && end <= shard.bytes,
                    "invalid span in {}",
                    shard.name
                );
                total += end - begin;
                previous = end;
            }
        }
        ensure!(total == TEXT_BYTES, "unexpected text payload length");
        Ok(checkpoint)
    }

    pub fn resolve(&self, workers: usize) -> Result<Vec<Remote>> {
        let client = download::client(workers);
        self.shards
            .par_iter()
            .map(|shard| {
                let url = format!(
                    "https://huggingface.co/{}/resolve/{}/{}",
                    self.repository, self.revision, shard.name
                );
                Remote::resolve(&client, &url, shard.bytes)
                    .with_context(|| format!("resolve {}", shard.name))
            })
            .collect()
    }
}

pub fn verify(bytes: &[u8], expected: &str) -> Result<()> {
    ensure!(
        hex::encode(Sha256::digest(bytes)) == expected,
        "SHA-256 mismatch"
    );
    Ok(())
}

pub fn index() -> Result<()> {
    let start = Instant::now();
    let checkpoint = Checkpoint::pinned()?;
    let workers = 32;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let sources = pool.install(|| checkpoint.resolve(workers))?;
    let mut hashes = Vec::new();
    for (shard, source) in checkpoint.shards.iter().zip(sources) {
        let mut bytes = vec![0; shard.bytes];
        let chunk_size = 64 * MIB;
        pool.install(|| {
            bytes
                .par_chunks_mut(chunk_size)
                .enumerate()
                .try_for_each(|(index, chunk)| source.read(index * chunk_size, chunk))
        })?;
        verify(&bytes, &shard.sha256).with_context(|| shard.name.clone())?;
        verify(&bytes[..shard.header_bytes], &shard.header_sha256)?;
        for &[begin, end] in &shard.spans {
            let group = pool.install(|| {
                bytes[begin..end]
                    .par_chunks(BLOCK)
                    .map(Sha256::digest)
                    .collect::<Vec<_>>()
            });
            hashes.extend(group);
        }
        eprintln!(
            "verified={} bytes={} elapsed={:.3}",
            shard.name,
            shard.bytes,
            start.elapsed().as_secs_f64()
        );
    }
    for digest in hashes {
        println!("{}", hex::encode(digest));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_layout_matches_the_pinned_checkpoint() {
        let checkpoint = Checkpoint::pinned().unwrap();
        assert_eq!(checkpoint.shards.len(), 9);
        assert_eq!(
            checkpoint
                .shards
                .iter()
                .map(|shard| shard.bytes)
                .sum::<usize>(),
            34_323_588_812
        );
        let spans = checkpoint.shards.iter().flat_map(|shard| &shard.spans);
        assert_eq!(spans.clone().count(), 14);
        assert_eq!(
            spans
                .map(|[begin, end]| (end - begin).div_ceil(BLOCK))
                .sum::<usize>(),
            2002
        );
    }

    #[test]
    fn duplicate_spans_fail_before_any_download() {
        let mut checkpoint: serde_json::Value =
            serde_json::from_str(include_str!("../model/checkpoint.json")).unwrap();
        let spans = checkpoint["shards"][0]["spans"].as_array_mut().unwrap();
        spans.push(spans[0].clone());
        let result = Checkpoint::parse(&checkpoint.to_string());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .starts_with("invalid span")
        );
    }

    #[test]
    fn modified_bytes_fail_verification() {
        let hash = hex::encode(Sha256::digest(b"abc"));
        assert!(verify(b"abc", &hash).is_ok());
        assert!(verify(b"abd", &hash).is_err());
    }
}
