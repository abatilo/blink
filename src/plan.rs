use crate::checkpoint::{BLOCK, Checkpoint, MIB, TEXT_BYTES};
use anyhow::{Result, ensure};

const HASHES: &[u8; 2002 * 32] = include_bytes!("../model/sha256.bin");
const OFFSETS: &[u8; 124352 * 8] = include_bytes!("../model/offsets.bin");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    Direct,
    File,
    SyncedFile,
    UncachedFile,
}

#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub workers: usize,
    pub range: usize,
    pub slot: usize,
    pub storage: Storage,
}

impl Settings {
    pub fn parse(arguments: &[String]) -> Result<Self> {
        let mut options = Self {
            workers: 32,
            range: 128 * MIB,
            slot: 8 * MIB,
            storage: Storage::Direct,
        };
        for option in arguments {
            let storage = match option.as_str() {
                "--file" => Some(Storage::File),
                "--sync-file" => Some(Storage::SyncedFile),
                "--uncached-file" => Some(Storage::UncachedFile),
                _ => None,
            };
            if let Some(mode) = storage {
                ensure!(
                    options.storage == Storage::Direct,
                    "choose a single file mode"
                );
                options.storage = mode;
            } else if let Some(value) = option.strip_prefix("--workers=") {
                options.workers = value.parse()?;
            } else if let Some(value) = option.strip_prefix("--range-mib=") {
                options.range = usize::from(value.parse::<u16>()?) * MIB;
            } else if let Some(value) = option.strip_prefix("--slot-mib=") {
                options.slot = usize::from(value.parse::<u16>()?) * MIB;
            } else {
                anyhow::bail!("unknown option {option}");
            }
        }
        ensure!((1..=64).contains(&options.workers), "expected 1-64 workers");
        ensure!(
            (BLOCK..=256 * MIB).contains(&options.range) && options.range.is_multiple_of(BLOCK),
            "invalid range size"
        );
        ensure!(
            options.slot.is_power_of_two()
                && options.slot <= options.range
                && options.slot >= MIB
                && options.workers * options.slot <= 4 * 1024 * MIB,
            "invalid buffer size or pool over 4 GiB"
        );
        Ok(options)
    }
}

#[derive(Debug)]
pub struct Part {
    pub shard: usize,
    pub source: usize,
    pub destination: usize,
    pub bytes: usize,
    first_block: usize,
}

impl Part {
    pub fn file_offset(&self, uncached: bool) -> u64 {
        if uncached {
            (self.first_block * BLOCK) as u64
        } else {
            self.destination as u64
        }
    }

    pub fn hashes(&self) -> &'static [[u8; 32]] {
        let end = self.first_block + self.bytes.div_ceil(BLOCK);
        &HASHES.as_chunks::<32>().0[self.first_block..end]
    }
}

pub fn requests(checkpoint: &Checkpoint, range: usize) -> Result<Vec<Part>> {
    let mut parts = Vec::new();
    let mut destination = 0;
    let mut first_block = 0;
    for (shard, file) in checkpoint.shards.iter().enumerate() {
        for &[begin, end] in &file.spans {
            for source in (begin..end).step_by(range) {
                let bytes = (end - source).min(range);
                parts.push(Part {
                    shard,
                    source,
                    destination,
                    bytes,
                    first_block,
                });
                destination += bytes;
                first_block += bytes.div_ceil(BLOCK);
            }
        }
    }
    ensure!(
        destination == TEXT_BYTES && first_block * 32 == HASHES.len(),
        "incomplete download plan"
    );
    Ok(parts)
}

pub fn addresses(base: u64) -> Result<Vec<u64>> {
    let mut result = Vec::with_capacity(OFFSETS.len() / 8);
    for offset in OFFSETS.as_chunks::<8>().0 {
        let offset = u64::from_le_bytes(*offset);
        ensure!(
            offset < TEXT_BYTES as u64 && offset.is_multiple_of(4),
            "invalid tensor offset {offset}"
        );
        result.push(
            base.checked_add(offset)
                .ok_or_else(|| anyhow::anyhow!("address overflow"))?,
        );
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_request_sizes_select_identical_verified_blocks() {
        let checkpoint = Checkpoint::pinned().unwrap();
        let blocks = requests(&checkpoint, BLOCK).unwrap();
        for (size, count) in [(16, 2002), (32, 1006), (64, 507), (128, 258), (256, 134)] {
            let parts = requests(&checkpoint, size * MIB).unwrap();
            assert_eq!(parts.len(), count);
            let mut file_end = 0;
            for part in parts {
                let start = part.file_offset(true);
                assert!(start.is_multiple_of(BLOCK as u64) && start >= file_end);
                file_end = start + part.bytes.next_multiple_of(BLOCK) as u64;
                assert_eq!(part.file_offset(false), part.destination as u64);
                for offset in (0..part.bytes).step_by(BLOCK) {
                    let index = offset / BLOCK;
                    let block = &blocks[part.first_block + index];
                    assert_eq!(block.hashes()[0], part.hashes()[index]);
                    assert_eq!(block.shard, part.shard);
                    assert_eq!(block.source, part.source + offset);
                    assert_eq!(block.destination, part.destination + offset);
                    assert_eq!(block.bytes, (part.bytes - offset).min(BLOCK));
                }
            }
        }
    }

    #[test]
    fn every_tensor_has_a_distinct_address() {
        let pointers = addresses(256).unwrap();
        assert_eq!(pointers.into_iter().collect::<HashSet<_>>().len(), 124352);
    }

    #[test]
    fn file_modes_are_mutually_exclusive() {
        assert_eq!(Settings::parse(&[]).unwrap().storage, Storage::Direct);
        assert_eq!(
            Settings::parse(&["--file".into()]).unwrap().storage,
            Storage::File
        );
        assert_eq!(
            Settings::parse(&["--sync-file".into()]).unwrap().storage,
            Storage::SyncedFile
        );
        assert_eq!(
            Settings::parse(&["--uncached-file".into()])
                .unwrap()
                .storage,
            Storage::UncachedFile
        );
        let modes = ["--file", "--sync-file", "--uncached-file"];
        for left in modes {
            for right in modes {
                assert!(Settings::parse(&[left.into(), right.into()]).is_err());
            }
        }
    }

    #[test]
    fn pool_is_bounded_and_requests_start_on_hash_boundaries() {
        assert!(Settings::parse(&["--range-mib=64".into(), "--slot-mib=128".into()]).is_err());
        for flag in [
            "--workers=0",
            "--workers=65",
            "--range-mib=1",
            "--range-mib=20",
            "--slot-mib=0",
            "--slot-mib=3",
            "--slot-mib=256",
        ] {
            assert!(Settings::parse(&[flag.into()]).is_err(), "{flag}");
        }
    }
}
