use crate::checkpoint::{BLOCK, Checkpoint, MIB, TEXT_BYTES};
use crate::download::Remote;
use crate::gpu::Device;
use crate::plan::{self, Part, Settings, Storage};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, DevicePtr, LaunchConfig, PinnedHostSlice, PushKernelArg, sys,
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs::{File, remove_file};
use std::io::Read;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub struct Weights {
    bytes: CudaSlice<u8>,
    pub pointers: CudaSlice<u64>,
}

impl Weights {
    fn validate(&self, device: &Device) -> Result<()> {
        let kernel = device.module.load_function("check_weights")?;
        let mut invalid = device.stream.alloc_zeros::<i32>(1)?;
        let config = LaunchConfig {
            grid_dim: (40, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            device
                .stream
                .launch_builder(&kernel)
                .arg(&self.pointers)
                .arg(&mut invalid)
                .launch(config)?
        };
        let counts = device.stream.clone_dtoh(&invalid)?;
        device.stream.synchronize()?;
        let count = counts[0];
        ensure!(count == 0, "invalid scale groups: {count}");
        Ok(())
    }

    pub fn verify_device(&self, device: &Device) -> Result<()> {
        let start = Instant::now();
        let parts = plan::requests(&Checkpoint::pinned()?, BLOCK)?;
        parts.par_iter().try_for_each(|part| -> Result<()> {
            let view = self
                .bytes
                .slice(part.destination..part.destination + part.bytes);
            let bytes = device.stream.clone_dtoh(&view)?;
            device.stream.synchronize()?;
            ensure!(
                Sha256::digest(&bytes)[..] == part.hashes()[0],
                "device hash mismatch at {}",
                part.destination
            );
            Ok(())
        })?;
        println!(
            "verified_device_bytes={TEXT_BYTES} blocks={} elapsed={:.3}",
            parts.len(),
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

#[derive(Default)]
struct Downloads<'a> {
    sources: &'a [Remote],
    first: OnceLock<Duration>,
    last: Mutex<Option<Duration>>,
}

struct Incoming<'a, R> {
    reader: std::io::Take<R>,
    downloads: &'a Downloads<'a>,
}

impl<R: Read> Read for Incoming<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.reader.read(buffer)?;
        if count != 0 {
            self.downloads
                .first
                .get_or_init(|| crate::PROCESS_START.elapsed());
            if self.reader.limit() == 0 {
                let mut last = self.downloads.last.lock().unwrap();
                *last = Some(crate::PROCESS_START.elapsed());
            }
        }
        Ok(count)
    }
}

impl Downloads<'_> {
    fn stream(
        &self,
        part: &Part,
        mut consume: impl FnMut(&mut dyn Read) -> Result<()>,
    ) -> Result<()> {
        self.sources[part.shard].stream(part.source, part.bytes, |reader| {
            consume(&mut Incoming {
                reader: reader.take(part.bytes as u64),
                downloads: self,
            })
        })
    }
}

const DISK_ALIGNMENT: usize = 4096;

fn aligned(bytes: &mut [u8], length: usize) -> &mut [u8] {
    let start = bytes.as_ptr().align_offset(DISK_ALIGNMENT);
    &mut bytes[start..start + length]
}

fn scratch_file(uncached: bool) -> Result<File> {
    let path = std::env::temp_dir().join(format!("blink-{}", std::process::id()));
    let mut options = File::options();
    if uncached {
        #[cfg(target_os = "linux")]
        options.custom_flags(libc::O_DIRECT);
        #[cfg(not(target_os = "linux"))]
        anyhow::bail!("uncached file staging requires Linux");
    }
    let file = options
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .context("create scratch file")?;
    remove_file(path)?;
    Ok(file)
}

fn write_range(
    file: &File,
    part: &Part,
    reader: &mut dyn Read,
    buffer: &mut [u8],
    uncached: bool,
) -> Result<()> {
    let start = part.file_offset(uncached);
    for position in (0..part.bytes).step_by(buffer.len()) {
        let length = buffer.len().min(part.bytes - position);
        reader.read_exact(&mut buffer[..length])?;
        let written = if uncached {
            length.next_multiple_of(DISK_ALIGNMENT)
        } else {
            length
        };
        buffer[length..written].fill(0);
        file.write_all_at(&buffer[..written], start + position as u64)
            .context("write scratch file")?;
    }
    Ok(())
}

fn spool(parts: &[Part], downloads: &Downloads<'_>, slot: usize, uncached: bool) -> Result<File> {
    let file = scratch_file(uncached)?;
    parts.par_iter().try_for_each_init(
        || vec![0; slot + DISK_ALIGNMENT - 1],
        |buffer, part| {
            downloads.stream(part, |reader| {
                write_range(&file, part, reader, aligned(buffer, slot), uncached)
            })
        },
    )?;
    Ok(file)
}

struct Upload<'a> {
    device: &'a Device,
    bytes: Mutex<CudaSlice<u8>>,
    slot: usize,
}

impl Upload<'_> {
    fn copy(
        &self,
        part: &Part,
        buffer: &mut PinnedHostSlice<u8>,
        uploaded: &CudaEvent,
        reader: &mut dyn Read,
    ) -> Result<()> {
        let slot = &mut buffer.as_mut_slice()?[..self.slot];
        read_part(
            reader,
            slot,
            part.bytes,
            part.hashes(),
            |position, chunk| {
                let begin = part.destination + position;
                {
                    let mut bytes = self.bytes.lock().unwrap();
                    let mut destination = bytes.slice_mut(begin..begin + chunk.len());
                    self.device.stream.memcpy_htod(chunk, &mut destination)?;
                    // cudarc only records the pinned buffer event in multi-stream mode.
                    if let Err(error) = uploaded.record(&self.device.stream) {
                        self.device.stream.synchronize()?;
                        return Err(error.into());
                    }
                }
                uploaded.synchronize()?;
                Ok(())
            },
        )
        .with_context(|| format!("shard {} range starting at {}", part.shard + 1, part.source))
    }
}

fn read_part(
    reader: &mut dyn Read,
    slot: &mut [u8],
    bytes: usize,
    hashes: &[[u8; 32]],
    mut copy: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<()> {
    ensure!(
        bytes > 0 && hashes.len() == bytes.div_ceil(BLOCK),
        "invalid block count"
    );
    ensure!(slot.len().is_power_of_two(), "invalid upload slot");
    let mut hasher = Sha256::new();
    for position in (0..bytes).step_by(slot.len()) {
        let length = slot.len().min(bytes - position);
        let chunk = &mut slot[..length];
        reader.read_exact(chunk)?;
        for (index, piece) in chunk.chunks(BLOCK).enumerate() {
            let offset = position + index * BLOCK;
            let end = offset + piece.len();
            hasher.update(piece);
            if end == bytes || end.is_multiple_of(BLOCK) {
                let block = offset / BLOCK;
                ensure!(
                    hasher.finalize_reset()[..] == hashes[block],
                    "hash mismatch in block {block}"
                );
            }
        }
        copy(position, chunk)?;
    }
    Ok(())
}

pub fn load(settings: Settings) -> Result<(Device, Weights)> {
    let start = Instant::now();
    let checkpoint = Checkpoint::pinned()?;
    let parts = plan::requests(&checkpoint, settings.range)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.workers)
        .build()?;
    let (sources, device) =
        pool.install(|| rayon::join(|| checkpoint.resolve(settings.workers), Device::open));
    let sources = sources?;
    let device = device?;
    device.check_matrix()?;
    let ready = start.elapsed().as_secs_f64();
    let bytes = unsafe { device.stream.alloc::<u8>(TEXT_BYTES)? };
    let base = bytes.device_ptr(&device.stream).0;
    let addresses = plan::addresses(base)?;
    let pointers = device.stream.clone_htod(&addresses)?;
    device.stream.synchronize()?;
    let upload = Upload {
        device: &device,
        bytes: Mutex::new(bytes),
        slot: settings.slot,
    };
    let transfer = Instant::now();
    let downloads = Downloads {
        sources: &sources,
        ..Downloads::default()
    };
    eprintln!(
        "resolved={ready:.3} workers={} requests={} pool_mib={} file={}",
        settings.workers,
        parts.len(),
        settings.workers * settings.slot / MIB,
        settings.storage != Storage::Direct
    );
    let uncached = settings.storage == Storage::UncachedFile;
    let file = if settings.storage != Storage::Direct {
        let file = pool.install(|| spool(&parts, &downloads, settings.slot, uncached))?;
        eprintln!("downloaded_to_file={:.3}", transfer.elapsed().as_secs_f64());
        if matches!(
            settings.storage,
            Storage::SyncedFile | Storage::UncachedFile
        ) {
            let sync = Instant::now();
            file.sync_all().context("sync scratch file")?;
            eprintln!("sync_file={:.3}", sync.elapsed().as_secs_f64());
        }
        Some(file)
    } else {
        None
    };
    let next = AtomicUsize::new(0);
    let results = pool.broadcast(|_| -> Result<()> {
        let uploaded = device
            .context
            .new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?;
        let mut slot = unsafe {
            device
                .context
                .alloc_pinned_with_flags::<u8>(settings.slot, 0)?
        };
        unsafe { slot.as_mut_ptr()?.write_bytes(0, settings.slot) };
        while let Some(part) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
            let result = if let Some(file) = &file {
                upload.copy(
                    part,
                    &mut slot,
                    &uploaded,
                    &mut FileReader {
                        file,
                        offset: part.file_offset(uncached),
                        uncached,
                    },
                )
            } else {
                downloads.stream(part, |reader| {
                    upload.copy(part, &mut slot, &uploaded, reader)
                })
            };
            if let Err(error) = result {
                next.store(parts.len(), Ordering::Relaxed);
                return Err(error);
            }
        }
        Ok(())
    });
    for result in results {
        result?;
    }
    device.stream.synchronize()?;
    let uploaded = transfer.elapsed().as_secs_f64();
    let uploaded_at = crate::PROCESS_START.elapsed();
    let first = downloads
        .first
        .into_inner()
        .context("no weight data received")?;
    let last = downloads
        .last
        .into_inner()
        .unwrap()
        .context("no completed weight range")?;
    eprintln!(
        "first_byte={:.6} last_byte={:.6} uploaded_at={:.6}",
        first.as_secs_f64(),
        last.as_secs_f64(),
        uploaded_at.as_secs_f64()
    );
    let weights = Weights {
        bytes: upload.bytes.into_inner().unwrap(),
        pointers,
    };
    weights.validate(&device)?;
    let (free, total) = device.context.mem_get_info()?;
    eprintln!(
        "text_bytes={TEXT_BYTES} transfer={uploaded:.3} GBps={:.3} loaded={:.3} used_bytes={}",
        TEXT_BYTES as f64 / 1e9 / uploaded,
        start.elapsed().as_secs_f64(),
        total - free
    );
    Ok((device, weights))
}

struct FileReader<'a> {
    file: &'a File,
    offset: u64,
    uncached: bool,
}

impl Read for FileReader<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let length = bytes.len();
        if self.uncached
            && (!length.is_multiple_of(DISK_ALIGNMENT)
                || bytes.as_ptr().align_offset(DISK_ALIGNMENT) != 0)
        {
            let padded = length.next_multiple_of(DISK_ALIGNMENT);
            let mut storage = vec![0; padded + DISK_ALIGNMENT - 1];
            let buffer = aligned(&mut storage, padded);
            self.file.read_exact_at(buffer, self.offset)?;
            bytes.copy_from_slice(&buffer[..length]);
        } else {
            self.file.read_exact_at(bytes, self.offset)?;
        }
        self.offset += length as u64;
        Ok(length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_padding_stays_out_of_weight_bytes() {
        let file = scratch_file(false).unwrap();
        let mut parts = plan::requests(&Checkpoint::pinned().unwrap(), BLOCK).unwrap();
        let mut storage = vec![0xff; 2 * DISK_ALIGNMENT - 1];
        let slot = aligned(&mut storage, DISK_ALIGNMENT);
        assert_eq!(slot.as_ptr().align_offset(DISK_ALIGNMENT), 0);
        for (index, length) in [(1, 13), (0, DISK_ALIGNMENT + 11)] {
            let part = &mut parts[index];
            part.bytes = length;
            let input = vec![index as u8 + 1; length];
            write_range(&file, part, &mut &input[..], slot, true).unwrap();
            assert!(
                slot[length % DISK_ALIGNMENT..]
                    .iter()
                    .all(|&byte| byte == 0)
            );
        }
        file.sync_all().unwrap();
        for (index, part) in parts[..2].iter().enumerate() {
            let mut reader = FileReader {
                file: &file,
                offset: part.file_offset(true),
                uncached: true,
            };
            let mut restored = Vec::new();
            while restored.len() < part.bytes {
                let length = slot.len().min(part.bytes - restored.len());
                reader.read_exact(&mut slot[..length]).unwrap();
                restored.extend_from_slice(&slot[..length]);
            }
            assert_eq!(restored, vec![index as u8 + 1; part.bytes]);
        }
    }

    #[test]
    fn only_payload_reads_advance_download_times() {
        let downloads = Downloads::default();
        let payload = &b"abc"[..];
        let mut incoming = Incoming {
            reader: payload.take(3),
            downloads: &downloads,
        };
        let mut bytes = [0; 3];
        assert_eq!(incoming.read(&mut []).unwrap(), 0);
        assert!(downloads.first.get().is_none());
        incoming.read_exact(&mut bytes[..1]).unwrap();
        let first = *downloads.first.get().unwrap();
        assert!(downloads.last.lock().unwrap().is_none());
        incoming.read_exact(&mut bytes[1..]).unwrap();
        assert_eq!(&bytes, b"abc");
        assert_eq!(downloads.first.get(), Some(&first));
        let last = downloads.last.lock().unwrap().unwrap();
        assert!(last >= first);
        assert_eq!(incoming.read(&mut bytes).unwrap(), 0);
        assert_eq!(*downloads.last.lock().unwrap(), Some(last));
    }

    #[test]
    fn out_of_order_ranges_and_partial_slots_restore_the_bytes() {
        let mut source = vec![25; BLOCK + 15];
        source[BLOCK..].fill(7);
        let hashes: Vec<[u8; 32]> = source
            .chunks(BLOCK)
            .map(|chunk| Sha256::digest(chunk).into())
            .collect();
        for slot_size in [4 * MIB, BLOCK, 2 * BLOCK] {
            let mut slot = vec![0; slot_size];
            let mut output = vec![0; source.len()];
            for (base, end, expected) in [
                (BLOCK, source.len(), &hashes[1..]),
                (0, BLOCK, &hashes[..1]),
            ] {
                read_part(
                    &mut &source[base..end],
                    &mut slot,
                    end - base,
                    expected,
                    |position, chunk| {
                        let offset = base + position;
                        output[offset..offset + chunk.len()].copy_from_slice(chunk);
                        Ok(())
                    },
                )
                .unwrap();
            }
            assert_eq!(source, output);
            let mut received = 0;
            read_part(
                &mut source.as_slice(),
                &mut slot,
                source.len(),
                &hashes,
                |position, chunk| {
                    assert_eq!(position, received);
                    assert_eq!(chunk, &source[position..position + chunk.len()]);
                    received += chunk.len();
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(received, source.len());
        }
    }

    #[test]
    fn missing_corrupt_and_cancelled_uploads_never_finish() {
        let bytes = b"verified-range";
        let hash = Sha256::digest(bytes).into();
        let mut slot = [0; 8];
        for data in [
            &bytes[..bytes.len() - 1],
            b"verified-rangE",
            b"Verified-range",
        ] {
            let mut calls = 0;
            let result = read_part(&mut &data[..], &mut slot, bytes.len(), &[hash], |_, _| {
                calls += 1;
                Ok(())
            });
            assert!(result.is_err());
            assert_eq!(calls, 1);
        }
        let bad_digest = read_part(
            &mut &bytes[..],
            &mut slot,
            bytes.len(),
            &[[0; 32]],
            |_, _| Ok(()),
        );
        assert!(
            bad_digest
                .unwrap_err()
                .to_string()
                .contains("hash mismatch")
        );
        let mut input = &bytes[..];
        let result = read_part(&mut input, &mut slot, bytes.len(), &[hash], |_, _| {
            anyhow::bail!("cancelled")
        });
        assert_eq!(result.unwrap_err().to_string(), "cancelled");
        assert_eq!(input, &bytes[8..]);
    }
}
