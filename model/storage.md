# Choose the file control

Direct disk I/O was the fastest file path on both passes. We selected
`--uncached-file` for full startup trials. Direct upload saved 37.35 s
on median load time against that control in this small screen. The [paired
trials](../validation/startup.md) include sandbox startup, inference
and delivery to the client.

All paths used the [same image](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
on one RTX PRO 6000 Blackwell Server Edition. The [earlier screen](transfer.md)
selected 32 workers, 128 MiB ranges and 8 MiB upload slots.
The original file trials used buffered writes on a machine with less
host memory than the size of the model. We added a Linux control with
direct disk I/O to test whether the choice of file access inflated the
apparent benefit of uploading directly to the GPU.

```text
ghcr.io/abatilo/blink@sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02
```

## What changed between runs

- **Direct upload** streams verified byte ranges through pinned host
  memory. It never writes the model to a file.
- **Buffered file** writes the ranges to one temporary file and reads
  them back without an explicit flush.
- **Buffered file with flush** waits for `sync_all` before the first
  read.
- **Direct disk I/O** requests `O_DIRECT` for both reads and writes
  and runs `sync_all` before reading. The file contains aligned ranges.
  Only the original payload reaches the hash checks and GPU.

The file modes finish writing before uploading. Each mode uses the same
source ranges, SHA-256 checks and CUDA upload path. File results include
the second read. The direct upload still uses host memory. No path
requires GPUDirect Storage or a shared volume.

## Results

Each run requested 33,421,621,788 text bytes in 258 ranges. Each
started a separate process in the same sandbox. The second pass reversed
the order of the paths. The load time includes source resolution,
device setup, transfer, verification and scale checks. It stops before
the extra GPU readback, preparation for inference and generation.
These times exclude scheduling and image pull.

| Path | First load in s | Second load in s | Median load in s | GB/s during transfer |
| --- | ---: | ---: | ---: | ---: |
| Direct upload | 10.753 | 11.592 | 11.17 | 3.054 |
| Direct disk I/O | 47.833 | 49.219 | 48.53 | 0.692 |
| Buffered file with flush | 83.970 | 97.739 | 90.85 | 0.369 |
| Buffered file | 100.522 | 86.648 | 93.59 | 0.358 |

Throughput divides the text bytes by the median transfer time, including
any file work, verification and GPU copies. It uses decimal GB. The direct
disk path took 16.584 and 17.422 s to stage the weights, including
network transfer. It took 0.011 and 0.012 s to flush the file. Reading,
verifying and uploading after the flush took another 31.058 and 31.557 s.

All eight runs passed the readback of all 2,002 blocks. None retried a
request. Upstream cache state was unknown. Two observations per path on
one machine cannot establish an expected speedup on a new sandbox.

## Reproduce the screen

Request one GPU, eight CPU cores and 20 GiB of host memory. Check that
`/tmp` has at least 34 GB free. Use the digest above. In that private
sandbox, run these commands in order, then repeat them in reverse.

```sh
/blink load --uncached-file
/blink load --file
/blink load
/blink load --sync-file
```

Check for `verified_device_bytes=33421621788 blocks=2002` each time.
The `elapsed` field measures the diagnostic readback and hash checks on
the copied bytes. The `loaded` field measures the load itself. All time
fields in the [records](storage.csv) are seconds. Wall time around
each invocation includes process execution and the diagnostic checks.

## Earlier interrupted preflight

A separate sandbox reached the running state in 70.562 s. A direct
transfer took 137.196 s at 0.244 GB/s before the first prediction.
The first seven predictions completed. The process then waited on its
input pipe with the GPU idle. We stopped the sandbox. No file trial ran
there. The cause of the unusually slow transfer is unknown.

In the replacement sandbox we delivered each fixed input batch as a
temporary file, checked every input byte and redirected the file to
the same binary. The inputs contained public token IDs. The live chat
tests still use the [streaming transport](../client/sandbox.py).
The build matched [the PyTorch evaluator](../validation) at all 10,000
fixed positions. All seven 8,192-token runs matched the earlier timing
build on generated tokens and their initial eight highest scores.
