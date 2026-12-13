# Transfer the Qwen4 text weights

Blink uses 32 workers, 128 MiB ranges and an 8 MiB pinned buffer per worker.
This setting had the lowest median load time among the two finalists in
one RTX PRO 6000 sandbox. The 64 MiB ranges had the fastest individual
load. The trial count is too small to establish a consistent advantage.

## Environment

The sandbox requested eight CPU cores, 20 GiB of host memory and one
GPU. The [build](https://github.com/abatilo/blink/commit/3f6f09ad992876091fd5c7b568d27ad55a04b7f9)
ran from the following public image.

```text
ghcr.io/abatilo/blink@sha256:c50d902ec0ec1836c995f7718c3f7b259f20828d8a11288b9cf49a4a1eedd7ea
```

Each of the 20 runs started a new process in that sandbox. Each run
downloaded 33,421,621,788 bytes from Hugging Face. All 2,002 blocks
matched their SHA-256 digests after a full readback from GPU memory in
each run. No request needed a retry. The upstream cache state was unknown.
The runs reused the host and image. These results exclude sandbox
scheduling, image pull, preparation for inference and generation.

## Select the settings

Run the command below in a sandbox with the published image to measure one
case. Change the number of workers and the range size for the other cases.
Use at least 34 GB of temporary space for the file controls.

```sh
/blink load --workers=32 --range-mib=128 --slot-mib=8
```

The first screen used an 8 MiB buffer in each worker. Times are seconds
from the start of the loader through the final scale check. The time for
the diagnostic readback is separate.

| Workers | 32 MiB ranges | 64 MiB ranges | 128 MiB ranges |
| ---: | ---: | ---: | ---: |
| 8 | 16.340 | 15.912 | 12.245 |
| 16 | 10.582 | 9.200 | 9.154 |
| 32 | 9.737 | 9.013 | 9.052 |

The next screen changed the buffer size on the two fastest settings.
Both used 32 workers. The middle column of results repeats the original
observation. Full buffers use 2 GiB and 4 GiB of pinned memory.

| Range in MiB | 4 MiB buffer | 8 MiB buffer | Full range |
| ---: | ---: | ---: | ---: |
| 64 | 9.300 | 9.013 | 9.252 |
| 128 | 11.152 | 9.052 | 10.102 |

Two more runs per finalist in opposite order gave medians of 9.570 s
for 64 MiB and 9.357 s for 128 MiB across three runs each. Both used
256 MiB of pinned memory in total. With 128 MiB ranges Blink issued
258 requests for weight data, down from 507 at 64 MiB.

## Compare the storage paths

The [later file comparison](storage.md) includes direct disk I/O. It
uses the same transfer settings and identifies the fastest file control
for the startup experiment.

The last three runs used the selected settings once each. Append
`--sync-file` to write and flush the temporary file before reading it.
Append `--file` to skip the explicit flush. Transfer throughput uses
decimal GB per second and includes temporary file work, hash checks and
device copies. The load time also includes resolving sources and checking
the GPU and the weight scales.

| Storage | Load in s | Transfer in GB/s | Readback in s |
| --- | ---: | ---: | ---: |
| File with flush | 84.672 | 0.396 | 4.319 |
| Direct | 9.544 | 3.568 | 3.898 |
| File | 104.598 | 0.320 | 4.433 |

The [observations](transfer.csv) are in execution order. All time fields
are seconds. The `elapsed` field covers readback only. The `used_bytes`
field gives used GPU memory at the end of the load. This figure includes
other device allocations and does not measure peak usage.
