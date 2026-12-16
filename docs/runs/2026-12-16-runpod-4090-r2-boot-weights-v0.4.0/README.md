# 2026-12-16: the no-volume RunPod boot on weights-rs v0.4.0 at `-j 64`

The first run of `scripts/runpod/make_boot.py`'s R2 path after #30 / #31. That change moved the
weights CLI from weights-rs v0.1.0 at `-j 32` to v0.4.0 at `-j 64`. v0.4.0 writes in 4 MiB blocks
and splits the slowest range at the tail. `-j 64` comes from weights-rs
`docs/runs/2026-12-16-runpod-weights-v0.4.0`.

## Setup

- **Pod:** `n65f0h1pz2a128`, RunPod secure cloud, any data centre with stock (the data centre was
  not recorded). RTX 4090 (450 W cap, driver 595.112.13), 80 vCPUs, 251 GB RAM, a 100 GB container
  disk, `nvidia/cuda:12.8.1-runtime-ubuntu24.04`, $0.89/h.
- **Boot:** `H3_R2="fasth3-qad-v2" H3_POD_HOURS=1 python3 scripts/runpod/make_boot.py h3-bin`, made
  from h3-rs b782987, then `pod.py "NVIDIA GeForce RTX 4090" - - h3-rs-weightsboot start.txt 100`.
  `h3-bin` is the v0.7.0 release's CUDA 12 `h3`.
- **Tree:** `fasth3-qad-v2` at a0dc05a, 13 files, 43.86 GB, one presigned plan.
- **Commands:** `cmd1.sh` (GPU, CLI version, the boot's fetch lines, `sha256sum -c sha256.txt`,
  `h3 --version`) and `cmd2.sh` (`terminate`).

## Results

| step | |
|---|---|
| weights CLI | `weights 0.4.0`, `weights plan /root/r2-plan.txt -j 64 --progress 30` |
| fetch | 43.86 GB in **150.0 s (0.29 GB/s)**, no fallback to curl |
| progress lines | 12.6 GB at 0.41 GB/s, 24.7 at 0.40, 32.8 at 0.36, 40.1 at 0.33 |
| watchdog | 4 slow GETs cut (1.0-2.0 MB/s after 21-48 s), the rest of each fetched again |
| tail splits | 100 |
| fetch to READY | 164 s (`weights 41G in 164s`) |
| `sha256sum -c` | 13 / 13 OK, 136 s |
| `h3 --version` | `h3 0.7.0` |
| end | `terminate` from command 2; the pod GET then answered 404 |

## What this says

- **The boot works on v0.4.0 at `-j 64`.** The plan fetched every file, the bytes match the
  tree's `sha256.txt`, and the pod ended itself.
- **Speed:** 0.29 GB/s overall. That is under the 0.37 GB/s weights-rs measured at `-j 64` for one
  6 GB file in EU-RO-1. The cut GETs logged their recent ranges at 4-7 MB/s per connection, so on
  this pod each connection was slow, not the fetch's scheduling. The data centre is unknown, and
  one run is no comparison with the 6 GB benchmark.
- **Tail splits:** 100 in a 13-file, 44 GB plan (the 6 GB single file had 29-87). The checksums
  show the splits wrote nothing wrong. Whether they helped here is not measured (no `--no-split`
  run).

## Files

`cmd1.sh`, `cmd2.sh`, `logs/boot.log` (the boot's log), `logs/out-1.log` (command 1). URLs are
scrubbed. The run folder in R2 `h3-runs` (`runpod-weightsboot-…`) also holds the `h3` binary.
