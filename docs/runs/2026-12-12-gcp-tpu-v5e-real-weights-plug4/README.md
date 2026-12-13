# TPU backend, first real-weights clip (v5e, on-demand, h3-plug4 480p)

2026-12-12, Google Cloud project `fast-video-517513`. One Cloud TPU API node
`v5litepod-4` (four TPU v5e chips, **one used**: one device per process;
host 112 vCPU, 198 GB), **on-demand**, us-south1-a, runtime
`v2-alpha-tpuv5-lite`, pip `libtpu` at PJRT C API 0.75, commit `10763cd`
(the f32 `HIGHEST` fix included). Started unattended by

```bash
H3_TPU_JOB=scripts/tpu/jobs/plug4-draft.sh H3_TPU_PROVISIONING=STANDARD H3_TPU_HOURS=1 \
  scripts/tpu/hunt.sh us-south1-a:v5litepod-4 …
```

The job (`scripts/tpu/jobs/plug4-draft.sh`): every weight from the public
Hugging Face repos into a tmpfs, the fox prompt encoded on the TPU, the text
encoder deleted, then LongLive-Plug's four-step draft:

```bash
h3 generate --backend tpu --variant h3-plug4 --model-dir /w/h3-base --variant-dir /w/plug4 \
  --embeds /w/embeds/01-a-red-fox-….safetensors --weights bf16 --stream-blocks \
  --tier 480p --seed 7 --out draft-480p.y4m
```

![frames 0, 31, 62, 93](draft-480p-strip.jpg)

**A clean clip**: the prompt's red fox trotting through snow between birch
trunks in low dawn light, coherent across the clip, with audio. The clip and
its sound are in the bucket:
`gs://fastvideo-fast-video-517513/h3-rs/tpu-check/2026-12-12-h3-rs-tpu-check-1212-2319-tpu-job/`
(`draft-480p.mp4`, 1.8 MB, x264 crf 18 with AAC; `draft-480p.wav`). The
CUDA 480p draft of the same prompt and seed
(`2026-11-24-runpod-pika-plug4`) used the fast 8-bit recipe and is a
different sample (pines, the same fox and walk), as the 8-bit recipes are
on CUDA too; no bf16 CUDA clip of this exact command exists to compare
bytes with.

| stage | time |
|---|---|
| VM boot to script start | ~2 min (node created 23:19:57Z, script 23:21:53Z) |
| build h3 (`--features tpu`) | 36 s |
| tools (ffmpeg, hf, torch CPU) | 61 s |
| text encoder download, 63 GB | 267 s (~240 MB/s, unauthenticated) |
| prompt encoding on the TPU (Qwen3-VL, streamed bf16) | 21 s (46 tokens, 11.4 s in the encoder) |
| DiT + VAEs download, 73 GB; adapter 2.6 GB | 288 s; 4 s |
| `h3 generate` wall | **674 s** |
| of which: load | 73.7 s |
| AdaLN tables (modulation weights streamed once) | 57.7 s |
| denoise, 4 forwards | 182.9 s: **85.5 s** (the first, ~56 s of it compiling), then 33.7 / 31.8 / 31.9 s |
| video decode | 69.7 s (~54 s of it compiling) |
| audio decode | **271.0 s**, nearly all XLA compilation |
| peak host memory of `generate` | 117 GB (plus the 76 GB tmpfs) |
| the whole job | 1369 s, VM deleted itself after the upload |

The backend compiles one program per op and shape (the profile's counts are
running totals): 38 programs for the tables (5.8 s), 46 more in the denoise
(56 s, all in the first step), 25 more in the video decoder (54 s), 156 more
in the audio decoder (270 s): 265 programs and 387 s of compilation, two
thirds of the 587 s run after load. A disk cache of serialized executables is
the obvious first optimization; the steady denoise step (~32 s, blocks
streamed synchronously over the host link: the TPU backend has no
asynchronous prefetch) is the second. No other speed claim is made from this
run; a v5e is not an H100-class chip.

## What it took

- **The TPU API's boot disk is 100 GB and cannot be resized** (`--boot-disk`
  takes only a KMS key), so the 147 GB of weights go to a tmpfs: the
  encoder first, encoded, deleted, then the DiT and VAEs. That needs ≥ 176
  GB of host memory: `v5litepod-1` (48 GB) cannot, `v5litepod-4` (198 GB)
  and `v6e-1` (181 GB) can.
- **`hf download` (huggingface_hub 2.7) takes one pattern per `--include`**:
  words after it are file names, so the first attempt fetched 23 MB and
  stopped at "text_encoder does not exist". **`safetensors.torch` needs
  numpy**, which the CPU torch wheel does not pull in: the second attempt
  stopped at the adapter conversion. Each failed attempt cost ~15 minutes
  of an on-demand node.
- **Capacity**: on-demand `v6e-1` was refused in us-east1-d / us-central1-b
  ("no permission to submit requests for v6e-1"), us-central1-a / c,
  us-east5-a / b (no capacity, each wait up to ~15 minutes); on-demand
  `v5litepod-4` in us-south1-a was granted at once, three times. One
  `v6e-1` in us-east5-b came up after its launcher was stopped and ran the
  (then broken) job by itself, deleting itself as designed.
