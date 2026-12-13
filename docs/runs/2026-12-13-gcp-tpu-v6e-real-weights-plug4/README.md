# TPU backend, real weights on a v6e (Trillium): h3-plug4 at 480p and 768p

2026-12-13 (UTC), Google Cloud project `fast-video-517513`. One Cloud TPU API
node `v6e-1` (one TPU v6e chip: 918 TFLOP/s bf16 peak and 32 GB HBM by
Google's table, the H100-class chip this project has quota for; host 44 vCPU,
181 GB), **spot**, us-east1-d, runtime `v2-alpha-tpuv6e`, pip `libtpu` at
PJRT C API 0.75, commit `4fbf6fc`. Launched from the agent sandbox with a
service account key:

```bash
H3_TPU_SA_KEY=key.sa.json H3_TPU_JOB=scripts/tpu/jobs/plug4-480p-768p.sh H3_TPU_HOURS=3 \
  scripts/tpu/gce-run.sh us-east1-d v6e-1 feat/tpu-backend
```

The job is `plug4-draft.sh` at two tiers, each its own process:

```bash
h3 generate --backend tpu --variant h3-plug4 --model-dir /w/h3-base --variant-dir /w/plug4 \
  --embeds /w/embeds/prompt.safetensors --weights bf16 --stream-blocks \
  --tier 480p|768p --seed 7 --out draft-<tier>.y4m
```

480p: ![frames 0, 31, 62, 93](draft-480p-strip.jpg)

768p: ![frames 0, 31, 62, 93](draft-768p-strip.jpg)

**Two clean clips** with audio: the prompt's red fox walking through snow
between birches in low dawn light, coherent over the 124 frames at both
canvases (different samples, as tiers are). The clips are in the bucket:
`gs://fastvideo-fast-video-517513/h3-rs/tpu-check/2026-12-13-h3-rs-tpu-check-1213-0407-tpu-job/`
(`draft-480p.mp4`, `draft-768p.mp4`, the `.wav`s).

| stage | 480p (832×480) | 768p (1344×768) |
|---|---|---|
| load | 62.3 s | 62.6 s |
| AdaLN tables | 46.2 s | 46.2 s |
| denoise, 4 forwards | 147.4 s: 83.1, then **23.1 / 20.5 / 20.7 s** | 644.6 s: 211.2, then **146.3 / 143.4 / 143.7 s** |
| video decode | 69.6 s | 80.3 s |
| audio decode | 416.0 s | 417.7 s |
| `generate` total after load | 684.8 s | 1194.5 s |
| XLA compilation inside it | 549 s (265 programs) | 557 s (265 programs) |
| peak host memory | 116.3 GB | 116.6 GB |

What the numbers say, and only that:

- **A steady 480p forward is 20.6 s on the v6e against ~32 s on the v5e**
  (`2026-12-12-gcp-tpu-v5e-real-weights-plug4`): 1.55× for a chip with 4.7×
  the peak compute, so the step is not compute-bound. Blocks are streamed
  synchronously from host memory (no asynchronous prefetch on this backend)
  and every op is its own program.
- **A steady 768p forward is ~144 s**, 7× the 480p one for 2.6× the tokens:
  attention's quadratic term dominates there, and its dots run in f32 at
  `HIGHEST` precision, which a TPU does in several bf16 passes. That is the
  first thing to measure (bf16 Q·Kᵀ / P·V against clip quality), not a
  conclusion.
- Against CUDA this is far behind: the same variant's dense forward is 7.0 s
  at 768p on an RTX PRO 6000 Server Edition (8-bit fast recipe, resident
  weights; `2026-11-15-runpod-6000s-longlive-plug`), about 20× faster than
  this bf16 streamed run. No H100 measurement of h3-rs exists to compare
  with directly.
- **Compilation is most of a clip**: 549–557 s of each run, 416 s of it the
  audio decoder's 156 programs. Nothing is cached between processes, so the
  768p run paid it all again.

## What it took

- **Spot v6e-1 is preempted often.** Five nodes were created in us-east1-d
  and us-central1-b before one lived long enough: preempted after 3, 10, 24
  and 8 minutes; this one ran its 36 minutes. Every other US zone answered
  "no more capacity". On-demand was not tried this round.
- **Hugging Face's CDN answered 429** to the unauthenticated 63 GB encoder
  pull (the third 147 GB pull of the day from this project). The job now
  retries with a growing pause and keeps a **mirror in the results bucket**
  (`gs://fastvideo-fast-video-517513/weights/`, 147 GB, plus the prompt's
  embedding): this run took the DiT and VAEs (73 GB) from it in 25 s and
  skipped the text encoder entirely. The mirror is storage that bills
  monthly; delete `weights/` when it is no longer wanted.
- The job's stage lines now stream into its log, so a preempted node leaves
  its load and step times in the bucket.
