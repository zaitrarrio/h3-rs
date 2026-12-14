# 2026-12-14: int4 on the text encoder and on the h3-plug4 DiT (RunPod RTX 4090)

Pod `6liqjpj2325bka`: **NVIDIA GeForce RTX 4090** (24564 MiB, sm_89, no FP4
tensor cores), driver 595.112.07, power limit 450 W (max 500 W), max SM clock
3105 MHz, PCIe gen 4 ×16 (max link; not read under load); AMD EPYC 7542 host,
64 vCPU, 503 GB RAM; secure cloud, no network volume, 260 GB container disk,
$0.89/h, created with `H3_POD_MIN_RAM_GB=96` (so the bf16 DiT can stream).
`H3_POD_HOURS=3` backstop. Created 20:27 UTC with `scripts/runpod/pod.py`; it
terminated itself (the last command's `terminate`) at 21:50 UTC: ~83 min,
about **$1.25**. GraphQL lists no pod `6liqjpj2325bka` afterwards.

Binary: branch `int4-work` 67e4cb2 (`h3-bin`); the int4 tree reader of
a53c680 (`h3-bin2`) for the `int4b-*` encoder runs. Weights from R2
`fv-weights` at boot (`H3_R2="h3-base@42ed227…:transformer,vae,audio_vae,
text_encoder,tokenizer,model_index.json h3-rs/plug4"`): 146.8 GB in 313 s
(0.47 GB/s, weights-rs `plan -j 32`, 6 slow GETs cut).

Files: the commands as written (`cmd1-info-check.sh`, `cmd2-encoder.sh`,
`cmd3-dit-480p.sh`, `cmd4-int4-tree.sh`, `cmd5-terminate.sh`; presigned URLs
are `@GET:…@` / `@PUT:…@` placeholders; `common.sh` the helpers, `cmp.py` the
embedding comparison), the pod's outputs `out1`–`out6.txt` (R2 command
numbers: 1 failed on unquoted URLs and was re-queued as 2; 2 = cmd1, 3 =
cmd2, 4 = cmd3, 5 = cmd4, 6 = terminate), per-run logs (GNU `time -v` appended:
host peak RSS), GPU memory samples (`*.mem`, `nvidia-smi` every 0.5 s, MiB),
`boot.log`; every URL scrubbed.

`h3 check --backend cuda`: **211 / 211** (tolerance 3e-2) in 27 s.

## Text encoder (Qwen3-VL, 50 language layers)

Four prompts (`cmd2-encoder.sh`), `h3 encode --backend cuda`. Sizes on disk:
`text_encoder/` 66.7 GB (all of Qwen3-VL-32B, bf16), `text_encoder_int8/`
25.1 GB, **`text_encoder_int4/` 15.2 GB** (codes + f16 scale / zero per 32
columns). In memory (the 50 layers): bf16 45.4 GB, int8 23.4 GB, int4 17.0 GB
(`Q4Packed`: f32 scale and zero per group).

| | write the tree |
|---|---|
| `quantize-encoder --encoder-weights int8` | 192 s |
| `quantize-encoder --encoder-weights int4` (HQQ) | 319 s |

| format / placement | open | per prompt (2nd–4th) | peak GPU | host RSS |
|---|---|---|---|---|
| bf16 stream | 0.2 s | 17.3–18.2 s | 2.8 GB | 1.7 GB |
| bf16 host | 12.7 s | 1.9 s | 2.4 GB | 46.2 GB |
| bf16 resident | — | does not fit (45 GB) | | |
| int8 stream | 0.3 s | 9.2–9.7 s | 2.0 GB | 2.0 GB |
| int8 host | 6.7 s | 1.0 s | 2.1 GB | 24.9 GB |
| int8 resident | — | **OOM** (23.96 GB at the failure) | | |
| int4 stream (a53c680) | 0.3 s | 15.8–16.6 s | 1.7 GB | 4.1 GB |
| int4 host (a53c680) | 17.6 s | 0.8 s | 1.7 GB | 20.9 GB |
| **int4 resident** (a53c680) | 17.4 s | **0.2 s** | **18.5 GB** | 3.8 GB |
| int4 resident, no tree (HQQ at load) | 288.8 s | (one prompt 0.3 s) | 17.9 GB | 2.2 GB |
| int4 stream (67e4cb2) | 0.3 s | 78 s | 1.7 GB | 15.7 GB |
| int4 host (67e4cb2) | 82.7 s | 0.8 s | 1.7 GB | 32.2 GB |
| int4 resident (67e4cb2) | 78.1 s | 0.2 s | 18.5 GB | 15.3 GB |

The first int4 reader went through `Stored::Q4` (one code per byte) and
packed again: 78–83 s to open, 78 s a streamed prompt, twice the host peak.
a53c680 reads the codes by parallel `pread` straight into `Q4Packed`; the
streamed int4 prompt is still slower than int8's (16 against 9.5 s for 15
against 23 GB read): what is left is not measured (the f16 scale / zero
conversion and interleave are single-threaded per linear).

Embeddings against bf16 (relative L2 per prompt, `cmp.py`; galleries store
f16): bf16 host == bf16 stream exactly.

| | fox | Tokyo | fisherman | chef | mean |
|---|---|---|---|---|---|
| int8 | 5.04e-3 | 2.78e-3 | 2.83e-3 | 3.21e-3 | 3.5e-3 |
| int4 | 3.18e-2 | 2.94e-2 | 3.27e-2 | 3.09e-2 | 3.1e-2 |

The same numbers in every placement and with either reader; the int4 files
are not all byte-identical across processes (`out5.txt`: 2 of 4 streamed
prompts equal to the first run's resident ones, the others differ in low
bits). The encoder runs left `H3_CUDA_LT_NTH` unset, so each process times
its own cuBLAS(Lt) candidates on the first call per shape (the known
first-call rounding band); on the CPU every placement and the tree give the
same bits (`int4_agrees_across_placements_and_stays_close`).

## DiT: h3-plug4 at 480p

Why the draft: it is the H3 path built for small memory (4 forwards, streamed
blocks), the one with earlier int4 numbers to compare with, and the cheapest
to measure four ways in the budget; FastH3-V2 is 8 VSA steps on the same
62 GB transformer.

`h3 generate --variant h3-plug4 --model-dir h3-base --variant-dir plug4
--tier 480p --seed 7 --embeds <fox, bf16 encoder>`, 832×480×124, with
`--ffn-chunk 4096`, `H3_CUDA_LT_NTH=0`, no `--tables` (the AdaLN table pass
is its own column). int8 / int4 are quantized from bf16 at load (HQQ g32 for
int4), which is in the load time.

| weights | load | AdaLN tables | per step | denoise | decode + audio | peak GPU | host RSS |
|---|---|---|---|---|---|---|---|
| bf16 `--stream-blocks` | 228.8 s | 139.7 s | 6.30–6.38 s | 25.34 s | 6.90 s | 10700 MiB | 87.7 GB |
| int8 `--stream-blocks` | 290.6 s | 133.9 s | 6.46–6.53 s | 25.96 s | 6.89 s | 10280 MiB | 83.5 GB |
| int4 `--stream-blocks` | 230.4 s | 137.9 s | 6.45–6.49 s | 25.89 s | 6.90 s | 10138 MiB | 69.3 GB |
| int4 resident | 219.5 s | 132.0 s | 6.41–6.46 s | 25.73 s | 6.91 s | **23207 MiB** | 67.2 GB |

- int4 streamed == int4 resident, byte-identical.
- Streaming costs nothing at 480p on this card: bf16, int8 and int4 run the
  same step (6.3–6.5 s). int4 buys VRAM only when resident (23.2 GB, it fits
  the 24 GB card), and host RAM: the host RSS is the load's peak (bf16 read
  + quantization), not a steady state.
- The AdaLN table pass is 130–140 s of every run here (no `--tables`; the
  Server Edition's is ~46 s).
- Not run: int8 resident (35 GB of blocks).

PSNR (ffmpeg, Y / average) and frames (`strip-480p.jpg`, rows top to bottom:
bf16, int8, int4, int4 DiT with int8 embeddings, int4 DiT with int4
embeddings; frames 0 / 60 / 120):

| pair | Y | average |
|---|---|---|
| bf16 vs int8 (DiT) | 15.6 dB | 20.2 dB |
| bf16 vs int4 (DiT) | 9.4 dB | 14.0 dB |
| int4 DiT: bf16 vs int8 embeddings | 16.0 dB | 20.5 dB |
| int4 DiT: bf16 vs int4 embeddings | 15.3 dB | 19.9 dB |

Every clip is clean: a red fox trotting left to right through snow at dawn,
then stopping beside a young pine. bf16 and int8 keep the same shot (sun
behind a distant treeline); the int4 DiT moves the camera in among the trees
(another sample of the scene, 9.4 dB). The int4 DiT clips from int8 and int4
embeddings keep the int4 clip's shot, at 15–16 dB: the encoder's int4 moves a
clip about as much as the DiT's int8 does.

## Not done

- 768p: the command was dropped to stay inside the shared balance (other
  agents' pods were spending $12.7/h; $35.2 at the start, $20.9 at the end of
  this round), so there is no 768p number here.
- No stored int4 DiT (`h3 quantize --weights int4`): every int4 / int8 run
  quantized at load.

## Cost

One pod, ~83 min at $0.89/h: about $1.25.
