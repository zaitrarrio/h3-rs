# 2026-12-14: FastVideo's quantized FastH3 releases (RunPod Server Edition)

Pod `735wp0bqvoloxl`: RTX PRO 6000 Blackwell Server Edition (sm_120),
600 W power limit, 2430 MHz max SM clock, driver 595.112.07, 97887 MiB;
secure cloud, no network volume, 400 GB container disk, $2.69/h,
`H3_POD_HOURS=3.5` backstop. Created 17:04:57 UTC with
`scripts/runpod/pod.py`; it terminated itself (the last command's `terminate`) at 18:54 UTC, ~1 h 49 min, about $4.90; GraphQL lists no pod of this round afterwards.

Branch `h3-quant-work` (61fbb9c, f55a56e; the Omni clips and the last
check with 58b89a8's binary). Commands are the `cmd*.sh` files here (the
presigned URLs are `@GET:…@` / `@PUT:…@` placeholders, as they were
written); `common.sh` holds the clip, frame and comparison helpers.

## Weights

- Boot, `H3_R2="h3-base fasth3-trim-8step"` from R2 `fv-weights`:
  121.64 GB in 149.6 s (0.81 GB/s), weights-rs `plan -j 32`.
- The four new releases from the Hub on the pod (`weights plan -j 16`, a
  plan of `resolve/<rev>` URLs): 151.54 GB in 354 s (0.43 GB/s); SHA-256
  against the Hub's LFS oids, 36 / 36 OK.

| tree | Hub repo @ rev | size |
|---|---|---|
| `fasth3-trim-8step-fp8` | FastVideo/FastVideo-FastH3-Trim-8-Step-FP8 @ 0a358bc | 21.3 GB |
| `fasth3-qad-v2` | FastVideo/FastH3-QAD-v2 @ a0dc05a | 39.6 GB |
| `fasth3-omni-fp8` | FastVideo/FastH3-Omni-FP8 @ aa4da10 | 50.9 GB |
| `fasth3-omni-nvfp4-qad` | FastVideo/FastH3-Omni-NVFP4-QAD @ f01e6a2 | 39.7 GB |

Fetched: `transformer/` (`transformer_ref/` for Omni) and
`fastvideo_inference.json`. Not fetched: the INT8 LynnReal VAE, the NVFP4
text encoder, the NVFP4 VAE decoders, the `.pt` AdaLN tables. Trim-FP8 and
QAD-v2 ship the same LynnReal `vae/` as Trim (LFS oid 73fc5a61…, config
blob 4fba922 in all three), so the pod linked Trim's.

## Published to R2

`fv-weights/weights/<tree>/<Hub rev>/` (add-only, new folders), from the
pod through presigned PUTs (files over 4.5 GB as 1 GiB multipart parts),
one curl at a time: 151.5 GB in 3876 s (39 MB/s). `fastvideo_inference.json`,
`transformer/` or `transformer_ref/` (shards, index, config,
`nvfp4_weights.safetensors` for the NVFP4 trees), and a `sha256.txt` per
tree (the Hub's LFS oids for the weights; small files hashed from R2).
Sizes checked against the Hub after the uploads completed; the bytes were
not read back. Trim-FP8 and QAD-v2 also got `vae/config.json` +
`vae/diffusion_pytorch_model.safetensors` as server-side copies of
`fasth3-trim-8step/9edcb65…/vae/` (SHA-256 on the pod: 73fc5a61… /
096b26ac…, the Hub's oid), so each tree is complete for `--variant-dir`.
Trim bf16 was already `fasth3-trim-8step/9edcb65…` (with its `vae/`).

## Checks

| binary | result |
|---|---|
| main 06523ed, CUDA | 205 / 205 |
| branch 61fbb9c–f55a56e, CUDA | 203 / 211: the new NVFP4 cases pass, 8 VSA cases fail (below) |
| branch 58b89a8, CUDA | **211 / 211** |

New cases on CUDA (relative error against the CPU, tolerance 3e-2):
- `linear nvfp4 200x256x320 parts [128, 128, 64]` (fused parts with
  alphas 1 / 0.25 / 2, one FP4 GEMM per part) and `37x64x96 parts [64, 32]`
  (emulation), W4A16: 3.03e-3 / 3.77e-3;
- the same under W4A4 at a fixed activation encode of 1 and 3.7:
  2.55e-3 / 2.44e-3 and 2.64e-3 / 2.63e-3.

The 8 VSA failures (`vsa tile128 d64` and `tile64 d128`, gate / no-gate,
with and without qk8, rel 0.2–0.8; their pv8 and dense-plan siblings
passed) were not a kernel change: the new NVFP4 cases drew from the shared
`Rng`, so every case after them got other inputs, and these f32-input
sparse cases then failed on CUDA. 58b89a8 gives the new cases their own
`Rng`, which restores main's inputs. With it all 211 pass, and the eight cases give main's numbers to the digit (e.g. `vsa tile128 d64 gate` 5.22e-3). These VSA cases are sensitive to their draws on CUDA; that is not fixed here.

## Clips

T2VA: 1344×768×124, seed 7, the fox prompt's embeddings (`h3 encode`
on the pod), `--backend cuda`. Ref2VA (Omni): the fox image, the
campfire prompt, same canvas and seed. Times from the binary's own lines;
peak from `nvidia-smi` sampled every 500 ms.

| clip | load | AdaLN | denoise (per step) | decode | total | peak |
|---|---|---|---|---|---|---|
| Trim bf16 | 87.5 s | 0.42 s | 42.93 s (5.29–5.42) | 7.65 s | 51.90 s | 48413 MiB |
| Trim bf16 `--weights mxfp8` | 84.7 s | 0.36 s | 33.84 s (4.15–4.65) | 6.48 s | 41.41 s | 35551 MiB |
| Trim-FP8 | 220.8 s | 0.38 s | 42.92 s (5.29–5.42) | 6.28 s | 50.74 s | 48413 MiB |
| QAD-v2 (W4A4, default) | 24.6 s | 50.17 s | 29.34 s (3.62–3.81) | 6.48 s | 86.74 s | 27760 MiB |
| QAD-v2 `H3_NVFP4_A4=0` (W4A16) | 20.1 s | 46.83 s | 52.67 s (6.50–6.64) | 6.63 s | 106.77 s | 26365 MiB |
| Omni-FP8 Ref2VA (58b89a8) | 75.1 s | 58.41 s | 115.18 s (14.11–14.55) | 8.46 s | 193.33 s | 60191 MiB |
| Omni-NVFP4-QAD Ref2VA, W4A4 (58b89a8) | 27.1 s | 56.42 s | 84.32 s (10.43–10.63) | 8.44 s | 160.11 s | 32577 MiB |

Omni's reference image is 7211 prompt rows: the prompt pass took 67.1 /
63.9 s on top (the encoder on the GPU, every run; not in `total`).

- Trim-FP8 runs W8A16: the codes are dequantized at load, so the forward
  is Trim bf16's (same step times, same peak). Its 220.8 s load was the
  per-element dequantization; 58b89a8 decodes through a 256-entry table on
  every core (Omni-FP8, 50.9 GB of FP8 shards, then loaded in 75.1 s, against 259 s with the 61fbb9c binary in an earlier failed attempt).
- QAD-v2's AdaLN column is the table pass over its 50 blocks (no
  `--tables` given); Trim's 42-block preset reads none either but its
  pass is small (0.4 s).
- Trim / Trim-FP8 / QAD-v2 decode with the LynnReal VAE (`vae/` of the
  variant dir).

Frames 0 / 60 / 120 of each clip are the `*.jpg` here. Every clip is a
coherent red fox trotting through snow in a pine forest, no artifacts.
Recipes are other samples of the scene, not the same frames:

| pair | PSNR Y |
|---|---|
| Trim bf16 vs `--weights mxfp8` | 14.4 dB |
| Trim bf16 vs Trim-FP8 | 15.5 dB |
| QAD-v2 W4A4 vs W4A16 | 14.3 dB |
| Omni-FP8 vs Omni-NVFP4-QAD | 17.7 dB |

The Omni clips: the fox of the reference image sitting by a campfire in a
snowy forest at night, the same fox in both, flames moving, clean.

## Cost

One pod, ~1.82 h at $2.69/h: about $4.90. The account balance went from $49.60 to $37.32 over the round (other charges on the account fall in that window too).
