# 2026-12-14: every text encoder and decoder of the FastH3 releases (RunPod Server Edition)

Pod `4fayaffkgts2nk`: RTX PRO 6000 Blackwell Server Edition (sm_120),
600 W power limit, 2430 MHz max SM clock, driver 595.112.07, 97887 MiB;
RunPod secure cloud US-NE-1, no network volume, 400 GB container disk,
128 vCPUs, 2 TB RAM, $2.69/h, `H3_POD_HOURS=3` backstop. The pod was created
at 20:20:20 UTC with `scripts/runpod/pod.py`, using a copy that swapped the
image for fastvideo-rs's build base `ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-d124c1066ca42695`
so that both repos could be built on the pod. The last command's `terminate`
ended the pod at 21:43 UTC (REST unreachable; the GraphQL path answered).
That is about 1 h 23 min, roughly $3.7. GraphQL lists no pod of this round
afterwards.

Binary: branch `enc-work` 1b64d3a, built on the pod with `cargo build
--release -p h3-cli --no-default-features --features wgpu,cuda-13` (49 s on
128 cores; cuBLAS 13.8.0.4 from fastvideo-rs's `cuda-13.pins`). The
commands are the `cmd*.sh` files here. Presigned URLs appear as `<url>`, or
as the `@GET:…@` / `@PUT:…@` placeholders they were written with. Command 6
was fastvideo-rs's run (that repo's
`docs/runs/2026-12-14-runpod-pro6000-encoders`). `common.sh` holds the clip,
frame and comparison helpers, and `logs/` holds every command's output
(`out-N.log`), the boot log and each run's own log.

## Weights

- **R2 at boot**: `H3_R2="h3-base:text_encoder,tokenizer,vae,audio_vae
  fasth3-qad-v2:transformer,fastvideo_inference.json fasth3-trim-8step:vae
  fasth3-omni-8step-v1 auxiliary/tae open-h3-regenerate-2k:vae_fast"`
  fetched 200.50 GB in 1627 s. That is 0.12 GB/s, with 36 slow GETs cut by
  weights-rs's watchdog. This data centre was slow: an earlier round's pod
  ran at 0.81 GB/s.
- **The Hub on the pod** (`weights plan -j 16`, `hf-files.txt`): QAD-v2's
  `text_encoder/` @ a0dc05a and Omni-NVFP4-QAD's `vae_decoder_nvfp4{,_fast}/`
  @ f01e6a2, 18.19 GB in 157 s. SHA-256 against the Hub's LFS oids: 6 / 6 OK.
- **Trim's INT8 VAE file** was already in R2
  (`fasth3-trim-8step/9edcb65…/vae/minimax_h3_video_vae_int8_convrot.safetensors`,
  2137493384 B, Hub oid f11f8b9b…). Its bytes were not hashed this round.
  Note that the clip and roundtrip numbers below come from those bytes.

## Published to R2 (add-only)

| key prefix (`fv-weights/weights/…`) | files | bytes |
|---|---|---:|
| `fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/` | `text_encoder/` (4 shards, index, config, tokenizer / processor files), `sha256.txt` | 16472689308 |
| `fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/` | `vae_decoder_nvfp4/{config.json, decoder-nvfp4.safetensors}`, `vae_decoder_nvfp4_fast/{…}`, `sha256.txt` | 1715788293 |

- **How**: the files went up from the pod as presigned single PUTs (every
  file is under 5 GiB), 16 at a time. Every key was checked absent when it
  was presigned.
- **Earlier write**: `vae_decoder_nvfp4/config.json` had been written from
  the agent sandbox before this round, by a stalled Hub→R2 stream. It was
  left as it was. Its SHA-256 (704f7398…) equals the Hub file's, hashed on
  the pod.
- **Retries**: two shards answered 500 under the parallel PUTs, and a
  sequential retry stored both (cmd 8).
- **Read back**: every object was read back from R2 on the pod and hashed
  (cmd 9). All 19 match: the Hub's LFS oids for the weights, and the files
  hashed on the pod for the rest (`logs/out-9.log`).
- **`sha256.txt`**: one per tree, holding paths relative to the revision
  folder.

## Checks

`h3 check --backend cuda`: **211 / 211** (3e-2) in 16 s.

## Text encoders

The fox prompt (33 tokens), `h3 encode --model-dir h3-base`. Peak is the GPU
memory `nvidia-smi` saw, sampled every 500 ms. The int8 tree was written on
the pod by `h3 quantize-encoder` (25.1 GB in 88 s). The embeddings are
compared against bf16 resident by `cmp.py`.

| encoder | on disk | open (resident) | prompt resident / stream | peak resident / stream | vs bf16: rel / cos / min row cos |
|---|---:|---:|---:|---:|---|
| bf16 (`text_encoder/`) | 66.7 GB | 9.5 s | 0.1 s / 8.8 s | 47189 / 2549 MiB | 0 (stream = resident exactly) |
| int8 (`text_encoder_int8/`, Q8 weight-only) | 25.1 GB | 5.2 s | 0.2 s / 4.4 s | 24661 / 2133 MiB | 2.86e-3 / 0.999996 / 0.99952 |
| **nvfp4** (QAD-v2's `text_encoder/`, W4A4) | 16.5 GB | 14.6 s | 0.1 s / 13.8 s | 13783 / 1207 MiB | 1.68e-1 / 0.99966 / 0.98627 |

- **Placements agree**: stream and resident are bit-identical for every
  format.
- **NVFP4's error is in the norms, not the direction**: its rel 0.17 with
  cos 0.9997 says the rows' norms move, not their directions. The release
  runs this too: FastVideo's `MiniMaxH3SerializedNVFP4LinearMethod`
  quantizes the activations under a unit global scale, as here (its
  `_nvfp4_x_global_scale` is 1). It is not compared against FastVideo's
  own encoder output.
- **NVFP4 is slow to read**: streaming it is slower than bf16 (13.8 s
  against 8.8 s for 16.5 GB against 66.7 GB). The host-side work per layer
  is not profiled.

QAD-v2 clips (`fasth3-qad-v2`, W4A4 DiT, LynnReal VAE; 1344×768×124, seed
7, `--embeds` from each encoder's gallery):

| clip | denoise (8 steps) | decode | peak | vs the bf16-encoder clip (Y / avg dB) |
|---|---:|---:|---:|---|
| bf16 encoder | 28.02 s (3.47–3.60) | 5.72 s | 27255 MiB | — |
| int8 encoder | 28.04 s | 5.55 s | 27255 MiB | 16.3 / 20.8 |
| nvfp4 encoder | 28.04 s | 5.54 s | 27255 MiB | 15.1 / 19.5 |

All three are clean and show the same fox, forest and light at dawn
(`sheet-qad.jpg`, rows 1–3, frames 0 / 60 / 120). The 15–16 dB is the
other-sample band of the quantized recipes (int8 against bf16 was 14 dB in
`2026-11-18-runpod-text-encoder`). The AdaLN tables were computed per run
(51–63 s, no `--tables`).

## Video decoders

Two kinds of comparison:

- **`vae-roundtrip`**: the bf16-encoder clip above, encoded by the base VAE
  and decoded by each decoder from the same latents (`rt-all`, `--repeat 2`;
  each decoder alone again for its own peak, `rt1-*`). PSNR is over all
  channels, as the binary prints it; cmd 7 gives ffmpeg's Y / avg between
  pairs.
- **`generate`**: QAD-v2 with `--vae-decoder` / `--preview --tae`, the same
  latents as the bf16-encoder clip (its WAV is byte-identical in each).

| decoder | file | decode 124 frames (roundtrip, two runs) | vs input | vs released | peak of a roundtrip alone (incl. the encode, 2389 MiB) |
|---|---|---:|---:|---:|---:|
| released (base VAE, bf16) | `h3-base/vae` | 8.71 / 8.56 s | 33.90 dB | — | 8313 MiB (all decoders) |
| LynnReal bf16 (26 blocks) | `fasth3-trim-8step/vae` | 6.77 / 6.70 s | 34.34 dB | 41.53 dB | 4597 MiB |
| **LynnReal INT8 ConvRot** | `…/minimax_h3_video_vae_int8_convrot.safetensors` | 8.27 / 8.34 s | 34.34 dB | 41.51 dB; **56.6 dB Y / 57.4 avg against LynnReal bf16** | 3029 MiB |
| **NVFP4 decoder (36 blocks)** | `vae_decoder_nvfp4/decoder-nvfp4.safetensors` | 5.72 / 5.84 s | 33.71 dB | 41.83 dB (41.9 Y / 45.8 avg) | 2948 MiB |
| **NVFP4 fast decoder (8 blocks)** | `vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors` | 2.37 / 2.80 s | 30.39 dB | 30.98 dB (31.1 Y / 35.5 avg; 31.3 Y against the 36-block one) | 2389 MiB |
| fast VAE (Sana ViT, 24 layers) | `open-h3-regenerate-2k/vae_fast/…` | 3.14 / 3.57 s | 32.53 dB | 35.21 dB (35.5 Y) | 8181 MiB |
| **TAEH3** | `auxiliary/tae/taeh3.safetensors` | 2.01 / 2.30 s | 27.15 dB | 27.36 dB (27.7 Y) | 2389 MiB |

In `generate` (QAD-v2, its own LynnReal bf16 decode as the reference):

| `generate` | decode | peak | vs LynnReal bf16 decode, same latents (Y / avg dB) |
|---|---:|---:|---|
| `--vae-decoder fasth3-trim-8step/vae` (INT8) | 7.13 s | 25591 MiB | 55.9 / 56.9 |
| `--preview --tae taeh3` | 0.99 s | 23927 MiB | 27.1 / 31.3 |
| `--encoder-weights nvfp4 --encoder-nvfp4 … --vae-decoder vae_decoder_nvfp4_fast` (the CLI path, both new flags; prompt encoded streamed in 14.6 s) | 1.77 s | 24215 MiB | 30.4 / 34.8 against the nvfp4-encoder clip (WAV byte-identical: the same latents) |

Every decode is clean (`sheet-rt.jpg`, the roundtrip rows in the table's
order; `sheet-qad.jpg` rows 4–6): no seams, tiling marks or colour shifts.
The fast NVFP4 decoder and TAEH3 are softer in fine texture (fur, needles).

- **INT8 is LynnReal**: the INT8 ConvRot file decodes LynnReal's picture to
  56–57 dB, with the rotation undone in the decode loop.
- **INT8 is not faster**: it costs 8.3 s against bf16's 6.7 s. Its weights
  are expanded into bf16 per GEMM, as int8 linears are here; there is no
  int8 tensor-core path.
- **Memory**: the "GB more device memory" lines of the single runs are
  LynnReal 2.12, INT8 0.62, NVFP4-36 0.22, NVFP4-8 0.00, fast VAE 5.66,
  TAEH3 0.00. These are the decoder's own weights plus scratch beyond the
  encode's.

### TAEH3 with the release variants

- **QAD-v2** (LynnReal VAE family; `--preview --tae`): clean, the same fox
  (above).
- **FastH3 Omni 8-step** (base VAE family; Ref2VA, the frog image from
  fastvideo-rs, `--variant fasth3-omni --variant-dir fasth3-omni-8step-v1`):
  - Released decoder: load 95.1 s, prompt 50.6 s (7253 rows), denoise
    112.84 s (8 × 13.90–14.20 s), decode 7.31 s, peak 60213 MiB.
  - TAEH3: decode 1.01 s, peak 55637 MiB.
  - Comparison: 32.4 dB Y / 35.9 avg between the two, with the WAV
    byte-identical. Both are clean, the same frog and studio
    (`sheet-omni.jpg`).
- **Not run with TAEH3**: Trim bf16, Trim-FP8, Omni-FP8 and Omni-NVFP4. The
  decode path does not depend on the DiT, and these share a VAE family with
  QAD-v2 (Trim, Trim-FP8) or with Omni (Omni-FP8, Omni-NVFP4). Their trees
  were not fetched this round.

## Not done here

- **No FastVideo reference run**: the NVFP4 text encoder and decoders are
  held to the release's layout by fixtures cut from the real files
  (`h3-core/tests/fastvideo_encoders.rs`). Their outputs are not compared
  with FastVideo's own run of them.
- **No int8 activations**: the INT8 ConvRot decoder runs W8A16. FastVideo
  / ComfyUI's int8 activation path is not ported.
- **Peaks are whole-process**: the peak numbers are whole-process
  `nvidia-smi` samples (500 ms); a decoder's own peak inside `generate` is
  not isolated.
