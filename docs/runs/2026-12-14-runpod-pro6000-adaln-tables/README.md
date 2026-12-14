# 2026-12-14: AdaLN tables for every preset, RTX PRO 6000 Server Edition

The owner asked to "precompute ALL AdaLN tables for all relevant models and
store in R2 and the shared volume". The same rounds put the quantized FastH3
trees on the EU volume ("make sure all weights are published"; the R2 side is
fastvideo-rs's `weights-r2.tsv`).

## Hardware

Three RunPod pods in EU-RO-1 with the EU volume `bz0ofkfx45` mounted, one after
the other (never two at once), each:
NVIDIA RTX PRO 6000 Blackwell Server Edition, driver 595.112.07, power limit
600 W, 2430 MHz max SM clock, 97887 MiB; 256 cores, 755 GB RAM, 750 GB
container disk, $2.69/h.

| pod | created / deleted (UTC) | binary | what |
|---|---|---|---|
| `1v6c57cvoua3yr` | 19:51 / 21:44 | h3-rs 859226c + `--check` (0ab3739) | inventory, F16 tables, comparisons, volume copies, F16 verification clips; cmd 6 hung (below) and the pod was deleted from the sandbox |
| `ciqnj5depj05an` | 21:47 / 22:07 | 13d5c81 (`--f32`) | F32 tables; deleted from the sandbox after a variable clash in its script (`clip` sets a global `n`) lost the comparisons |
| `u7wztin2go9gai` | 22:08 / 22:27 | 13d5c81 (`--f32`) | F32 verification (`pod2-cmd1-f32-tables.sh`); it stopped itself when one variant did not reproduce |

Commands: `cmd1-inventory.sh` … `cmd6-f32-tables.sh` (pod 1),
`pod2-cmd1-f32-tables.sh` (pods 2 and 3), with `common.sh`; `@GET:key@` / `@PUT:key@`
stand for presigned URLs of the `h3-runs` bucket, filled in when queued.
Logs: `out1.log` … `out6.log`, `boot-pod1.log` (pod 1), `out-pod2.log`, `out-pod3.log`, `boot-pod3.log` (URLs and signatures scrubbed). Frames 0 / 60 / 120: `plug4-own.jpg`, `plug4-t32.jpg`, `plug4-t16.jpg`, `qad-own.jpg`, `qad-t32.jpg`.

## Which tables

The 20 presets of `h3_core::variant`, by task and transformer (a table records
`h3.transformer`, and Ref2VA's `transformer_ref` has its own modulation):

| table | preset | task(s) | transformer | timesteps |
|---|---|---|---|---|
| `h3` | h3 | T2VA, FL2VA | base `transformer` | 99 (49-step ladder + keyframe clock + 1) |
| `h3-ref` | h3 | Ref2VA | h3-ref2va `transformer_ref` | 99 |
| `h3-25step` | h3 `--steps 25` (ComfyUI's template) | T2VA, FL2VA | base | 51 |
| `h3-plug4`, `-ref` | h3-plug4 (= draft) | T2VA·FL2VA / Ref2VA | base / `transformer_ref` | 9 |
| `h3-turbo4`, `h3-turbo8` | h3-turbo4 / -turbo8 | T2VA, FL2VA | base | 9 / 17 |
| `h3-turbo4-ref`, `h3-turbo8-ref` | h3-turbo4-ref / -turbo8-ref | Ref2VA | `transformer_ref` | 9 / 17 |
| `h3-cfg` | h3-cfg | T2VA, FL2VA | base | 99 |
| `fasth3-v1` | fasth3-v1 (base + `vsa-datafree` diff) | T2VA | base | 10 |
| `fasth3-v2` | fasth3-v2 | T2VA | h3-8step `transformer` | 18 |
| `fasth3-trim` | fasth3-trim (ComfyUI NVFP4 file) | T2VA | `fastvideo_fasth3_trim_8step_nvfp4.safetensors` | 18 |
| `fasth3-trim-bf16`, `-fp8` | fasth3-trim-bf16 / -fp8 | T2VA | their `transformer` | 18 |
| `fasth3-qad-v2` | fasth3-qad-v2 | T2VA | `transformer` | 18 |
| `fasth3-omni`, `-fp8`, `-nvfp4` | fasth3-omni / -omni-fp8 / -omni-nvfp4 | Ref2VA | their `transformer_ref` | 17 |
| `pika-flex`, `-ref` | pika-flex | FL2VA / Ref2VA | base / `transformer_ref` | 13 |
| `pika-plug4`, `-ref` | pika-plug4 | FL2VA / Ref2VA | base / `transformer_ref` | 9 |
| `longlive-h3` | longlive-h3 | T2VA, Ref2VA (memory pictures) | its `transformer` | 12 (the chunk clocks of nfe 3 and 4) |

Not tabled: `regen-2k` (its `Sigmas` sampler computes its own tables with the
Sharp curve branches and never reads a file; `adaln-tables` now refuses it).
T2VA and FL2VA share a table (same transformer and clocks). The volume's
`fasth3-v1-bf16/` (66 GB, no `.complete`, no recorded source) was not used:
`fasth3-v1` is the base plus the 4-step LoRA's `vsa-datafree` diff, as the
earlier `v1-vsa.tables`. Each file holds every timestep `adaln-tables` computes
for its preset, a superset of `pipeline::plan_timesteps` (`serve`), so it also
serves `serve --tables`.

`h3 adaln-tables … --out FILE --check` (new, 0ab3739) reads no weights: format
`adaln/1`, `h3.variant`, `h3.transformer`, loads at the preset's shapes, a row
for every timestep it would compute and every plan timestep. Every table here
passed it (and the three F32 tables of pod 3).

## Cost

Each table streams the 13 B modulation weights once: 160–215 s on the base DiT
whatever the number of timesteps (h3 99 rows 183.5 s, h3-plug4 9 rows 183.1 s),
63–100 s on the fetched quantized trees, 216 s for Trim bf16 read from the
volume (not staged). Three at a time on one card (pods 2 and 3): three
tables in 200–237 s.

## Results, F16 (pod 1, `20261214-h3-859226c`)

24 tables, 5.84 GB. SHA-256 (whole files; the metadata order can change a
file's hash between runs, `tsum` hashes the payload):

| table | bytes | sha256 |
|---|---|---|
| fasth3-omni-fp8 | 164875580 | 8f0d52c4b5246a77518a4390e5f997bc36d5c27e21261fc30dcc0b72bb4da907 |
| fasth3-omni-nvfp4 | 164875580 | 4a1f75786625c269a3d853a6e690d7642cd80700d40f2c026f14d0ec44847fc7 |
| fasth3-omni | 164875580 | 77db9e380345984c43bb90dff3a310f804624abc2066f8c2d4586b8c04ac2912 |
| fasth3-qad-v2 | 174573888 | 405f960918f1b6a3031f698623bcd58854bf909fff5dd9f86530c033018a4b62 |
| fasth3-trim-bf16 | 146704048 | 585e6d69e4ff4a24eb493d854bd48f4ea9ec57110d78e9fd72b9ffa3f2cb75fa |
| fasth3-trim-fp8 | 146704040 | d2e87d87193266a596318a610f1e17ed45c5b4be55a3bea111d3f59604e1dfb9 |
| fasth3-trim | 146704072 | b16d0fa9495b9a68f3f03acf2ed0a1d881d16bac5112e5e1045273eaafe8d8b9 |
| fasth3-v1 | 96987368 | 8d49090f9eaee37242994c4bf60d8a273de6bec6dafd461e01e0da69a6f23191 |
| fasth3-v2 | 174573888 | 5597515a717118d8391ec9007c2aa9ef611cb6695a7710aea3e34d2e08e756e6 |
| h3-25step | 494618084 | b7a2df08c30c59dd13f9b23b2b6a15e0d419cb71707ce00eaa6648ca777c4957 |
| h3-cfg | 960136884 | 758ff7abd27d1280c49a1fa3456ba23296a9db4922da95451d61b8317a2a8fc8 |
| h3-plug4-ref | 87289012 | 453a963e5db57053ff27ba403a24a047ebec2f072f859ddd7e9d3f9647e79344 |
| h3-plug4 | 87289012 | 74877baed9495bb3d5d020822facb01befa4ce14c26eab277bfa55cf9f8f1529 |
| h3-ref | 960136884 | e79f305cefd465f7fe03fde449e4b6dab1f69e863ff127e847bd0e96e4f7eb4a |
| h3-turbo4-ref | 87289020 | dae3f4b7d16d340e60aa4b8f5f7be2849067ffecb2f7c6a26d0dccdc1a6ecb20 |
| h3-turbo4 | 87289012 | 66d83f48d9a7242c23d8c75ac137c4aff2a4c018f5dabd0f3f00d8254912c025 |
| h3-turbo8-ref | 164875580 | 47cdad899936a2b3ad2563eb1b70f3c5464ed89355a1e3f769eb1606d0d74465 |
| h3-turbo8 | 164875572 | 10403b06a5b72f5313ff97b33c3a355779ef6d3caed588e10f566547b1198be2 |
| h3 | 960136876 | abcc3d716c65c1b7efff6c0f128c162e283b08215fce85161fb499ee6e35171f |
| longlive-h3 | 116384008 | f257993ec83db6ccc24e3973e8c8b13fe3f66d8735bb69476bbfc3c645c76d7a |
| pika-flex-ref | 126082324 | 9d336187b0557c3c3d6305ad788b140c7733ff2cd92c82b27429c23fd07c1639 |
| pika-flex | 126082324 | ebe7e03b100d6e6bdf333b0485b616f1c73a850f20dad1eb27bb376cac7d6450 |
| pika-plug4-ref | 87289012 | 8dd7ae6a3b6b2feb8cba9a6e6956e7fd315f9071fbd08a399ace715d9089e04c |
| pika-plug4 | 87289012 | de9f763ec2af1f1f680e901c17c7398cf71c91a3e07007ea27189a835e002c78 |

Stored: R2 `fv-weights/weights/h3-rs/tables/20261214-h3-859226c/<table>.adaln.safetensors`
with `sha256.txt`, `.complete`, `.fv-source` (server-side copies from `h3-runs`,
every object read back in the sandbox against `sha256.txt`); the EU volume
`/workspace/weights/h3-rs/tables/20261214-h3-859226c/` (written as
`.tmp-20261214-h3-859226c`, `sha256sum -c` on the volume, markers, renamed).

### Against the earlier tables (payload SHA-256, rows over common timesteps)

| new | earlier | result |
|---|---|---|
| h3 | volume `h3-rs/tables/base.tables` | identical payload |
| h3-25step | `base25.tables` | identical payload |
| pika-flex | `pika.tables` | identical payload |
| h3-plug4 / h3-plug4-ref | `h3-rs/plug4/plug4.tables` / `plug4-ref.tables` | identical payload |
| fasth3-omni | R2 `20261210-h3-0.2.0/fasth3-omni` | identical payload |
| longlive-h3 | R2 `20261210-h3-0.2.0/longlive-h3` | identical payload |
| fasth3-v2 | `v2.tables` | 28 628 values differ, max 0.0625 (F16 ulps; an older h3) |
| fasth3-omni | volume `omni.tables` | 23 970 values differ, max 0.0625 (same) |
| fasth3-v1 | `v1-vsa.tables` | 5.0 M values differ, max 0.0156 |
| fasth3-v1 | `v1.tables` | 47.9 M values differ, max 1.25 (another adapter: the dense diff) |
| pika-flex-ref | `pika.tables` | differs (`transformer_ref`, expected) |

Within the new set: h3-cfg = h3 and h3-plug4 = h3 on their common rows (those
adapters do not touch the modulation), pika-flex = h3; h3-turbo8 differs from
h3 (Turbo 8 v1.2's rank-16 `adaln_proj` pairs). A turbo8 run given
h3-turbo4's table is refused with the adapter message.

### Verification: F16 files do not reproduce the run's own tables

288p (480×288), 124 frames, seed 7, the fox prompt from `--embeds`, CUDA. The
same `generate` with its own tables (computed in f32 in the run, ~50 s of
`adaln`) and with `--tables`:

| variant | own vs F16 `--tables` | F16 new vs F16 earlier |
|---|---|---|
| h3-plug4 | PSNR Y 16.3 / avg 21.0 dB | byte-identical (`plug4.tables`) |
| h3-turbo8 | Y 20.0 / avg 24.7 dB | |
| fasth3-qad-v2 | Y 18.3 / avg 22.7 dB | |

The same scene and composition, other detail (`plug4-own.jpg` /
`plug4-tab.jpg`): F16 storage rounds every row (2⁻¹¹ relative), and a few-step
sampler turns that into another sample of the scene, like the 8-bit recipes'
14–18 dB band. So F16 tables are consistent with each other but are not the
run that computes its own. `adaln-tables --f32` (13d5c81) stores the rows as
computed (twice the size).

### F32 tables (pod 3; not published)

The same 288p clips, own tables against `--f32` tables from `adaln-tables`
(13d5c81, `out-pod3.log`):

| variant | table rows | own vs F32 `--tables` |
|---|---|---|
| h3-plug4 | 9 | **byte-identical** (video and audio) |
| fasth3-qad-v2 | 18 | PSNR Y 17.6 / avg 22.1 dB |

So F32 storage removes the F16 rounding, and the plug4 run is reproduced bit
for bit. The QAD-v2 one is not. `generate` computes its rows in one batch of
its own plan's timesteps (`pipeline.rs`, `all_ts`). `adaln-tables` computes the
superset for the preset in one batch (18 rows for the 8-step presets: the
video and audio ladders, the keyframe clock, 1). Each row comes from the same
`adaln_proj` GEMM, but with another row count. The likely cause is that the
GEMM's rounding depends on its shape. That is not verified: plug4's 9 rows are
probably its run's whole batch, and QAD-v2's run uses fewer than 18. A table
that reproduces every run needs rows that do not depend on the batch: one row
per call, or the run's exact batch per task. That is a change to
`adaln_tables` and re-bases every run's own-table bits, so it is left to the
owner. The full F32 set was not computed or published: pod 3 stopped by design
when QAD-v2 failed. Another pod would have taken the RunPod balance (16.90
dollars, other sessions spending 5.62 dollars/h) close to the 10-dollar floor.
The three F32 tables pod 3 made (plug4, turbo8, QAD-v2) were not uploaded.

Spend: pod 1 1.88 h, pod 2 0.33 h, pod 3 0.31 h at 2.69 dollars/h, about
6.80 dollars.

## Volume

1.4 TB used before this round, 1.5 TB after (`du /workspace`); the volume is
1800 GB (RunPod API). Added (add-only, temporary name, `sha256sum -c` of each
tree's `sha256.txt` on the volume, `.complete` / `.fv-revision` / `.fv-source`,
rename): `fasth3-trim-8step-fp8` (25.6 GB), `fasth3-qad-v2` (43.9 GB),
`fasth3-omni-fp8` (50.9 GB), `fasth3-omni-nvfp4-qad` (39.7 GB), copied from the
pod's R2 fetch (59 files, 171.88 GB in 453.7 s with weights-rs 0.3.0 `-j 32`,
SHA-256 checked by weights). The copies took 8–16 s and the checks 9–19 s per
tree, faster than the volume's measured reads, so the read-back was probably
served from the pod's page cache. `fasth3-omni-8step-v1` (already there): its
21 files equal the Hub's 53e0d26 SHA-256 (fastvideo-rs `weights-sha256.tsv`),
17 s. The F16 table folder, and two flat copies of the
R2 20261210 tables that longlive-studio's catalog names
(`h3-rs/tables/fasth3-omni.adaln.safetensors` 9307b50f…,
`h3-rs/tables/longlive-h3.adaln.safetensors` bc4da90f…; missing before).

Seen and not touched: `fasth3-trim-8step-nvfp4/` is no longer the ComfyUI
single file fastvideo-rs lists in `FV_EU_VOLUME_TREES` (it now holds a
FastVideo-layout `transformer/nvfp4_weights.safetensors` tree without
`.complete`); the ComfyUI file is in `fasth3-trim-8step-nvfp4.broken-2026-12-03/`
and a copy in `fasth3-trim-8step-nvfp4-comfy/` (no `.complete`). This round
took the file from R2 (`f66c13dc…`).

## Pod 1's cmd 6

`cmd6-f32-tables.sh` ran two tables with `&` and a bare `wait`, which also
waits for the command's own progress-upload loop: it never returned, the boot's
per-command timeout is 7200 s and the pod has no shell, so the pod was deleted
through GraphQL at 21:44 and the F32 work moved to a new pod (`wait "${pids[@]}"`).
