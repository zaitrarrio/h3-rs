# 2026-12-14: batch-independent AdaLN rows and F32 tables, RTX PRO 6000 Server Edition

The owner asked to "make the AdaLN table rows batch-independent and publish F32
tables". In the previous round (`../2026-12-14-runpod-pro6000-adaln-tables`) an F32
table reproduced h3-plug4's own-table run byte for byte, but not
fasth3-qad-v2's (22.1 dB). The cause was that `adaln-tables` computed every
timestep of the preset in one GEMM, while `generate` computed only its plan's
timesteps. cuBLAS chooses its kernel by the row count, so a row depended on
its batch. h3-rs 1e859f1 now computes each timestep's row as its own one-row
GEMM (`H3Dit::adaln_tables`). `h3 check` has four new cases
(`adaln_batch_check`): a subset's rows must equal the full batch's exactly,
plain and with a LoRA branch on `adaln_proj`, and both must match the CPU.

## Hardware

Two RunPod pods in EU-RO-1 with the EU volume `bz0ofkfx45` mounted, one after
the other (never two at once). Each: NVIDIA RTX PRO 6000 Blackwell Server
Edition, driver 595.112.07, power limit 600 W, 2430 MHz max SM clock,
97887 MiB; 256 cores; container memory limit 94.0 GB (cgroup `memory.max`;
`free` shows the host's 755 GB); $2.69/h. Binary: h3-rs 1e859f1, built with
`--features cuda`.

| pod | created / gone (UTC) | what |
|---|---|---|
| `0pkptlgsmw6h15` | 23:46 / 23:52 | `pod1-cmd1.sh`: check passed (263 / 263); then 8 tables plus the encoder at once exceeded the 94 GB limit and four tables were killed (exit 137). The script only uploads after counting 24 tables, so it would have thrown its work away. Terminated from the sandbox. |
| `1qhpotivyfzyvf` | 23:53 / ~00:38 | `pod2-cmd1.sh`: check, then the encoder alone, then at most 3 tables at a time with the clips running beside them; each table is uploaded as soon as it is made, and any failure is retried alone. It terminated itself. |

Commands: `pod1-cmd1.sh` and `pod2-cmd1.sh` with `common.sh`. `@GET:key@` /
`@PUT:key@` stand for presigned URLs into the `h3-runs` bucket, filled in when
the command is queued. `publish.py` ran in the agent sandbox.
Logs (URLs scrubbed): `out-pod1.log`, `out-pod2.log`, `boot-pod2.log`,
`gpu-check.log` (pod 2), `publish.log`, and `logs/` (one per table, the
clips, the encode). `H3_CUDA_LT_NTH=0` pinned cuBLASLt's candidate for the
tables and clips, so timing could not choose different FP8 / FP4 kernels in
two runs. `check` ran without it.

## Check

`h3 check --backend cuda`: **all 263 checks pass** (tolerance 3e-2), on both
pods. The new cases:

```
adaln tables plain: a subset's rows == the full batch's rel 0.00e0  ok
adaln tables plain                                   rel 4.59e-3  ok
adaln tables lora: a subset's rows == the full batch's rel 0.00e0  ok
adaln tables lora                                    rel 6.53e-3  ok
```

## Byte identity

Setup: 480×288 (`--tier 288p`), 124 frames, seed 7, the fox prompt from
`--embeds` (encoded once on the pod). Each variant ran twice: once computing
its own tables, and once with `--tables` pointing at its F32 file.

| variant | own tables | `--tables` F32 | video (y4m) | audio (wav) |
|---|---|---|---|---|
| h3-plug4 | 260 s wall (adaln 63.7 s) | 170 s (adaln 0) | **byte-identical** | **byte-identical** |
| h3-turbo8 | 247 s (adaln 72.6 s) | 184 s | **byte-identical** | **byte-identical** |
| fasth3-qad-v2 | 127 s (adaln 66.8 s) | 57 s | **byte-identical** | **byte-identical** |

Before the fix, fasth3-qad-v2 was 22.1 dB apart. Wall times include loading
from the volume and the staged trees, with three table jobs running beside
the clips, so they are not timings. The `adaln` stage (63–73 s here,
~46 s in earlier rounds) shares the GPU and host with the table jobs: the
cost of the one-row GEMMs alone was not measured. Frames 0 / 60 / 120:
`plug4-own.jpg`, `turbo8-own.jpg`, `qad-own.jpg` (the `-t32` frames are the
same bytes).

## The tables

These are the same 24 tables as the F16 set (every preset but `regen-2k`,
each task's transformer `<preset>[-ref]`, plus `h3-25step`; the reasons are
in the previous round's README), written with `h3 adaln-tables … --f32`,
each passing `--check`. Times are each run's own figure, with three running
at once. The "MB" that `adaln-tables` printed was the F16 size (fixed in
this change: it now prints the file's size); the sizes below are the files'
bytes.

| table | timesteps | bytes | time | sha256 |
|---|---|---|---|---|
| `fasth3-omni` | 17 | 329,746,796 | 367.9 s | `62be3c2d046835b6d1ee2fc4aa451bb2a16e60e8fa79554e4231d2cabe12ec1e` |
| `fasth3-omni-fp8` | 17 | 329,746,796 | 309.9 s | `50a56997a95b8c8401e73045b29c083715101f0d83a8afe92bf7616ab64d3a0c` |
| `fasth3-omni-nvfp4` | 17 | 329,746,796 | 220.7 s | `8346b73de8a15e12cfa22e51c6b9ac0477bb3ca27304606e6bb406f8259d06c3` |
| `fasth3-qad-v2` | 18 | 349,143,408 | 93.5 s | `f4c45936ca213d5a6372c6cc07bc02c9b08e8f55ca9b45854dd235e557f65158` |
| `fasth3-trim` | 18 | 293,404,408 | 102.9 s | `edfe31ea927e1b40b06fc67aecc0dc31cb622a72901ed77408d7d569f6e0a7f7` |
| `fasth3-trim-bf16` | 18 | 293,404,376 | 223.9 s | `a7659d7dfe557ede0deaac1a2d62c7a9329a7ac75efe311e23cc268d6b2ad202` |
| `fasth3-trim-fp8` | 18 | 293,404,376 | 165.5 s | `b632f70d51e69d7978d5b73265ff13d374876dbd3dae2af7da025ca6d9acc291` |
| `fasth3-v1` | 10 | 193,970,480 | 234.5 s | `73957e1361f1f9439485cc145f0a372ad07bab77effaa5908b1a334a83e31697` |
| `fasth3-v2` | 18 | 349,143,400 | 382.2 s | `4feb401438b8ef5b70ac974fed8cde1ca125079f3fc45cd59fff83e3365f878d` |
| `h3` | 99 | 1,920,269,044 | 206.9 s | `67fbb65a42f72750734039eb7102fdb979e710c1fed366a04ea504cdffee0d50` |
| `h3-25step` | 51 | 989,231,612 | 203.7 s | `f3f556a9f4e94a534c5c31e0f41ca5038b5946457c6ae53a10535f27ae014348` |
| `h3-cfg` | 99 | 1,920,269,044 | 210.7 s | `e21fb0d4f3101af23a4d022d1c12926fa6b7a80b8556e08f4fc3602f35153a0e` |
| `h3-plug4` | 9 | 174,573,812 | 225.0 s | `858285464f775e6a912a9997ac429e22d53eb042907961aec1e36e40a16e0e33` |
| `h3-plug4-ref` | 9 | 174,573,812 | 195.6 s | `462717c4fdcd72266d5dcf35a2b915762ef1639419ba413262d42478b911fb3d` |
| `h3-ref` | 99 | 1,920,269,044 | 205.0 s | `7432c8ea68333a7b4d7509fe3ce7c416041939acf7826f53b4ee454684e137ed` |
| `h3-turbo4` | 9 | 174,573,812 | 206.2 s | `b6bf20e2e27ee49679cefc166003bb52eaa77a8ff22e5504c20ff09e24646683` |
| `h3-turbo4-ref` | 9 | 174,573,820 | 213.6 s | `6379587b4b7085e3edf2c16381171252a17576d6c1943303ae8117a9bf0f0518` |
| `h3-turbo8` | 17 | 329,746,788 | 225.2 s | `790c7365c62e76fe62b1ce6ee2273c894aa017df4cae9d19533777901252dbe7` |
| `h3-turbo8-ref` | 17 | 329,746,796 | 212.1 s | `87301f120f1eacba31043cb15ac9f08131f010cdbdd26aff29b69578587457ca` |
| `longlive-h3` | 12 | 232,763,712 | 335.8 s | `f81a210b816b21465b1b3884b0588c3396fb8f281c1a446ec35eb38cee967e81` |
| `pika-flex` | 13 | 252,160,332 | 221.9 s | `dc0e69c740af33bc72348d07ddfdc29101a77040635b3931ce15d71e045b21e8` |
| `pika-flex-ref` | 13 | 252,160,332 | 228.7 s | `2bb2e0b148e17443af048fbbb91765a0244604a24dfdee61276ded44375edf03` |
| `pika-plug4` | 9 | 174,573,812 | 253.6 s | `9f213bdb50e6b2202c8e58cae53fd60f7cc1db061e416430d9b6c5eaf9d04b8a` |
| `pika-plug4-ref` | 9 | 174,573,820 | 252.8 s | `ee051fbce183b655955f4b2ab9c6f8bcd0926de6afee355c1319540c185deacf` |
Total 11,955,770,428 bytes (11.96 GB), twice the F16 set's size.

## Where they are

- R2 `fv-weights/weights/h3-rs/tables/20261214-h3-1e859f1-f32/`: the 24
  files plus `sha256.txt`, `.fv-source` and `.complete`. Each object was
  copied server-side from `h3-runs/<run>/tables32/`, then read back in full
  and hashed against `sha256.txt` (`publish.log`: all 24 ok). `.complete`
  was written last. The destination prefix was checked to be empty first
  (add-only).
- EU volume `/workspace/weights/h3-rs/tables/20261214-h3-1e859f1-f32/`:
  written as `.tmp-<folder>`, checked with `sha256sum -c` on the volume, given
  `.complete` and `.fv-source`, then renamed (`out-pod2.log`: "24 tables,
  sha256 ok on the volume").
- `sha256.txt` here is the same list.

The F16 set (`20261214-h3-859226c`) stays as it is: an F16 file is a
different sample of the scene, and the F32 file is the run itself.

## Cost

Pod 1 about 6 min, pod 2 about 45 min, at $2.69/h: about $2.3. RunPod
balance $13.01 before, $10.52 after.
