# Google TPU backend (`h3-tpu`)

`--backend tpu`: every `h3_core::Backend` op lowered to StableHLO and run
through the PJRT C API of the device's plugin (`libtpu.so`). The CPU backend
remains the reference; this backend is trusted on a TPU only after
`h3 check --backend tpu` passes there. **It has not run on a TPU yet**
(see *State*).

```bash
cargo build --release --features tpu
H3_TPU_PLUGIN=/lib/libtpu.so ./target/release/h3 check --backend tpu   # a TPU VM
```

## Decision

A TPU has no kernel-level programming model. There is no driver API to load
code through, as `cudarc` does for CUDA; the only way onto the chip is XLA,
and XLA's stable front door is PJRT: a C API (`GetPjrtApi`) that takes a
StableHLO module, compiles it, and executes it on device buffers. `libtpu.so`
is closed, but it is exactly such a plugin, the same one JAX and PyTorch/XLA
load.

So the backend is two things written in Rust, with no Python anywhere in the
serving path:

- `hlo.rs`, a StableHLO **text** emitter in MLIR's generic operation form
  (PJRT's `"mlir"` program format takes text or bytecode);
- `pjrt/`, a client for the C API (`sys.rs` is bindgen output of
  `pjrt_c_api.h`, vendored so the build needs no libclang).

Considered and not taken:

| option | why not |
|---|---|
| Export the model once from JAX / PyTorch-XLA, ship the artifact | A second implementation of H3 to keep in step with `h3-model` (variants, LoRA branches, chunked sampler, streaming), and Python in the build. The torch reference is kept as an *oracle* instead (below). |
| Bind XLA's C++ builder (`xla-rs`) | Links a multi-GB XLA build into the binary and still needs `libtpu` behind it. PJRT is the boundary Google keeps stable. |
| One fused program per forward | The right end state for speed, but it bypasses the op vocabulary and therefore `h3 check`. The per-op lowering is the conformance oracle a fused path will be checked against. |

## Design

- **One program per op and shape.** `Tpu::run` builds the StableHLO for an op
  the first time a shape is seen, compiles it, and caches the executable by a
  key of the op's static parameters and argument types. Row and element
  offsets are **runtime scalars** (`dynamic_slice` / `dynamic_update_slice`
  starts read from a small i32 vector), so one program serves every offset;
  scalar vectors are cached on the device by value.
- **Buffers are flat device tensors** (`tensor<N×el>`), reshaped inside each
  program. PJRT buffers are immutable: an op that writes "in place" takes the
  old buffer and returns the new one, and the handle inside `TpuBuf` is
  swapped. The output argument is marked `jax.buffer_donor`, and the buffer
  is donated when the call holds its only handle and it is bound to one
  argument, so XLA updates in place instead of copying
  (`H3_TPU_NO_DONATE=1` compares). `Clone` on a `TpuBuf` shares it, as on the
  other backends.
- **Precision.** `H3_TPU_PRECISION=bf16|f32`; bf16 by default on a `tpu`
  platform, f32 elsewhere. In bf16 mode activations and weights are stored
  bf16 and the GEMMs / convolutions run on bf16 operands (the matrix unit's
  native type); norms, activations, modulation and the attention softmax
  compute in f32 and round on store. Attention's Q·Kᵀ and P·V run in f32: a
  bf16 *result* would round the logits to ~3 digits. Tables (RoPE,
  modulation) stay f32; u32 side tables are i32 tensors.
  `weight_bf16` uploads a streamed block's bytes as they are.
- **Attention is chunked over query rows** so one program's logits stay under
  `H3_TPU_ATTN_MB` (4096): `[heads, chunk, keys]` f32 for a 38k-token clip
  does not fit whole. `H3_TPU_ATTN_ROWS=n` forces a chunk (the conformance
  pass that exercises the row offsets and the causal mask's absolute rows).
- **Quantized weights** (int8, int4, NVFP4, MXFP8) are dequantized at load
  into the activation type: a TPU's matrix unit has no integer or
  block-scaled form reachable through StableHLO today. `--weights bf16` is
  the recipe; the others load for compatibility and save nothing.
- **Execution is asynchronous** (no completion event per execute); a failed
  execution surfaces at the next download or `sync`, and panics with the
  plugin's message and the program key. `H3_TPU_SYNC=1` awaits every execute.
- **Explicit only.** `--backend auto` never picks `tpu`.

- **VSA is masked dense attention.** The coarse stage runs on the device
  (tile means as one product with a `[tiles, seq]` assignment matrix, pooled
  scores, per-region top-k with ties to the lower tile via the k-th score and
  a prefix count of its equals, the gated pooled branch) and writes a 0 / 1
  `keep [heads, tiles, tiles]`; the fine stage is the chunked dense attention
  with every key outside the kept tiles masked to −∞. A TPU has no
  gather-driven kernel to win with, so a VSA layer costs what a dense layer
  costs and gives the sparse model's own result (the distilled FastH3
  checkpoints were trained with it).

### On the host reference

The 8-bit recipes exist for GPU tensor cores and have no matrix-unit form
reachable through StableHLO; they load and run for compatibility, on
downloaded copies through `h3-cpu`: correct, and far too slow at real sizes.
`h3 check` prints which ones a run used; `Tpu::host_ops` lists them.

| op | what runs where | use instead |
|---|---|---|
| `attention_qk8` (`--qk8`) | INT8 rounding of Q, K on the host, attention on the device | plain attention |
| `attention_qk8` with `pv8`, `vsa_attention` with `qk8` / `pv8` | whole op on the host | plain attention / VSA |
| `linear` with an MXFP8 / NVFP4-W4A4 weight | activation rounding on the host, GEMM on the device | `--weights bf16` |

### Switches

| variable | effect |
|---|---|
| `H3_TPU_PLUGIN` (or `TPU_LIBRARY_PATH`) | the PJRT plugin; default `libtpu.so`, `/lib/libtpu.so`, `/usr/lib/libtpu.so` |
| `H3_TPU_BRIDGE` | run the programs on jaxlib's XLA CPU client instead (below) |
| `H3_TPU_PRECISION` | `bf16` / `f32` |
| `H3_TPU_DEVICE=n` | the addressable device to use (default 0); programs are then compiled portable and the device named per execution |
| `H3_TPU_ATTN_MB`, `H3_TPU_ATTN_ROWS` | attention chunk budget / forced rows |
| `H3_TPU_NO_DONATE=1` | never donate buffers (every in-place write copies) |
| `H3_TPU_SYNC=1` | await every execution |
| `H3_TPU_TRACE=1` | print each program as it is compiled |
| `H3_TPU_DUMP=dir` | write each program as a `.mlir` file |

## The two oracles

1. **The CPU backend**: `h3 check --backend tpu`, 205 checks (every op, the
   tiny DiT / VAEs / upscalers, streamed == resident exactly, the chunked
   sampler).
2. **PyTorch**: `crates/h3-tpu/tests/parity.rs` runs the committed tiny-DiT
   fixture (FastVideo's own forward, `scripts/reference/make_fixtures.py`)
   through this backend.

Where there is no plugin, both run through **the bridge**:
`scripts/tpu/xla_bridge.py` executes the *same StableHLO text* on jaxlib's
XLA CPU client in a child process (`pip install jax`, tested with 0.12.1):

```bash
H3_TPU_BRIDGE="python3 scripts/tpu/xla_bridge.py" cargo test -p h3-tpu --release
task test:tpu
```

The bridge is a test double for the device, never a serving path. It covers
the emitter, the buffer model, donation and the offsets; it does not cover
the PJRT call layer or the TPU compiler's own behaviour.

## State

**On a TPU**, 2026-12-12, `libtpu` from pip reporting PJRT C API **0.75**
(StableHLO 1.12.2):

- On-demand `v5litepod-1` (v5e, 15.7 GiB) in us-south1-a, commit `bcdd413`
  (`docs/runs/2026-12-12-gcp-tpu-v5e-ondemand-highest`): **every pass of
  `check.sh` 205 / 205**: bf16 at 3e-2 plain, `H3_TPU_SYNC=1`,
  `H3_TPU_NO_DONATE=1`, `H3_TPU_ATTN_ROWS=5` (worst 1.5e-2, a qk8 VSA
  case); f32 at 2e-3 (worst 4.5e-5; tiny DiT 2.7e-7). Torch parity with
  bf16 activations: video 5.1e-3, audio 5.8e-3.
- f32 products need `precision_config = HIGHEST` (`hlo.rs`, `precision`):
  a TPU's default precision multiplies f32 `dot_general` / `convolution`
  operands in one bf16 pass, so without it 74 f32 checks (every
  product-based case) sat at 2–9e-3 (`…-gcp-tpu-v5e-ondemand`) and
  attention's f32 dots in bf16 mode were bf16 dots. XLA's CPU client
  computes f32 regardless, so the bridge cannot catch this.
- Spot `v6e-1` (Trillium, 31.2 GiB) in us-east1-d
  (`…-gcp-us-east1d-v6e-spot-tpu`): bf16 205 / 205, then preempted.

- **Real weights** (`docs/runs/2026-12-12-gcp-tpu-v5e-real-weights-plug4`):
  `h3-plug4` at 480p, fox prompt, seed 7, `--weights bf16 --stream-blocks
  --embeds` with the prompt encoded on the TPU, one chip of an on-demand
  `v5litepod-4`: a clean clip with audio. `generate` 674 s: load 74 s,
  tables 58 s, denoise 85 s (first step, mostly compiles) then ~32 s per
  step, video decode 70 s, audio decode 271 s; 387 s of the run is XLA
  compiling 265 programs. 117 GB host peak.
  `H3_TPU_JOB=scripts/tpu/jobs/plug4-draft.sh scripts/tpu/gce-run.sh …`
  repeats it (weights from Hugging Face into a tmpfs: the TPU API boot disk
  is a fixed 100 GB, so the host needs ≥ 176 GB).

Not yet on a TPU: f32 parity, the f32 passes on v6e / v5p, more than one
device, a cache of compiled programs (the first thing to build: compiling
is most of a real run), and any tuned speed number (including what
`HIGHEST` costs attention's f32 dots in bf16 mode).

Sandbox, 2026-12-12 (`docs/runs/2026-12-12-sandbox-xla-bridge-tpu`), through
the bridge on XLA's CPU client (jax 0.12.1, StableHLO 1.25.3):

- `h3 check --backend tpu`: **205 / 205** at 2e-3 with f32 activations
  (plain, `H3_TPU_ATTN_ROWS=5`, `H3_TPU_NO_DONATE=1`), **205 / 205** at 3e-2
  with bf16 activations. The VSA cases (sparse and dense plans, with and
  without the gate) run on the device at 1–7e-7 in f32.
- Torch parity (tiny DiT): 5.8e-7 / 2.6e-7 (video / audio) in f32, the CPU
  reference's own figure; 5.8e-3 / 5.1e-3 in bf16, CUDA's band.
- `libtpu` 0.0.54 (the PyPI wheel) reports PJRT C API **0.119** off a TPU VM
  and its `Plugin_Initialize` does not return there.

### Running the check on Google Cloud

`scripts/tpu/gce-run.sh ZONE [TYPE] [REF]` creates a VM that builds h3,
runs `scripts/tpu/check.sh` (every pass above, then the parity test) and
deletes itself; `scripts/tpu/hunt.sh [ZONE:TYPE …]` tries zones in order
until one has capacity (US v6e-1 first by default). TYPE is either

- a **Compute Engine** machine type (`ct5p-hightpu-4t`, `ct5lp-hightpu-4t`,
  `tpu7x-standard-4t`): `FLEX_START` by default, max-run-duration as the
  hard stop, followed on the serial console; or
- a **Cloud TPU API** accelerator type (`v6e-1`, `v5litepod-4`, `v5p-8`):
  spot by default (`H3_TPU_PROVISIONING=STANDARD` for on-demand), the VM
  arms its own delete timer (the API has no max-run-duration), deletes the
  node through `tpu.googleapis.com`, and uploads its log to the bucket every
  minute, which the launcher follows (gcloud has no serial console for it).
  A preempted node is deleted by the follower.

`H3_TPU_HOURS` (whole hours, default 4) is the hard stop; the check gets it
less 10 minutes so the results upload first. Results go to
`gs://fastvideo/h3-rs/tpu-check/`, or `gs://fastvideo-<project>/…` when that
name is not the account's (`H3_TPU_GCS` names another place). The launcher
authenticates as the active gcloud account or with a service account JSON
key (`H3_TPU_SA_KEY=key.json`, activated in a throwaway gcloud
configuration; the roles are in the script's header). The VM runs
as `h3-rs-tpu-check@<project>` when that account exists
(`H3_TPU_SERVICE_ACCOUNT`), and needs `roles/tpu.admin` (or
`compute.instances.delete`) on the project and `roles/storage.objectUser`
on the bucket: projects without the default account's Editor grant cannot
otherwise delete or upload. By hand on a VM: `task tpu:check`. What the
first runs taught about offers, quotas, capacity and the TPU API is in the
run's README.

Not done, in the order it should happen:

1. **`check.sh` on a v6e / v5p** in full (only v5e has run every pass),
   then a 4-chip slice (`ct5p-hightpu-4t` / `v6e-4`, or
   `tpu7x-standard-4t`, which exposes two devices per chip) for
   `H3_TPU_DEVICE`.
2. More real-weights clips (`h3-plug4` 480p is done: `longlive-h3`, then
   FastH3 V2 with its VSA), and a disk cache of serialized executables so
   that a run is not two thirds compilation.
3. Measure before optimizing. No speed number exists for this backend.
   Likely first items: compile time per program (cache serialized
   executables on disk), the per-op dispatch cost, bf16 attention dots,
   `box_rows` index tables at 2K, the VSA mask gathers.
4. More than one device. `H3_TPU_DEVICE=n` picks the device a process uses
   (unrun: portable compilation + `execute_device`), so an encoder process
   and a DiT process can sit on different chips; one process spanning
   devices (encoder and VAEs beside the DiT, then a sharded DiT) is not
   built.
