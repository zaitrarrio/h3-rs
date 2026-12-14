# 2026-12-14: the eight CUDA VSA check failures are a top-k near-tie

Follow-up to `docs/runs/2026-12-14-runpod-pro6000-quant-releases`
(`check-branch-v1.log` there): with the new NVFP4 cases drawing from the
shared `Rng`, eight f32-input sparse VSA cases failed on CUDA (RTX PRO 6000
Server Edition, sm_120, 595.112.07) at rel 0.2–0.8 against
`h3_cpu::vsa_reference`; their qk8+pv8 and dense-plan siblings passed.

Run here on the agent sandbox's CPU (4 cores) and on lavapipe (Mesa's
software Vulkan); **no GPU run**: the RunPod run could not be started from
this session (below).

## Root cause

Not a CUDA kernel bug. The failing draws hold a near-tie at a region's
top-k cutoff, and the selection is a step function of the tile-mean
scores. CUDA holds activations as bf16, so its coarse stage scores the
tiles from bf16 Q / K; the check's oracle scores them from the f32 draws.
The rounding swaps the two tiles at the cutoff for one query tile of head
0, every row of that query tile attends to another key tile, and the max-abs
metric reads that as rel 0.2–0.8:

| case | region (tiles, top-k) | tile scores, f32 | the same, bf16 Q / K | kept, f32 → bf16 |
|---|---|---|---|---|
| `vsa tile128 d64`, head 0, query tile 2 | 2..6, 2 | tile 2 0.012530, tile 3 0.012520 | 0.012516, 0.012580 | 2 → 3 |
| `vsa tile64 d128`, head 0, query tile 4 | 2..14, 4 | tile 7 0.053302, tile 10 0.053282 | 0.052965, 0.053433 | 7 → 10 |

The CPU oracle itself, fed the bf16-rounded Q / K (V and gate f32), differs
from the f32 oracle by the CUDA failures' amounts:

| case | CUDA vs f32 oracle (v1 log) | CPU oracle, bf16 Q / K vs f32 |
|---|---|---|
| `vsa tile128 d64 gate` | 4.77e-1 | 4.77e-1 |
| `vsa tile128 d64 no-gate` | 8.07e-1 | 8.07e-1 |
| `vsa tile64 d128 gate` | 1.97e-1 | 1.97e-1 |
| `vsa tile64 d128 no-gate` | 2.26e-1 | 2.26e-1 |
| (V and gate rounded instead, Q / K f32) | | 1.9e-3 – 3.0e-3 |

The qk8 siblings fail the same way (4.76e-1 / 8.14e-1 / 1.99e-1 / 2.27e-1 on
CUDA: same selection, plus the INT8 rounding). The qk8+pv8 cases pass because
they already feed bf16-representable Q / K to both sides; the dense-plan
cases have no selection; WebGPU (f32 activations) passes the failing draws
at 1e-7–1e-6 (below). `tile64 d32` (CUDA's scalar fine stage) has no tie at
its cutoffs.

How the draws were recovered: SplitMix64's state only advances by its
gamma, so the failing draws are main's state at the VSA loop
(8060949244205199489) advanced by the NVFP4 cases' 143008 draws:
4457620271164113825, i.e. `Rng::new(11811780453119770548)`. Printed by a
temporary instrumentation of `check.rs` (the NVFP4 cases switched back to
the shared `Rng`, as on f55a56e).

## Change

`crates/h3-model/src/check.rs`, no kernel change:

- `vsa_sweep`: the sparse VSA cases (gate / no-gate, bf16 and qk8 fine
  stages) over four draws with their own `Rng`: `replay`
  (`Rng::new(11811780453119770548)`, the failing draws in the original
  order, shapes tile64 d32 / tile128 d64 / tile64 d128) and seeds 1–3
  (tile64 d64, which no case covered, tile128 d64, tile64 d128). Q and K are
  rounded to bf16 first, so a bf16 device and the oracle select from the
  same values; V and the gate stay f32 draws. 48 cases; every other case
  keeps its inputs (`vsa_segments` only names the existing layouts).
- `vsa_replay_draws_hold_a_top_k_near_tie` (unit test): on the replayed
  draws the f32 and bf16-Q/K oracles differ by > 0.1 at tile128 d64 and
  tile64 d128 and not at tile64 d32.

No variant's numerics change (no kernel touched); no clip was run.

## Checks

CPU: `h3 check --backend cpu --ops-only`: 208 / 208 (160 + 48 new).

lavapipe, failing draws (the temporary instrumentation), before any change:

    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json H3_ALLOW_SOFTWARE=1 \
      h3 check --backend wgpu --ops-only

    vsa tile128 d64 gate                                 rel 3.90e-7  ok
    vsa tile128 d64 no-gate                              rel 7.07e-7  ok
    vsa tile128 d64 qk8 gate                             rel 4.46e-7  ok
    vsa tile128 d64 qk8 no-gate                          rel 7.59e-7  ok
    vsa tile64 d128 gate                                 rel 5.45e-7  ok
    vsa tile64 d128 no-gate                              rel 6.24e-7  ok
    vsa tile64 d128 qk8 gate                             rel 8.45e-7  ok
    vsa tile64 d128 qk8 no-gate                          rel 9.64e-7  ok

This branch (Mesa lavapipe, `cargo build --release -p h3-cli`):

- `h3 check --backend wgpu --ops-only`: **208 / 208** at 1e-2; the 48
  `vsa replay|seed…` cases at 3.1e-7 – 1.5e-6.
- `h3 check --backend cpu`: 259 / 259 (211 + 48).
- `cargo test --workspace --release` (lavapipe, libnvrtc 12.9 from pip on
  `LD_LIBRARY_PATH`: the CUDA kernels NVRTC-compile for sm_80 / 89 / 120):
  all pass. `cargo fmt --check` clean.

## Not done: the GPU confirmation

Planned: a pod with no volume (`pod.py GPU - - …`), `h3 check --backend
cuda` with this branch's binary (expect 259 / 259) and with
`probe-gpu.diff` applied (the replayed f32 draws: expect the eight cases'
f32-oracle FAILs again, and PASS against the oracle fed bf16 Q / K, which
on the CPU fail by design). Not run: the R2 command channel
(`scripts/vast/r2.py`) needs `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_KEY` /
`CLOUDFLARE_TOKEN_ID`, which this session's environment does not have, and
no other way to reach a pod was allowed. No pod was created; nothing was
spent. To run it: build `--features cuda` with and without
`git apply probe-gpu.diff`, then
`h3 check --backend cuda 2>&1 | grep -E "^(vsa|PROBE)|checks"`.
