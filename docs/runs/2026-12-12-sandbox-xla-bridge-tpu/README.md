# TPU backend, first conformance run (XLA CPU client, no TPU)

2026-12-12, the agent sandbox (2 vCPU, no accelerator). `h3-tpu` emits
StableHLO; here the programs ran on jaxlib's XLA CPU client through
`scripts/tpu/xla_bridge.py` (jax 0.12.1, StableHLO 1.25.3), not on a TPU and
not through `libtpu`. This run says the lowering is right; it says nothing
about a TPU.

```bash
cargo build --release -p h3-cli --no-default-features --features tpu
export H3_TPU_BRIDGE="python3 $PWD/scripts/tpu/xla_bridge.py"
./target/release/h3 check --backend tpu                         # check-f32.txt
H3_TPU_PRECISION=bf16 ./target/release/h3 check --backend tpu   # check-bf16.txt
H3_TPU_ATTN_ROWS=5 ./target/release/h3 check --backend tpu      # check-f32-attn-rows-5.txt
H3_TPU_NO_DONATE=1 ./target/release/h3 check --backend tpu      # check-f32-no-donate.txt
```

| run | checks | tolerance |
|---|---|---|
| f32 activations | 205 / 205 | 2e-3 |
| f32, attention in 5-row chunks | 205 / 205 | 2e-3 |
| f32, no buffer donation | 205 / 205 | 2e-3 |
| bf16 activations and weights | 205 / 205 | 3e-2 |

`cargo test -p h3-tpu --release --test parity` (the PyTorch tiny-DiT
fixture): video 5.77e-7, audio 2.59e-7 in f32; 5.78e-3 / 5.10e-3 in bf16.

Host-reference ops used by the checker's 8-bit cases: `attention_qk8` (both
forms), `vsa_attention` with `qk8` / `pv8`, `linear` with MXFP8 / NVFP4-W4A4
weights (`docs/tpu.md`). The plain VSA cases run on the device (masked dense
attention): 1–7e-7 in f32.

`libtpu` 0.0.54 from PyPI: `cargo run -p h3-tpu --example probe -- libtpu.so`
prints `pjrt 0.119` and then stays in `PJRT_Plugin_Initialize`, which retries
the GCE metadata server (`tpu-env`: 403 from this sandbox) for minutes; it
was stopped there. No program has been compiled or executed by `libtpu`.
