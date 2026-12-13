# TPU backend, the full check on an on-demand v5e (us-south1-a)

2026-12-12, Google Cloud project `fast-video-517513`. One Cloud TPU API node
`v5litepod-1` (one TPU v5e chip, 15.7 GiB HBM), **on-demand**
(`H3_TPU_PROVISIONING=STANDARD`), runtime `v2-alpha-tpuv5-lite`, commit
`a08e700` (`feat/tpu-backend`), pip `libtpu` at PJRT C API 0.75 / StableHLO
1.12.2 (`probe.txt`). Started by

```bash
H3_TPU_PROVISIONING=STANDARD H3_TPU_HOURS=1 scripts/tpu/hunt.sh
```

The VM started its script at 17:07:51Z, built h3, ran every pass, uploaded
the results at 17:16:55Z and deleted itself: about 9 minutes for the whole
`check.sh` after boot.

| pass | result |
|---|---|
| `bf16` | **205 / 205** at 3e-2 |
| `bf16-sync` (`H3_TPU_SYNC=1`) | **205 / 205** |
| `bf16-no-donate` (`H3_TPU_NO_DONATE=1`) | **205 / 205** |
| `bf16-attn-rows-5` (`H3_TPU_ATTN_ROWS=5`) | **205 / 205** |
| `f32` (`H3_TPU_PRECISION=f32`) | **131 / 205** at 2e-3: 74 cases at 2.0–8.9e-3 (`check-f32.txt`) |
| torch parity | not run (`check.sh` stops at the failed pass) |

The f32 failures are every case built on a matrix product (`linear`,
`linear_add`, attention, VSA, the convolutions, the tiny DiT / VAEs /
upscalers), all at the same few 1e-3, and none of the elementwise, norm,
RoPE or gather cases. That is the TPU's **default dot precision**: XLA on a
TPU multiplies f32 `dot_general` / `convolution` operands in one bf16 pass
unless the op carries a `precision_config`, and the emitter set none (XLA's
CPU client, which the bridge runs, computes f32 either way, so the sandbox
never saw it). It also meant attention's "f32" dots in bf16 mode were bf16
dots on a TPU. The emitter now asks for `HIGHEST` on f32 operands
(`hlo.rs`, `precision`); this run predates that change.

Provisioning: on-demand v6e-1 was refused in every US zone that offers it
(no capacity in us-central1-a / c, us-east5-a / b, us-south1-a / c,
us-west1-c; quota 0 in us-east4-a and us-east5-c; "no permission to submit
requests for v6e-1" in us-east1-d and us-central1-b, where spot had
worked), and on-demand v5litepod-1 in us-central1-a, us-east1-b / c and
us-east5-b (no capacity) and us-east4-b, us-east5-a / c ("Queueing is not
supported", "Reservation not found"); us-south1-a granted it.
