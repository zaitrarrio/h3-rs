# TPU backend, the full check on an on-demand v5e, launched with a service account key

2026-12-13 (UTC), Google Cloud project `fast-video-517513`. One Cloud TPU API
node `v5litepod-1` (one TPU v5e chip, 15.7 GiB HBM), on-demand, us-south1-a,
runtime `v2-alpha-tpuv5-lite`, commit `10fcb29` (`feat/tpu-backend`), pip
`libtpu` at PJRT C API 0.75 / StableHLO 1.12.2 (`probe.txt`). The first run
launched from the agent sandbox, with the launcher authenticated by a service
account JSON key instead of a gcloud login:

```bash
H3_TPU_SA_KEY=key.sa.json H3_TPU_PROVISIONING=STANDARD H3_TPU_HOURS=1 \
  scripts/tpu/gce-run.sh us-south1-a v5litepod-1 feat/tpu-backend
```

The VM ran as `h3-rs-tpu-check@fast-video-517513`, started its script at
00:22:52Z, uploaded
`gs://fastvideo-fast-video-517513/h3-rs/tpu-check/2026-12-13-h3-rs-tpu-check-1213-0020-tpu-check.tgz`
and deleted itself (`H3-TPU-DONE status=ok`); the node was gone from
`gcloud compute tpus tpu-vm list` afterwards.

| pass | result |
|---|---|
| `bf16` | 205 / 205 at 3e-2 |
| `bf16-sync` (`H3_TPU_SYNC=1`) | 205 / 205 |
| `bf16-no-donate` (`H3_TPU_NO_DONATE=1`) | 205 / 205 |
| `bf16-attn-rows-5` (`H3_TPU_ATTN_ROWS=5`) | 205 / 205 |
| `f32` (`H3_TPU_PRECISION=f32`) | 205 / 205 at 2e-3 |
| torch parity (tiny DiT, bf16) | video 5.11e-3, audio 5.80e-3 (tolerance 3e-2) |

The launching key's account (`fast-video-workers@…`) cannot see
`gs://fastvideo` (the global name is not this project's), so the launcher
fell back to `gs://fastvideo-fast-video-517513` as designed. No clip and no
timing here: this run holds the lowering on the chip, nothing about speed.
