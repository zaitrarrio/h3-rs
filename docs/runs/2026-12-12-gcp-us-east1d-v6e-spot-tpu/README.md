# TPU backend, first run on a TPU (spot v6e-1, us-east1-d)

2026-12-12, Google Cloud project `fast-video-517513`. One Cloud TPU API node
`v6e-1` (one Trillium chip, 31.2 GiB HBM; host `ct6e-standard-1t-tpu`),
**spot**, runtime `v2-alpha-tpuv6e` (Ubuntu 22.04, Python 3.10), commit
`47e891c` (`feat/tpu-backend`), started unattended with

```bash
H3_TPU_HOURS=1 scripts/tpu/gce-run.sh us-east1-d v6e-1 feat/tpu-backend
```

through `scripts/tpu/hunt.sh` (first zone with spot capacity, below).

| step | result |
|---|---|
| plugin probe (`probe.txt`) | `libtpu.so` from `pip install libtpu` opens; PJRT C API **0.75**, StableHLO 1.12.2 (minimum 0.9.0), 1 addressable device, 31.2 GiB |
| build | `h3-cli --features tpu` and the probe built on the VM |
| `h3 check --backend tpu`, bf16 | **205 / 205 at 3e-2**, exit 0 (`check-bf16-console.txt`) |
| `bf16-sync` (`H3_TPU_SYNC=1`) | started; the spot node was **preempted** during it |
| `bf16-no-donate`, `bf16-attn-rows-5`, `f32`, torch parity | not run |

So the PJRT call layer (`pjrt/mod.rs`: `Plugin_Initialize`, client, compile,
execute, donation, events, downloads) has now run against a real TPU, and
every checker case matches the CPU reference within the bf16 tolerance on
Trillium. Only the console tail of the bf16 pass survives: `check.sh` writes
its result files into the run folder and the VM uploads them at the end of
the check, which a preemption never reaches (the per-case table is not
kept; `gce-startup.sh` streams only the log).

The plugin reports PJRT **0.75**, not the 0.119 of libtpu 0.0.54 seen in the
sandbox: pip on the image's Python 3.10 resolved an older libtpu (the
version was not logged; the likely cause is newer wheels needing a newer
Python). The vendored header (0.120) is newer than the plugin, the safe
direction, and only the major version is checked.

Node lifecycle as designed: the follower saw `PREEMPTED` and deleted the
node; the VM's own 1-hour delete timer was never needed. An earlier node the
same day (`…-1620`) exited at once with `clone-failed` (the VM was given the
SSH remote) and deleted itself through the TPU API; the launcher now passes
the HTTPS URL.

## Cloud provisioning, what was learned

- **Two TPU front doors with separate offers and quotas.** Compute Engine
  machine types (`ct5p-hightpu-4t`, `ct5lp-hightpu-4t`, …; quotas under
  `compute.googleapis.com`) and Cloud TPU API accelerator types (`v6e-1`,
  `v5litepod-1`, …; quotas under `tpu.googleapis.com`) are offered in
  different zones: us-south1 has v6e only through the TPU API, and only
  us-south1-a has Compute Engine TPU machine types at all. `gce-run.sh` now
  takes either.
- **Project quotas** (Cloud Quotas API): v5p and TPU7x are 0 everywhere on
  Compute Engine; v6e / v5e default to 16 chips per zone (spot and
  on-demand) on the TPU API and per region on Compute Engine. A v5p increase
  (4 chips, on-demand and preemptible, us-east5) was filed and was still
  pending. The Cloud Quotas API had to be enabled, and an increase needs a
  `contactEmail`; the REST API works where `gcloud beta quotas` is not
  installed.
- **Spot v6e capacity** that afternoon: none in us-south1-a ("Insufficient
  capacity" after ~6 minutes of waiting), us-south1-c (code 13 "internal
  error", twice, at once), us-central1-a / b ("no more capacity") and
  us-central1-c; **us-east1-d** granted it twice in a row. A failed create
  leaves no node behind. The preempted node lasted roughly ten minutes.
- **The project's default compute service account has no roles** (no
  automatic Editor grant), so a VM running as it can neither delete itself
  nor upload. TPU check VMs run as `h3-rs-tpu-check@fast-video-517513`
  (`roles/tpu.admin` on the project, `roles/storage.objectUser` on the
  results bucket only); `gce-run.sh` picks it up when it exists
  (`H3_TPU_SERVICE_ACCOUNT` overrides).
- **`gs://fastvideo` belongs to someone else**: results go to
  `gs://fastvideo-fast-video-517513/h3-rs/tpu-check/` (us-south1).
- **TPU API differences from Compute Engine**: `--scopes` must be the full
  URL (`https://www.googleapis.com/auth/cloud-platform`; the `cloud-platform`
  alias is refused); no max-run-duration, so the VM arms its own delete
  timer; no serial console in GA gcloud, so the VM uploads its log to the
  bucket every minute and the launcher follows that; the node is deleted
  through `tpu.googleapis.com`, not Compute Engine.
- **The VM clones anonymously**: an SSH remote (`git@github.com:…`) fails
  with "Could not read from remote repository"; the launcher rewrites it to
  HTTPS (the repo is public).
- **macOS bash 3.2** runs the launcher: an empty array under `set -u` is an
  error there, hence the `${a[@]+"${a[@]}"}` expansions.
