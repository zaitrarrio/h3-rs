#!/usr/bin/env bash
# Try scripts/tpu/gce-run.sh zone by zone until one creates its TPU VM; that
# run is then followed to its end. A create that fails (no capacity) leaves
# nothing behind and costs nothing.
#
#   scripts/tpu/hunt.sh [ZONE:TYPE …]
#   H3_TPU_HOURS=1 scripts/tpu/hunt.sh us-east1-d:v6e-1 us-east5-b:v6e-1
#
# TYPE is anything gce-run.sh takes (a TPU API accelerator type such as v6e-1,
# or a Compute Engine machine type). The default list is the US zones whose
# TPU API offered v6e-1, then v5litepod-1, on 2026-12-12, us-east1-d first
# (the one that had spot v6e capacity then); list the offer with
# `gcloud compute tpus accelerator-types list --zone=Z`. The environment
# (H3_TPU_HOURS, H3_TPU_PROVISIONING, …) passes through to gce-run.sh;
# H3_TPU_REF names the ref (default: the current branch).
set -uo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
ref="${H3_TPU_REF:-$(git -C "$root" rev-parse --abbrev-ref HEAD)}"
if (($# == 0)); then
  set -- us-east1-d:v6e-1 \
    us-central1-a:v6e-1 us-central1-b:v6e-1 us-central1-c:v6e-1 us-east4-a:v6e-1 \
    us-east5-a:v6e-1 us-east5-b:v6e-1 us-east5-c:v6e-1 us-south1-a:v6e-1 \
    us-south1-c:v6e-1 us-west1-c:v6e-1 \
    us-central1-a:v5litepod-1 us-east1-b:v5litepod-1 us-east1-c:v5litepod-1 \
    us-east4-b:v5litepod-1 us-east5-a:v5litepod-1 us-east5-b:v5litepod-1 \
    us-east5-c:v5litepod-1 us-south1-a:v5litepod-1 us-south1-b:v5litepod-1 \
    us-west1-c:v5litepod-1 us-west4-a:v5litepod-1 us-west4-b:v5litepod-1
fi

for c in "$@"; do
  zone="${c%%:*}"; type="${c#*:}"
  echo "hunt: $type in $zone ($(date -u +%T))"
  "$root/scripts/tpu/gce-run.sh" "$zone" "$type" "$ref" 2>&1 | grep --line-buffered -vE '^\.+$|^\.+(done|failed)\.$'
  [[ ${PIPESTATUS[0]} == 0 ]] && { echo "hunt: ran on $type in $zone"; exit 0; }
done
echo "hunt: no candidate could be created" >&2
exit 1
