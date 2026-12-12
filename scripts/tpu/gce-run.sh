#!/usr/bin/env bash
# Create a Compute Engine TPU VM that checks the TPU backend by itself and
# deletes itself (scripts/tpu/gce-startup.sh), then follow its serial console.
#
#   scripts/tpu/gce-run.sh ZONE [MACHINE_TYPE] [REF]
#   scripts/tpu/gce-run.sh us-east5-a ct5p-hightpu-4t feat/tpu-backend
#
# MACHINE_TYPE: ct5p-hightpu-4t (4 × v5p, the default) or tpu7x-standard-4t
# (4 × TPU7x / Ironwood). Needs gcloud signed in to a project with TPU quota
# in ZONE. Environment: H3_TPU_GCS=gs://bucket/prefix to keep the results,
# H3_TPU_HOURS (default 4) for the hard stop, H3_TPU_IMAGE / H3_TPU_IMAGE_PROJECT,
# H3_TPU_PROVISIONING (FLEX_START by default; STANDARD for on-demand quota).
#
# The VM bills from creation until it deletes itself: at the end of the check,
# or at H3_TPU_HOURS whatever happened (max-run-duration + DELETE).
set -euo pipefail

zone="${1:?usage: gce-run.sh ZONE [MACHINE_TYPE] [REF]}"
machine="${2:-ct5p-hightpu-4t}"
ref="${3:-$(git rev-parse --abbrev-ref HEAD)}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
name="h3-rs-tpu-check-$(date -u +%m%d-%H%M)"
hours="${H3_TPU_HOURS:-4}"

gcloud compute instances create "$name" \
  --zone="$zone" \
  --machine-type="$machine" \
  --image-family="${H3_TPU_IMAGE:-ubuntu-2404-lts-amd64}" \
  --image-project="${H3_TPU_IMAGE_PROJECT:-ubuntu-os-cloud}" \
  --boot-disk-size=200GB \
  --provisioning-model="${H3_TPU_PROVISIONING:-FLEX_START}" \
  --max-run-duration="${hours}h" \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --scopes=cloud-platform \
  --metadata="h3-repo=$(git -C "$root" remote get-url origin),h3-ref=$ref,h3-gcs=${H3_TPU_GCS:-}" \
  --metadata-from-file=startup-script="$root/scripts/tpu/gce-startup.sh"

echo "created $name in $zone ($machine, ref $ref); it deletes itself when done or after ${hours} h"
echo "following the serial console until H3-TPU-DONE (Ctrl-C stops following, not the VM)"
start=0
while :; do
  out="$(gcloud compute instances get-serial-port-output "$name" --zone="$zone" --start="$start" 2>/dev/null)" || {
    echo "the VM is gone"; break; }
  if [[ -n "$out" ]]; then
    printf '%s\n' "$out" | grep -E 'H3-TPU|^(machine|commit|plugin|pjrt|attr|client|memory|==|all |exit |test result)|FAIL|rel [0-9.e+-]+ +FAIL' || true
    start=$((start + ${#out}))
    if printf '%s' "$out" | grep -q 'H3-TPU-DONE'; then break; fi
  fi
  sleep 30
done
