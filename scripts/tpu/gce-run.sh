#!/usr/bin/env bash
# Create a Compute Engine TPU VM that checks the TPU backend by itself and
# deletes itself (scripts/tpu/gce-startup.sh), then follow its serial console.
#
#   scripts/tpu/gce-run.sh ZONE [MACHINE_TYPE] [REF]
#   scripts/tpu/gce-run.sh us-east5-a ct5p-hightpu-4t feat/tpu-backend
#
# MACHINE_TYPE: ct5p-hightpu-4t (4 × v5p, the default) or tpu7x-standard-4t
# (4 × TPU7x / Ironwood). Needs gcloud signed in to a project with TPU quota
# in ZONE.
#
# The result files are kept by default: the VM uploads them as
# gs://fastvideo/h3-rs/tpu-check/<run>.tgz. The bucket is created in the zone's
# region when it does not exist; bucket names are global, so if `fastvideo`
# belongs to someone else the script uses fastvideo-<project> and says so.
# H3_TPU_GCS=gs://bucket/prefix names another place, H3_TPU_GCS=none keeps
# nothing (the serial console still carries every file).
#
# Other environment: H3_TPU_HOURS (default 4) for the hard stop, H3_TPU_IMAGE /
# H3_TPU_IMAGE_PROJECT, H3_TPU_PROVISIONING (FLEX_START by default; STANDARD
# for on-demand quota).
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
project="$(gcloud config get-value project 2>/dev/null)"
[[ -n "$project" && "$project" != "(unset)" ]] || { echo "no gcloud project: gcloud config set project PROJECT" >&2; exit 2; }

# Where the results go. A bucket this account can read is used as it is; a
# missing one is created; a name someone else owns falls back to a project one.
ensure_bucket() { # ensure_bucket NAME -> 0 when usable
  gcloud storage buckets describe "gs://$1" --format='value(name)' >/dev/null 2>&1 && return 0
  gcloud storage buckets create "gs://$1" --project="$project" --location="${zone%-*}" \
    --uniform-bucket-level-access >/dev/null 2>&1
}
gcs="${H3_TPU_GCS-}"
case "$gcs" in
  none) gcs="" ;;
  "")
    bucket=fastvideo
    if ! ensure_bucket "$bucket"; then
      bucket="fastvideo-$project"
      echo "gs://fastvideo is not available to this account (bucket names are global); using gs://$bucket"
      ensure_bucket "$bucket" || { echo "cannot create gs://$bucket: check storage permissions, or set H3_TPU_GCS" >&2; exit 2; }
    fi
    gcs="gs://$bucket/h3-rs/tpu-check" ;;
  gs://*)
    b="${gcs#gs://}"
    ensure_bucket "${b%%/*}" || { echo "cannot use or create gs://${b%%/*}" >&2; exit 2; } ;;
  *) echo "H3_TPU_GCS must be gs://bucket[/prefix] or none" >&2; exit 2 ;;
esac
[[ -n "$gcs" ]] && echo "results will be uploaded under $gcs/"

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
  --metadata="h3-repo=$(git -C "$root" remote get-url origin),h3-ref=$ref,h3-gcs=$gcs" \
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
    if printf '%s' "$out" | grep -q 'H3-TPU-DONE'; then
      [[ -n "$gcs" ]] && echo "results: gcloud storage ls $gcs/"
      break
    fi
  fi
  sleep 30
done
