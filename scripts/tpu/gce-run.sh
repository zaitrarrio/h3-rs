#!/usr/bin/env bash
# Create a TPU VM that checks the TPU backend by itself and deletes itself
# (scripts/tpu/gce-startup.sh), then follow its output.
#
#   scripts/tpu/gce-run.sh ZONE [MACHINE_TYPE] [REF]
#   scripts/tpu/gce-run.sh us-east5-a ct5p-hightpu-4t feat/tpu-backend
#   scripts/tpu/gce-run.sh us-south1-a v6e-1 feat/tpu-backend
#
# MACHINE_TYPE is either a Compute Engine machine type, ct5p-hightpu-4t (4 ×
# v5p, the default), ct5lp-hightpu-4t (4 × v5e) or tpu7x-standard-4t (4 ×
# TPU7x / Ironwood), followed on the serial console; or a Cloud TPU API
# accelerator type (v6e-1, v6e-4, v5litepod-4, v5p-8, …), a TPU VM node made
# with `gcloud compute tpus tpu-vm create`, which has no serial console in
# gcloud: its log goes to the results bucket every minute and is followed
# there, so it needs a bucket. Some families are only offered one way in a
# zone (us-south1: v6e through the TPU API only). Needs gcloud signed in to a
# project with TPU quota in ZONE (the TPU API has its own quotas).
#
# The result files are kept by default: the VM uploads them as
# gs://fastvideo/h3-rs/tpu-check/<run>.tgz. The bucket is created in the zone's
# region when it does not exist; bucket names are global, so if `fastvideo`
# belongs to someone else the script uses fastvideo-<project> and says so.
# H3_TPU_GCS=gs://bucket/prefix names another place, H3_TPU_GCS=none keeps
# nothing (the serial console still carries every file).
#
# Authentication: the active gcloud account, or a service account JSON key:
#
#   H3_TPU_SA_KEY=/path/key.json scripts/tpu/gce-run.sh us-south1-a v5litepod-1
#
# (GOOGLE_APPLICATION_CREDENTIALS is read the same way.) The key is activated
# in a private gcloud configuration directory that is removed on exit, so the
# caller's own gcloud login and project are untouched, and the project
# defaults to the key's project_id (H3_TPU_PROJECT overrides either way). The
# launching account needs roles/tpu.admin (TPU API nodes) or
# roles/compute.instanceAdmin.v1 (Compute Engine VMs), roles/iam.serviceAccountUser
# on the VM's identity, and roles/storage.admin to create the results bucket
# (roles/storage.objectUser on an existing one is enough). Never commit a key:
# *.sa.json and sa-key*.json are git-ignored. scripts/tpu/hunt.sh passes the
# variable through.
#
# Other environment: H3_TPU_HOURS (default 4) for the hard stop, H3_TPU_IMAGE /
# H3_TPU_IMAGE_PROJECT, H3_TPU_PROVISIONING (Compute Engine: FLEX_START by
# default, STANDARD for on-demand quota; TPU API: SPOT by default, preemptible,
# or STANDARD), H3_TPU_RUNTIME (TPU API software version; v2-alpha-tpuv6e,
# v2-alpha-tpuv5-lite or v2-alpha-tpuv5 by family), H3_TPU_JOB (a script from
# scripts/tpu/jobs/ to run instead of check.sh, e.g. a real-weights clip),
# H3_TPU_SERVICE_ACCOUNT (the
# VM's identity; default h3-rs-tpu-check@PROJECT when it exists, else the
# project's default compute account). The VM deletes itself and uploads with
# that account, so it needs tpu.nodes.delete (roles/tpu.admin) or
# compute.instances.delete on its project and object create / delete on the
# bucket (roles/storage.objectUser): projects created without the default
# account's Editor grant need it given.
#
# The VM bills from creation until it deletes itself: at the end of the check,
# or at H3_TPU_HOURS whatever happened (Compute Engine: max-run-duration +
# DELETE; TPU API: a timer armed on the VM itself that deletes the node). A
# preempted spot node stops billing but stays listed: the follower deletes it.
set -euo pipefail

zone="${1:?usage: gce-run.sh ZONE [MACHINE_TYPE] [REF]}"
machine="${2:-ct5p-hightpu-4t}"
ref="${3:-$(git rev-parse --abbrev-ref HEAD)}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
name="h3-rs-tpu-check-$(date -u +%m%d-%H%M)"
hours="${H3_TPU_HOURS:-4}"
[[ "$hours" =~ ^[1-9][0-9]*$ ]] || { echo "H3_TPU_HOURS is a whole number of hours" >&2; exit 2; }
key="${H3_TPU_SA_KEY:-${GOOGLE_APPLICATION_CREDENTIALS:-}}"
if [[ -n "$key" ]]; then
  [[ -f "$key" ]] || { echo "service account key not found: $key" >&2; exit 2; }
  # A private gcloud configuration: nothing of the caller's login changes, and
  # an access token in the environment must not shadow the key.
  CLOUDSDK_CONFIG="$(mktemp -d)"; export CLOUDSDK_CONFIG
  trap 'rm -rf "$CLOUDSDK_CONFIG"' EXIT
  unset CLOUDSDK_AUTH_ACCESS_TOKEN
  gcloud auth activate-service-account --key-file="$key" --quiet >/dev/null 2>&1 \
    || { echo "gcloud could not activate the service account key $key" >&2; exit 2; }
  key_project="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("project_id",""))' "$key")"
  project="${H3_TPU_PROJECT:-$key_project}"
  echo "authenticated as $(gcloud config get-value account 2>/dev/null)"
else
  project="${H3_TPU_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
fi
[[ -n "$project" && "$project" != "(unset)" ]] || { echo "no project: set H3_TPU_PROJECT or gcloud config set project PROJECT" >&2; exit 2; }
export CLOUDSDK_CORE_PROJECT="$project"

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

sa="${H3_TPU_SERVICE_ACCOUNT:-}"
if [[ -z "$sa" ]] && gcloud iam service-accounts describe "h3-rs-tpu-check@$project.iam.gserviceaccount.com" >/dev/null 2>&1; then
  sa="h3-rs-tpu-check@$project.iam.gserviceaccount.com"
fi
sa_flag=(); [[ -n "$sa" ]] && sa_flag=(--service-account="$sa") && echo "VM identity: $sa"
# The VM clones anonymously: an SSH remote becomes its HTTPS form (public repo).
repo="$(git -C "$root" remote get-url origin)"
[[ "$repo" =~ ^git@([^:]+):(.+)$ ]] && repo="https://${BASH_REMATCH[1]}/${BASH_REMATCH[2]}"
meta="h3-repo=$repo,h3-ref=$ref,h3-gcs=$gcs,h3-hours=$hours"
files="startup-script=$root/scripts/tpu/gce-startup.sh"
if [[ -n "${H3_TPU_JOB:-}" ]]; then
  [[ -f "$H3_TPU_JOB" ]] || { echo "H3_TPU_JOB=$H3_TPU_JOB is not a file" >&2; exit 2; }
  files="$files,h3-job=$(cd "$(dirname "$H3_TPU_JOB")" && pwd)/$(basename "$H3_TPU_JOB")"
  echo "job: $H3_TPU_JOB"
fi
filter='^job |H3-TPU|^(machine|commit|plugin|pjrt|attr|client|memory|==|all |exit |test result)|FAIL|rel [0-9.e+-]+ +FAIL'

if [[ "$machine" =~ ^v[0-9] ]]; then
  # A Cloud TPU API node: the VM deletes the node through the TPU API.
  runtime="${H3_TPU_RUNTIME:-}"
  if [[ -z "$runtime" ]]; then
    case "$machine" in
      v6e-*) runtime=v2-alpha-tpuv6e ;;
      v5litepod-*) runtime=v2-alpha-tpuv5-lite ;;
      v5p-*) runtime=v2-alpha-tpuv5 ;;
      *) echo "no default runtime for $machine: set H3_TPU_RUNTIME" >&2; exit 2 ;;
    esac
  fi
  case "${H3_TPU_PROVISIONING:-SPOT}" in
    SPOT) prov=(--spot) ;;
    STANDARD) prov=() ;;
    *) echo "a TPU API node takes H3_TPU_PROVISIONING=SPOT or STANDARD" >&2; exit 2 ;;
  esac
  [[ -n "$gcs" ]] || { echo "a TPU API node is followed through its log in the bucket: H3_TPU_GCS cannot be none" >&2; exit 2; }
  gcloud compute tpus tpu-vm create "$name" \
    --zone="$zone" \
    --accelerator-type="$machine" \
    --version="$runtime" \
    ${prov[@]+"${prov[@]}"} \
    --scopes=https://www.googleapis.com/auth/cloud-platform ${sa_flag[@]+"${sa_flag[@]}"} \
    --metadata="$meta,h3-tpu-node=$name,h3-zone=$zone,h3-project=$project" \
    --metadata-from-file="$files"

  echo "created TPU node $name in $zone ($machine, ${H3_TPU_PROVISIONING:-SPOT}, $runtime, ref $ref); it deletes itself when done or after ${hours} h"
  echo "following $gcs/$name.log until H3-TPU-DONE (Ctrl-C stops following, not the VM)"
  seen=0
  while :; do
    state="$(gcloud compute tpus tpu-vm describe "$name" --zone="$zone" --format='value(state)' 2>/dev/null)" || state=GONE
    log="$(gcloud storage cat "$gcs/$name.log" 2>/dev/null || true)"
    if (( ${#log} > seen )); then
      printf '%s\n' "${log:seen}" | grep -E "$filter" || true
      seen=${#log}
    fi
    if printf '%s' "$log" | grep -q 'H3-TPU-DONE'; then
      echo "results: gcloud storage ls $gcs/"
      break
    fi
    case "$state" in
      GONE) echo "the node is gone"; break ;;
      PREEMPTED|TERMINATED)
        echo "the node was $state before it finished; deleting it"
        gcloud compute tpus tpu-vm delete "$name" --zone="$zone" --quiet --async || true
        break ;;
    esac
    sleep 60
  done
  exit 0
fi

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
  --scopes=cloud-platform ${sa_flag[@]+"${sa_flag[@]}"} \
  --metadata="$meta" \
  --metadata-from-file="$files"

echo "created $name in $zone ($machine, ref $ref); it deletes itself when done or after ${hours} h"
echo "following the serial console until H3-TPU-DONE (Ctrl-C stops following, not the VM)"
start=0
while :; do
  out="$(gcloud compute instances get-serial-port-output "$name" --zone="$zone" --start="$start" 2>/dev/null)" || {
    echo "the VM is gone"; break; }
  if [[ -n "$out" ]]; then
    printf '%s\n' "$out" | grep -E "$filter" || true
    start=$((start + ${#out}))
    if printf '%s' "$out" | grep -q 'H3-TPU-DONE'; then
      [[ -n "$gcs" ]] && echo "results: gcloud storage ls $gcs/"
      break
    fi
  fi
  sleep 30
done
