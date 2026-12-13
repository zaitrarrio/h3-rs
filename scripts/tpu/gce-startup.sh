#!/usr/bin/env bash
# Startup script of an unattended TPU check VM (scripts/tpu/gce-run.sh sets it
# as the instance's `startup-script`). It installs a toolchain and libtpu,
# builds h3 with the TPU backend at the ref named in the instance metadata,
# runs scripts/tpu/check.sh, prints the result files to the serial console
# between H3-TPU markers, copies them to a bucket when one is named, and
# deletes the VM. Nobody has to log in.
#
# Instance metadata: h3-repo (git URL), h3-ref (branch / tag / commit),
# h3-gcs (gs://bucket/prefix, optional), h3-keep (1 = do not delete the VM),
# h3-hours (the hard stop; the check gets it less 10 minutes). A Cloud TPU API
# node also carries h3-tpu-node / h3-zone / h3-project: it deletes the node
# through the TPU API (Compute Engine cannot delete it), arms its own hard stop
# (the TPU API has no max-run-duration), and uploads its log to
# <h3-gcs>/<node>.log every minute (gcloud has no serial console for it).
# h3-job (a bash script, optional) runs instead of check.sh, in /opt/h3-rs
# with OUT=docs/runs/<date>-<name>-tpu-job (`scripts/tpu/jobs/`); its folder
# is uploaded the same way, and its media files (mp4, wav, jpg) one by one.
set -uo pipefail
exec > >(tee -a /var/log/h3-tpu.log /dev/ttyS0) 2>&1

md() { curl -fs -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/$1" 2>/dev/null || true; }
repo="$(md instance/attributes/h3-repo)"; repo="${repo:-https://github.com/zaitrarrio/h3-rs}"
ref="$(md instance/attributes/h3-ref)"; ref="${ref:-main}"
gcs="$(md instance/attributes/h3-gcs)"
keep="$(md instance/attributes/h3-keep)"
hours="$(md instance/attributes/h3-hours)"; hours="${hours:-4}"
node="$(md instance/attributes/h3-tpu-node)"
name="$(md instance/name)"; zone="$(md instance/zone | sed 's|.*/||')"; project="$(md project/project-id)"
if [[ -n "$node" ]]; then
  name="$node"
  z="$(md instance/attributes/h3-zone)"; zone="${z:-$zone}"
  p="$(md instance/attributes/h3-project)"; project="${p:-$project}"
fi

token() { md instance/service-accounts/default/token | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])' 2>/dev/null; }
gcs_put() { # gcs_put FILE OBJECT-NAME [CONTENT-TYPE]
  local b="${gcs#gs://}" bucket prefix
  bucket="${b%%/*}"; prefix="${b#*/}"; [[ "$prefix" == "$b" ]] && prefix=""
  curl -fs -X POST -H "Authorization: Bearer $(token)" -H "Content-Type: ${3:-text/plain}" \
    --data-binary @"$1" \
    "https://storage.googleapis.com/upload/storage/v1/b/$bucket/o?uploadType=media&name=${prefix:+$prefix/}$2" >/dev/null
}
delete_url="https://compute.googleapis.com/compute/v1/projects/$project/zones/$zone/instances/$name"
[[ -n "$node" ]] && delete_url="https://tpu.googleapis.com/v2/projects/$project/locations/$zone/nodes/$node"

if [[ -n "$node" && "$keep" != "1" ]]; then
  # The hard stop, on the VM itself so that nothing outside has to stay up.
  cat > /usr/local/bin/h3-delete-self <<EOF
#!/usr/bin/env bash
t="\$(curl -fs -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')"
curl -fs -X DELETE -H "Authorization: Bearer \$t" "$delete_url" >/dev/null || shutdown -h now
EOF
  chmod +x /usr/local/bin/h3-delete-self
  nohup setsid bash -c "sleep $((hours * 3600)); /usr/local/bin/h3-delete-self" >/dev/null 2>&1 &
fi
if [[ -n "$node" && -n "$gcs" ]]; then
  nohup setsid bash -c "while sleep 60; do $(declare -f md token gcs_put); gcs=$gcs; gcs_put /var/log/h3-tpu.log $name.log; done" >/dev/null 2>&1 &
fi

finish() {
  echo "H3-TPU-DONE status=$1"
  [[ -n "$node" && -n "$gcs" ]] && { sleep 1; gcs_put /var/log/h3-tpu.log "$name.log" || true; }
  if [[ "$keep" != "1" ]]; then
    # The hard stop armed at creation (or above) is the backstop if this fails.
    curl -fs -X DELETE -H "Authorization: Bearer $(token)" "$delete_url" >/dev/null \
      || shutdown -h now
  fi
  exit 0
}

echo "H3-TPU-START $name $(date -u +%FT%TZ) ref=$ref"
export DEBIAN_FRONTEND=noninteractive HOME=/root
apt-get update -q && apt-get install -yq build-essential git curl ca-certificates python3-venv pkg-config || finish apt-failed
curl -fsS https://sh.rustup.rs | sh -s -- -y --profile minimal || finish rustup-failed
. /root/.cargo/env
python3 -m venv /opt/tpu && /opt/tpu/bin/pip install -q libtpu || finish libtpu-install-failed
plugin="$(/opt/tpu/bin/python3 -c 'import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), "libtpu.so"))')"
[[ -f /lib/libtpu.so ]] && plugin=/lib/libtpu.so   # the image's own, when it ships one
export H3_TPU_PLUGIN="$plugin"
echo "plugin $plugin"

git clone --depth 1 --branch "$ref" "$repo" /opt/h3-rs 2>/dev/null \
  || { git clone "$repo" /opt/h3-rs && git -C /opt/h3-rs checkout "$ref"; } || finish clone-failed
cd /opt/h3-rs || finish clone-failed
status=ok
job="$(md instance/attributes/h3-job)"
if [[ -n "$job" ]]; then
  printf '%s\n' "$job" > /opt/h3-job.sh
  OUT="docs/runs/$(date -u +%F)-$name-tpu-job"; export OUT
  timeout "$((hours * 60 - 10))m" bash /opt/h3-job.sh 2>&1 | tee "$OUT.log"
  rc=${PIPESTATUS[0]}; mkdir -p "$OUT"; mv "$OUT.log" "$OUT/job.txt"
  (( rc == 0 )) || status="job-exit-$rc"
  out="$OUT"
else
  timeout "$((hours * 60 - 10))m" bash scripts/tpu/check.sh "$name" || status="check-exit-$?"
  out="$(ls -d docs/runs/*-tpu-check 2>/dev/null | tail -n 1)"
fi

if [[ -n "$out" ]]; then
  for f in "$out"/*.txt; do
    echo "H3-TPU-FILE-BEGIN $(basename "$f")"
    cat "$f"
    echo "H3-TPU-FILE-END $(basename "$f")"
  done
  if [[ -n "$gcs" ]]; then
    tar -C "$(dirname "$out")" -czf /tmp/h3-tpu.tgz "$(basename "$out")"
    gcs_put /tmp/h3-tpu.tgz "$(basename "$out").tgz" application/gzip \
      && echo "H3-TPU-UPLOADED $gcs/$(basename "$out").tgz" || echo "H3-TPU-UPLOAD-FAILED $gcs (the VM's service account needs storage.objects.create on the bucket)"
    for f in "$out"/*.mp4 "$out"/*.wav "$out"/*.jpg; do
      [[ -f "$f" ]] || continue
      case "$f" in *.mp4) t=video/mp4 ;; *.wav) t=audio/wav ;; *) t=image/jpeg ;; esac
      gcs_put "$f" "$(basename "$out")/$(basename "$f")" "$t" && echo "H3-TPU-UPLOADED $gcs/$(basename "$out")/$(basename "$f")"
    done
  fi
fi
finish "$status"
