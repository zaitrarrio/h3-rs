#!/usr/bin/env bash
# Startup script of an unattended TPU check VM (scripts/tpu/gce-run.sh sets it
# as the instance's `startup-script`). It installs a toolchain and libtpu,
# builds h3 with the TPU backend at the ref named in the instance metadata,
# runs scripts/tpu/check.sh, prints the result files to the serial console
# between H3-TPU markers, copies them to a bucket when one is named, and
# deletes the VM. Nobody has to log in.
#
# Instance metadata: h3-repo (git URL), h3-ref (branch / tag / commit),
# h3-gcs (gs://bucket/prefix, optional), h3-keep (1 = do not delete the VM).
set -uo pipefail
exec > >(tee -a /var/log/h3-tpu.log /dev/ttyS0) 2>&1

md() { curl -fs -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/$1" 2>/dev/null || true; }
repo="$(md instance/attributes/h3-repo)"; repo="${repo:-https://github.com/zaitrarrio/h3-rs}"
ref="$(md instance/attributes/h3-ref)"; ref="${ref:-main}"
gcs="$(md instance/attributes/h3-gcs)"
keep="$(md instance/attributes/h3-keep)"
name="$(md instance/name)"; zone="$(md instance/zone | sed 's|.*/||')"; project="$(md project/project-id)"

finish() {
  echo "H3-TPU-DONE status=$1"
  if [[ "$keep" != "1" ]]; then
    # The max-run-duration set at creation is the backstop if this fails.
    token="$(md instance/service-accounts/default/token | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])' 2>/dev/null)"
    curl -fs -X DELETE -H "Authorization: Bearer $token" \
      "https://compute.googleapis.com/compute/v1/projects/$project/zones/$zone/instances/$name" >/dev/null \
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
cd /opt/h3-rs
status=ok
timeout 3h bash scripts/tpu/check.sh "$name" || status="check-exit-$?"

out="$(ls -d docs/runs/*-tpu-check 2>/dev/null | tail -n 1)"
if [[ -n "$out" ]]; then
  for f in "$out"/*.txt; do
    echo "H3-TPU-FILE-BEGIN $(basename "$f")"
    cat "$f"
    echo "H3-TPU-FILE-END $(basename "$f")"
  done
  if [[ -n "$gcs" ]]; then
    tar -C "$(dirname "$out")" -czf /tmp/h3-tpu.tgz "$(basename "$out")"
    token="$(md instance/service-accounts/default/token | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')"
    b="${gcs#gs://}"; bucket="${b%%/*}"; prefix="${b#*/}"; [[ "$prefix" == "$b" ]] && prefix=""
    curl -fs -X POST -H "Authorization: Bearer $token" -H 'Content-Type: application/gzip' \
      --data-binary @/tmp/h3-tpu.tgz \
      "https://storage.googleapis.com/upload/storage/v1/b/$bucket/o?uploadType=media&name=${prefix:+$prefix/}$(basename "$out").tgz" >/dev/null \
      && echo "H3-TPU-UPLOADED $gcs/$(basename "$out").tgz" || echo "H3-TPU-UPLOAD-FAILED $gcs (the VM's service account needs storage.objects.create on the bucket)"
  fi
fi
finish "$status"
