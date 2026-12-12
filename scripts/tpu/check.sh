#!/usr/bin/env bash
# First contact with a TPU VM: build, probe the plugin, run the conformance
# suite plain and under each switch, and keep the output under docs/runs/.
#
#   scripts/tpu/check.sh [NAME]      # NAME defaults to gce-<machine type>
#
# Needs: a Compute Engine TPU VM (ct5p-hightpu-4t, tpu7x-standard-4t, …), a
# Rust toolchain, and libtpu (`pip install libtpu`, or the image's
# /lib/libtpu.so). H3_TPU_PLUGIN overrides the plugin path.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

plugin="${H3_TPU_PLUGIN:-${TPU_LIBRARY_PATH:-}}"
if [[ -z "$plugin" ]]; then
  for p in /lib/libtpu.so /usr/lib/libtpu.so \
    "$(python3 -c 'import libtpu, os; print(os.path.join(os.path.dirname(libtpu.__file__), "libtpu.so"))' 2>/dev/null || true)"; do
    if [[ -n "$p" && -f "$p" ]]; then plugin="$p"; break; fi
  done
fi
if [[ -z "$plugin" || ! -f "$plugin" ]]; then
  echo "no libtpu.so found: pip install libtpu, or set H3_TPU_PLUGIN" >&2
  exit 2
fi
export H3_TPU_PLUGIN="$plugin"

machine="$(curl -fs -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/machine-type 2>/dev/null | sed 's|.*/||' || true)"
# A Cloud TPU API node's machine type is its host's: name the accelerator.
accel="$(curl -fs -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type 2>/dev/null || true)"
[[ -n "$accel" ]] && machine="$accel"
name="${1:-gce-${machine:-unknown}}"
out="docs/runs/$(date -u +%F)-${name}-tpu-check"
mkdir -p "$out"

cargo build --release --locked -p h3-cli --features tpu
cargo build --release --locked -p h3-tpu --example probe

{
  echo "machine  ${machine:-unknown}"
  echo "commit   $(git rev-parse --short HEAD)"
  ./target/release/examples/probe "$plugin"
} 2>&1 | tee "$out/probe.txt"

run() { # run LABEL [VAR=VALUE…]
  local label="$1"; shift
  echo "== $label"
  ( env "$@" ./target/release/h3 check --backend tpu 2>&1; echo "exit $?" ) | tee "$out/check-$label.txt" | tail -n 3
}
run bf16
run bf16-sync H3_TPU_SYNC=1
run bf16-no-donate H3_TPU_NO_DONATE=1
run bf16-attn-rows-5 H3_TPU_ATTN_ROWS=5
run f32 H3_TPU_PRECISION=f32

( cargo test --release --locked -p h3-tpu --test parity -- --nocapture 2>&1; echo "exit $?" ) | tee "$out/parity.txt" | tail -n 4
echo "written to $out (add a README.md with the hardware and what failed before committing it)"
