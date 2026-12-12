#!/usr/bin/env bash
# The TPU backend's conformance and torch-parity tests on jaxlib's XLA CPU
# client (scripts/tpu/xla_bridge.py): the same StableHLO a TPU would compile.
# Needs `pip install jax` (CI pins 0.12.1). Fails rather than skips when the
# bridge does not start.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
python3 -c 'import jax' 2>/dev/null || {
  echo "jax is not importable by python3: pip install jax" >&2
  exit 2
}
export H3_TPU_BRIDGE="${H3_TPU_BRIDGE:-python3 $root/scripts/tpu/xla_bridge.py}"
cargo test -p h3-tpu --release --locked -- --nocapture "$@"
H3_TPU_PRECISION=bf16 cargo test -p h3-tpu --release --locked -- --nocapture "$@"
