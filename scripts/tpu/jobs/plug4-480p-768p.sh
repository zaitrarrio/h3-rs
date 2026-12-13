#!/usr/bin/env bash
# The real-weights h3-plug4 draft (scripts/tpu/jobs/plug4-draft.sh) at 480p
# and then at 768p on one node: 768p is the canvas the CUDA numbers in
# CLAUDE.md are quoted at (4 dense forwards of the same variant), so this is
# the job for an H100-class chip (v6e-1). The weights are fetched once.
#
#   H3_TPU_JOB=scripts/tpu/jobs/plug4-480p-768p.sh H3_TPU_HOURS=3 \
#     scripts/tpu/hunt.sh us-east1-d:v6e-1 …
exec env H3_JOB_TIERS="480p 768p" H3_JOB_ALL_TIERS=1 bash scripts/tpu/jobs/plug4-draft.sh
