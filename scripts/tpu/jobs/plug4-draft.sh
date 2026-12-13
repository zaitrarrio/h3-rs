#!/usr/bin/env bash
# A real-weights clip on a TPU VM: LongLive-Plug's four-step draft (h3-plug4)
# of the fox prompt, seed 7, bf16 weights, blocks streamed from host memory.
# Run by scripts/tpu/gce-startup.sh as the instance's `h3-job` (gce-run.sh
# with H3_TPU_JOB=scripts/tpu/jobs/plug4-draft.sh), in /opt/h3-rs, with OUT
# the result folder it uploads.
#
# The TPU API's boot disk is 100 GB, so the weights live in RAM (a tmpfs):
# the text encoder (67 GB) first, the prompt encoded to an embedding, the
# encoder deleted, then the DiT (66 GB) and the VAEs (11 GB): ~145 GB at the
# peak with the streamed blocks' host copy, which needs a host with ≥ 176 GB
# (v6e-1, v5litepod-4 and up). Everything comes from public Hugging Face
# repos. H3_JOB_TIERS (default "480p 288p") are tried in order until one
# writes a clip; with H3_JOB_ALL_TIERS=1 every tier is rendered (each in its
# own process, so each pays its own XLA compilation).
set -uo pipefail
: "${OUT:?OUT is the result folder}"
mkdir -p "$OUT"
log() { echo "job $(date -u +%T) $*"; }
t0=$SECONDS
prompt="A red fox trots through fresh snow in a birch forest at dawn, its breath steaming, low golden sunlight, shallow depth of field; snow crunches softly under its paws and a distant woodpecker taps."

{
  echo "host     $(nproc) vCPU, $(awk '/MemTotal/ {printf "%.0f GB", $2 / 1e6}' /proc/meminfo)"
  echo "machine  $(curl -fs -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type || true)"
  echo "commit   $(git rev-parse --short HEAD)"
} | tee "$OUT/host.txt"

log "build"
cargo build --release --locked -p h3-cli --features tpu 2>&1 | tail -n 2
h3=./target/release/h3
[[ -x $h3 ]] || { log "build failed"; exit 1; }

log "tools"
apt-get install -yq ffmpeg time >/dev/null 2>&1 || log "ffmpeg / time missing"
/opt/tpu/bin/pip install -q -U huggingface_hub safetensors numpy 2>&1 | tail -n 1
/opt/tpu/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -n 1
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PATH="/opt/tpu/bin:$PATH"

ram_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
mkdir -p /w && mount -t tmpfs -o size=$((ram_gb - 12))g tmpfs /w || { log "tmpfs failed"; exit 1; }
base=/w/h3-base plug=/w/plug4
# Weights come from a mirror in the results bucket when it has them
# (gs://<bucket>/weights/<repo>/<part>, same region as the node, no rate
# limit), else from Hugging Face, and are then copied to the mirror for the
# next run. Unauthenticated Hugging Face downloads of this size get 429s from
# its CDN (2026-12-13, the third 147 GB pull of a day): they are retried with
# a growing pause, at the default transfer concurrency after the first
# failure; `hf download` resumes what it has.
gcs="$(curl -fs -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/h3-gcs || true)"
mirror=""
if [[ "$gcs" == gs://* ]] && command -v gcloud >/dev/null; then
  b="${gcs#gs://}"; mirror="gs://${b%%/*}/weights"
fi
log "weights mirror: ${mirror:-none (no bucket or no gcloud on this image)}"
fetch() { # fetch REPO DIR PATTERN…: one --include per pattern (hf 2.x reads
  # further words after --include as file names, which matched nothing)
  local repo="$1" dir="$2"; shift 2
  local s=$SECONDS inc=() p part need=() try
  mkdir -p "$dir"
  for p in "$@"; do
    part="${p%/\*}"
    if [[ -n "$mirror" ]] && gcloud storage ls "$mirror/$repo/$part.complete" >/dev/null 2>&1; then
      if [[ "$p" == */\* ]]; then
        mkdir -p "$dir/$part" && gcloud storage rsync -r "$mirror/$repo/$part" "$dir/$part" >/dev/null 2>&1
      else
        gcloud storage cp "$mirror/$repo/$part" "$dir/$part" >/dev/null 2>&1
      fi && { log "mirror: $repo $part"; continue; }
      log "mirror copy of $repo $part failed; taking it from Hugging Face"
    fi
    need+=("$p")
  done
  if ((${#need[@]})); then
    for p in "${need[@]}"; do inc+=(--include "$p"); done
    for try in 1 2 3 4 5 6; do
      hf download "$repo" --local-dir "$dir" "${inc[@]}" >/dev/null 2>"$OUT/hf-download.txt" && break
      log "download $repo failed (try $try): $(tail -n 1 "$OUT/hf-download.txt" | cut -c1-200)"
      ((try == 6)) && return 1
      unset HF_XET_HIGH_PERFORMANCE
      sleep $((try * 60))
    done
    for p in "${need[@]}"; do
      part="${p%/\*}"
      if [[ "$p" == */\* ]]; then
        [[ -n "$(ls -A "$dir/$part" 2>/dev/null)" ]] || { log "download $repo: nothing under $part"; return 1; }
      fi
      [[ -n "$mirror" ]] || continue
      if [[ "$p" == */\* ]]; then
        gcloud storage rsync -r "$dir/$part" "$mirror/$repo/$part" >/dev/null 2>&1
      else
        gcloud storage cp "$dir/$part" "$mirror/$repo/$part" >/dev/null 2>&1
      fi && echo ok | gcloud storage cp - "$mirror/$repo/$part.complete" >/dev/null 2>&1 \
        || log "mirror upload of $repo $part failed (the run goes on)"
    done
  fi
  log "fetched $repo $* into $dir: $(du -sh "$dir" | cut -f1) in $((SECONDS - s)) s"
}

# The prompt's embedding is kept in the mirror too: a later run (a spot node
# is often preempted before it finishes) skips the 63 GB encoder.
small=('tokenizer/*' 'processor/*' 'model_index.json' 'scheduler/*' 'audio_scheduler/*')
embed_key="embeds/plug4-draft-$(printf '%s' "$prompt" | sha256sum | cut -c1-16).safetensors"
mkdir -p /w/embeds
if [[ -n "$mirror" ]] && gcloud storage cp "$mirror/$embed_key" /w/embeds/prompt.safetensors >/dev/null 2>&1; then
  log "embedding from the mirror ($embed_key); the text encoder is not fetched"
  fetch MiniMaxAI/MiniMax-H3 "$base" "${small[@]}" || exit 1
else
  log "text encoder"
  fetch MiniMaxAI/MiniMax-H3 "$base" 'text_encoder/*' "${small[@]}" || exit 1
  s=$SECONDS
  for be in tpu cpu; do
    rm -rf /w/embeds
    if $h3 encode --backend "$be" --model-dir "$base" --encoder stream --prompt "$prompt" --out-dir /w/embeds \
        > "$OUT/encode-$be.txt" 2>&1; then
      log "encoded on $be in $((SECONDS - s)) s"; break
    fi
    log "encode on $be failed: $(tail -n 3 "$OUT/encode-$be.txt" | tr '\n' ' ')"
  done
  rm -rf "$base/text_encoder"
fi
embeds="$(ls /w/embeds/*.safetensors 2>/dev/null | head -n 1)"
[[ -n "$embeds" ]] || { log "no embedding"; exit 1; }
[[ -n "$mirror" ]] && gcloud storage cp -n "$embeds" "$mirror/$embed_key" >/dev/null 2>&1

log "DiT, VAEs, adapter"
fetch MiniMaxAI/MiniMax-H3 "$base" 'transformer/*' 'vae/*' 'audio_vae/*' || exit 1
fetch Efficient-Large-Model/LongLive-Plug-MiniMax-H3-few-step "$plug" 'generator_lora.pt' 'EXPORT_VALIDATION.json' || exit 1
/opt/tpu/bin/python3 scripts/reference/convert_longlive_plug.py "$plug" > "$OUT/convert.txt" 2>&1 || { log "adapter conversion failed: $(tail -n 2 "$OUT/convert.txt")"; exit 1; }
rm -f "$plug/generator_lora.pt"
free -g | sed -n 2p | sed 's/^/job mem /'

for tier in ${H3_JOB_TIERS:-480p 288p}; do
  log "generate $tier"
  s=$SECONDS
  timer=(); [[ -x /usr/bin/time ]] && timer=(/usr/bin/time -v)
  # The stage lines go to the job log as they are printed: a preempted spot
  # node then still leaves its load and step times in the bucket.
  ${timer[@]+"${timer[@]}"} $h3 generate --backend tpu --variant h3-plug4 \
      --model-dir "$base" --variant-dir "$plug" --embeds "$embeds" \
      --weights bf16 --stream-blocks --tier "$tier" --seed 7 \
      --out "$OUT/draft-$tier.y4m" 2>&1 | tee "$OUT/generate-$tier.txt" \
    | grep --line-buffered -E '^(tpu:|load|prompt|step|run 0|wrote)'
  if (( PIPESTATUS[0] == 0 )); then
    log "generate $tier ok in $((SECONDS - s)) s"
    grep -E 'Maximum resident' "$OUT/generate-$tier.txt"
    if command -v ffmpeg >/dev/null; then
      ffmpeg -loglevel error -y -i "$OUT/draft-$tier.y4m" -i "$OUT/draft-$tier.wav" \
        -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac "$OUT/draft-$tier.mp4" \
        && ffmpeg -loglevel error -y -i "$OUT/draft-$tier.y4m" \
          -vf "select=not(mod(n\,31)),scale=320:-1,tile=5x1" -frames:v 1 "$OUT/draft-$tier-strip.jpg" \
        && rm -f "$OUT/draft-$tier.y4m"
    fi
    [[ "${H3_JOB_ALL_TIERS:-}" == 1 ]] && continue
    break
  fi
  log "generate $tier failed in $((SECONDS - s)) s: $(grep -vE '^\s' "$OUT/generate-$tier.txt" | tail -n 4 | tr '\n' ' ')"
done
log "done in $((SECONDS - t0)) s"
ls -la "$OUT"
