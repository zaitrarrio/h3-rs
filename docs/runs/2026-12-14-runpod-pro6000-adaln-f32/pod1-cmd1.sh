set -u
# h3-rs 1e859f1 (AdaLN rows as one-row GEMMs, batch-independent). CUDA check, all 24 F32 tables,
# own-table vs --tables clips (byte identity), then publish to the run bucket and the EU volume.
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
fin() { kill $PROG; terminate; exit 0; }
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
apt-get install -y -qq python3 python3-numpy >/dev/null 2>&1 && echo "numpy ok"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
echo "== h3 check --backend cuda ($(date -u +%T))"
/w/h3-bin check --backend cuda > /root/res/check.log 2>&1; echo "check exit $?"
grep -E "^(cuda|adaln)|checks pass|FAIL" /root/res/check.log
up /root/res/check.log @PUT:res/check.log@
grep -q "checks pass" /root/res/check.log || { echo "check failed: stopping"; fin; }
# Pin cuBLASLt's candidate (FP4 / MXFP8 plans are otherwise chosen by timing, which can differ between runs)
export H3_CUDA_LT_NTH=0
mkdir -p /root/tables32 /root/pikaplug
ln -sfn /w/pika-h3-flex/fl2va /root/pikaplug/fl2va; ln -sfn /w/pika-h3-flex/ref2va /root/pikaplug/ref2va; ln -sfn /workspace/h3-rs/plug4/generator_lora.safetensors /root/pikaplug/generator_lora.safetensors
t32() { n=$1; shift; f=/root/tables32/$n.adaln.safetensors; T0=$(date +%s%3N)
  timeout 1800 /w/h3-bin adaln-tables --backend cuda --f32 "$@" --out $f > /root/res/t32-$n.log 2>&1; rc=$?
  echo "t32 $n exit $rc $(( $(date +%s%3N) - T0 )) ms: $(grep -E 'timesteps|rror' /root/res/t32-$n.log | sed -E 's/\[[^]]*\]/[…]/' | tail -1)"
  /w/h3-bin adaln-tables "$@" --out $f --check 2>&1 | grep -vE "^(contract|adapter):" | tail -1; }
par() { local p=(); for c in "$@"; do eval "t32 $c" & p+=($!); done; wait "${p[@]}"; }
B=/w/h3-base; T="--model-dir $B --transformer $B/transformer"; R="--model-dir $B --transformer /w/h3-ref2va/transformer_ref --task ref2va"
TR4=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors | head -1)")
TR8=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors | head -1)")
TRIM=$(find -L /workspace/weights/fasth3-trim-8step-nvfp4.broken-2026-12-03 -name fastvideo_fasth3_trim_8step_nvfp4.safetensors | head -1)
echo "trim file: $TRIM ($(stat -c %s "$TRIM") bytes, rev $(cat /workspace/weights/fasth3-trim-8step-nvfp4.broken-2026-12-03/.fv-revision 2>/dev/null))"
echo "== wave A1: the three verification tables + five more on the staged base / ref / QAD trees ($(date -u +%T))"
/w/h3-bin encode --model-dir $B --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode.log 2>&1 & EP=$!
par "h3-plug4 --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $T" "h3-turbo8 --variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v $T" "fasth3-qad-v2 --variant fasth3-qad-v2 --model-dir $B --variant-dir /w/fasth3-qad-v2" \
  "h3 --variant h3 $T" "h3-ref --variant h3 $R" "h3-25step --variant h3 --steps 25 $T" "h3-plug4-ref --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $R" "h3-turbo4 --variant h3-turbo4 --variant-dir /w/h3-turbo-fl2v $T"
wait $EP; echo "encode exit $?"; E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir $B --tier 288p --frames 124 --embeds $E --seed 7 --backend cuda"; TAILN=2
# clips in the background (clip() sets a global n: the loop uses m)
( for v in "plug4|--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4|h3-plug4" "turbo8|--variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v|h3-turbo8" "qad|--variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2|fasth3-qad-v2"; do
  IFS='|' read -r m P t <<< "$v"
  clip $m-own /w/h3-bin generate $P $A --out /root/res/$m-own.y4m
  clip $m-t32 /w/h3-bin generate $P $A --tables /root/tables32/$t.adaln.safetensors --out /root/res/$m-t32.y4m
  same $m-own $m-t32; done > /root/res/clips.txt 2>&1 ) & CP=$!
echo "== wave A2 ($(date -u +%T))"
par "h3-cfg --variant h3-cfg --variant-dir /w/longlive-plug/minimax-h3-cfg $T" "h3-turbo4-ref --variant h3-turbo4-ref --variant-dir $TR4 --model-dir $B --transformer /w/h3-ref2va/transformer_ref" "h3-turbo8-ref --variant h3-turbo8-ref --variant-dir $TR8 --model-dir $B --transformer /w/h3-ref2va/transformer_ref" "fasth3-v1 --variant fasth3-v1 --adapter /w/FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors $T" \
  "pika-flex --variant pika-flex --task fl2va --variant-dir /w/pika-h3-flex $T" "pika-flex-ref --variant pika-flex --variant-dir /w/pika-h3-flex $R" "pika-plug4 --variant pika-plug4 --task fl2va --variant-dir /root/pikaplug $T" "pika-plug4-ref --variant pika-plug4 --variant-dir /root/pikaplug $R"
echo "== wave B: the other trees, read from the volume (only the modulation weights are read) ($(date -u +%T))"
par "fasth3-trim --variant fasth3-trim --model-dir $B --transformer $TRIM" "fasth3-trim-fp8 --variant fasth3-trim-fp8 --model-dir $B --variant-dir /w/fasth3-trim-8step-fp8" "fasth3-trim-bf16 --variant fasth3-trim-bf16 --model-dir $B --variant-dir /w/fasth3-trim-8step" \
  "fasth3-omni-fp8 --variant fasth3-omni-fp8 --model-dir $B --variant-dir /w/fasth3-omni-fp8" "fasth3-omni-nvfp4 --variant fasth3-omni-nvfp4 --model-dir $B --variant-dir /w/fasth3-omni-nvfp4-qad" \
  "fasth3-v2 --variant fasth3-v2 --model-dir /w/h3-8step" "fasth3-omni --variant fasth3-omni --model-dir $B --variant-dir /w/fasth3-omni-8step-v1" "longlive-h3 --variant longlive-h3 --model-dir $B --variant-dir /w/longlive-h3"
echo "== waiting for the clips ($(date -u +%T))"; wait $CP; cat /root/res/clips.txt
for m in plug4-own plug4-t32 turbo8-own turbo8-t32 qad-own qad-t32; do frames $m >/dev/null 2>&1; done
pack @PUT:res/f32.tgz@
ok=1; for m in plug4 turbo8 qad; do for e in y4m wav; do a=/root/res/$m-own.$e; b=/root/res/$m-t32.$e
  if [ -f $a ] && [ -f $b ]; then cmp -s $a $b || ok=0; elif [ $e = y4m ]; then ok=0; fi; done; done
[ $ok = 1 ] || { echo "F32 tables do not reproduce the own-table clips: not published"; fin; }
cd /root/tables32 && sha256sum *.adaln.safetensors > sha256.txt && cat sha256.txt && ls -la | tail -n +4
n=$(ls *.adaln.safetensors | wc -l); echo "$n tables"
[ "$n" = 24 ] || { echo "not 24 tables: not published"; fin; }
echo "== upload ($(date -u +%T))"
up h3.adaln.safetensors @PUT:tables32/h3.adaln.safetensors@ &
up h3-ref.adaln.safetensors @PUT:tables32/h3-ref.adaln.safetensors@ &
up h3-25step.adaln.safetensors @PUT:tables32/h3-25step.adaln.safetensors@ &
up h3-plug4.adaln.safetensors @PUT:tables32/h3-plug4.adaln.safetensors@ &
up h3-plug4-ref.adaln.safetensors @PUT:tables32/h3-plug4-ref.adaln.safetensors@ &
up h3-turbo4.adaln.safetensors @PUT:tables32/h3-turbo4.adaln.safetensors@ &
up h3-turbo8.adaln.safetensors @PUT:tables32/h3-turbo8.adaln.safetensors@ &
up h3-turbo4-ref.adaln.safetensors @PUT:tables32/h3-turbo4-ref.adaln.safetensors@ &
up h3-turbo8-ref.adaln.safetensors @PUT:tables32/h3-turbo8-ref.adaln.safetensors@ &
up h3-cfg.adaln.safetensors @PUT:tables32/h3-cfg.adaln.safetensors@ &
up fasth3-v1.adaln.safetensors @PUT:tables32/fasth3-v1.adaln.safetensors@ &
up pika-flex.adaln.safetensors @PUT:tables32/pika-flex.adaln.safetensors@ &
up pika-flex-ref.adaln.safetensors @PUT:tables32/pika-flex-ref.adaln.safetensors@ &
up pika-plug4.adaln.safetensors @PUT:tables32/pika-plug4.adaln.safetensors@ &
up pika-plug4-ref.adaln.safetensors @PUT:tables32/pika-plug4-ref.adaln.safetensors@ &
up fasth3-v2.adaln.safetensors @PUT:tables32/fasth3-v2.adaln.safetensors@ &
up fasth3-trim.adaln.safetensors @PUT:tables32/fasth3-trim.adaln.safetensors@ &
up fasth3-trim-bf16.adaln.safetensors @PUT:tables32/fasth3-trim-bf16.adaln.safetensors@ &
up fasth3-trim-fp8.adaln.safetensors @PUT:tables32/fasth3-trim-fp8.adaln.safetensors@ &
up fasth3-qad-v2.adaln.safetensors @PUT:tables32/fasth3-qad-v2.adaln.safetensors@ &
up fasth3-omni.adaln.safetensors @PUT:tables32/fasth3-omni.adaln.safetensors@ &
up fasth3-omni-fp8.adaln.safetensors @PUT:tables32/fasth3-omni-fp8.adaln.safetensors@ &
up fasth3-omni-nvfp4.adaln.safetensors @PUT:tables32/fasth3-omni-nvfp4.adaln.safetensors@ &
up longlive-h3.adaln.safetensors @PUT:tables32/longlive-h3.adaln.safetensors@ &
wait $(jobs -p | grep -v "^$PROG$"); up sha256.txt @PUT:tables32/sha256.txt@; echo "uploaded ($(date -u +%T))"
V=/workspace/weights/h3-rs/tables; D=20261214-h3-1e859f1-f32
if [ -e $V/$D ]; then echo "$V/$D exists, not touched"; else
  mkdir -p $V/.tmp-$D && cp /root/tables32/*.adaln.safetensors /root/tables32/sha256.txt $V/.tmp-$D/ && (cd $V/.tmp-$D && sha256sum -c --quiet sha256.txt) && {
    echo "h3-rs $(date -u +%F): h3 adaln-tables --f32 (h3-rs 1e859f1, rows batch-independent, H3_CUDA_LT_NTH=0), RTX PRO 6000 Server Edition; docs/runs/2026-12-14-runpod-pro6000-adaln-f32" > $V/.tmp-$D/.complete
    echo "h3-rs/tables/$D" > $V/.tmp-$D/.fv-source; mv $V/.tmp-$D $V/$D && echo "volume: $V/$D ($(ls $V/$D/*.safetensors | wc -l) tables, sha256 ok on the volume)"; } || echo "volume copy FAILED, left at $V/.tmp-$D"; fi
ls -la $V | tail -n +2; du -sh $V/$D
fin
