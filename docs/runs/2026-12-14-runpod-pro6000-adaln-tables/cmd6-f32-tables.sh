set -u
# progress: the output so far goes up every 30 s (the boot uploads it only at the end)
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
. /root/common.sh
# h3-rs 13d5c81 (adaln-tables --f32): the F16 tables round the rows, and a run reading them is not the run that
# computes its own (plug4 21.0 dB in cmd 5). Same rows stored F32: must be byte-identical to the own-table clips.
curl -sf -o /w/h3-bin32 @GET:h3-bin32@ && chmod +x /w/h3-bin32 && echo "h3-bin32 $(sha256sum < /w/h3-bin32 | cut -c1-16)"
mkdir -p /root/tables32
t32() { n=$1; shift; f=/root/tables32/$n.adaln.safetensors; T0=$(date +%s%3N)
  timeout 1800 /w/h3-bin32 adaln-tables --backend cuda --f32 "$@" --out $f > /root/res/t32-$n.log 2>&1; rc=$?
  echo "t32 $n exit $rc $(( $(date +%s%3N) - T0 )) ms: $(grep -E 'timesteps|rror' /root/res/t32-$n.log | sed -E 's/\[[^]]*\]/[…]/' | tail -1)"
  /w/h3-bin32 adaln-tables "$@" --out $f --check 2>&1 | grep -vE "^(contract|adapter):" | tail -1; }
B=/w/h3-base; T="--model-dir $B --transformer $B/transformer"; R="--model-dir $B --transformer /w/h3-ref2va/transformer_ref --task ref2va"
t32 h3-plug4 --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $T &
t32 fasth3-qad-v2 --variant fasth3-qad-v2 --model-dir $B --variant-dir /root/new/fasth3-qad-v2 &
wait
E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir /w/h3-base --tier 288p --frames 124 --embeds $E --seed 7 --backend cuda"
TAILN=3
clip plug4-t32 /w/h3-bin32 generate --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $A --tables /root/tables32/h3-plug4.adaln.safetensors --out /root/res/plug4-t32.y4m
same plug4-own plug4-t32
clip qad-t32 /w/h3-bin32 generate --variant fasth3-qad-v2 --variant-dir /root/new/fasth3-qad-v2 $A --tables /root/tables32/fasth3-qad-v2.adaln.safetensors --out /root/res/qad-t32.y4m
same qad-own qad-t32
clip plug4-own32 /w/h3-bin32 generate --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $A --out /root/res/plug4-own32.y4m
same plug4-own plug4-own32
if ! cmp -s /root/res/plug4-own.y4m /root/res/plug4-t32.y4m; then echo "F32 tables are not byte-identical either: stopping here"; kill $PROG; exit 0; fi
echo "== every table in F32, three at a time ($(date -u +%T))"
TR4=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors | head -1)")
TR8=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors | head -1)")
{ t32 h3 --variant h3 $T & t32 h3-ref --variant h3 $R & t32 h3-25step --variant h3 --steps 25 $T & wait; } 
{ t32 h3-plug4-ref --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $R & t32 h3-turbo4 --variant h3-turbo4 --variant-dir /w/h3-turbo-fl2v $T & t32 h3-turbo8 --variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v $T & wait; }
{ t32 h3-turbo4-ref --variant h3-turbo4-ref --variant-dir $TR4 --model-dir $B --transformer /w/h3-ref2va/transformer_ref & t32 h3-turbo8-ref --variant h3-turbo8-ref --variant-dir $TR8 --model-dir $B --transformer /w/h3-ref2va/transformer_ref & t32 h3-cfg --variant h3-cfg --variant-dir /w/longlive-plug/minimax-h3-cfg $T & wait; }
{ t32 fasth3-v1 --variant fasth3-v1 --adapter /w/FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors $T & t32 pika-flex --variant pika-flex --task fl2va --variant-dir /w/pika-h3-flex $T & t32 pika-flex-ref --variant pika-flex --variant-dir /w/pika-h3-flex $R & wait; }
{ t32 pika-plug4 --variant pika-plug4 --task fl2va --variant-dir /root/pikaplug $T & t32 pika-plug4-ref --variant pika-plug4 --variant-dir /root/pikaplug $R & t32 fasth3-trim-fp8 --variant fasth3-trim-fp8 --model-dir $B --variant-dir /root/new/fasth3-trim-8step-fp8 & wait; }
{ t32 fasth3-omni-fp8 --variant fasth3-omni-fp8 --model-dir $B --variant-dir /root/new/fasth3-omni-fp8 & t32 fasth3-omni-nvfp4 --variant fasth3-omni-nvfp4 --model-dir $B --variant-dir /root/new/fasth3-omni-nvfp4-qad & t32 fasth3-trim --variant fasth3-trim --model-dir $B --transformer /root/new/fasth3-trim-8step-nvfp4/diffusion_models/fastvideo_fasth3_trim_8step_nvfp4.safetensors & wait; }
stage h3-8step transformer; stage fasth3-omni-8step-v1 transformer_ref; stage longlive-h3 transformer; stage fasth3-trim-8step transformer
{ t32 fasth3-v2 --variant fasth3-v2 --model-dir /w/h3-8step & t32 fasth3-omni --variant fasth3-omni --model-dir $B --variant-dir /w/fasth3-omni-8step-v1 & t32 longlive-h3 --variant longlive-h3 --model-dir $B --variant-dir /w/longlive-h3 & wait; }
t32 fasth3-trim-bf16 --variant fasth3-trim-bf16 --model-dir $B --variant-dir /w/fasth3-trim-8step
echo "== F32 against F16 (the same rows, rounded) ($(date -u +%T))"
for f in /root/tables32/*.adaln.safetensors; do n=$(basename $f); echo "-- ${n%.adaln.safetensors}: $(tmeta $f | cut -c1-140); vs F16: $(tcmp $f /root/tables/$n)"; done
(cd /root/tables32 && sha256sum *.adaln.safetensors > sha256.txt && cat sha256.txt && ls -la | tail -n +4)
kill $PROG
