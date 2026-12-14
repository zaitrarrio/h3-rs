set -u
# Pods 2 and 3 (pod 1's cmd 6 hung on a bare `wait`, which also waited for the progress loop).
# h3-rs 13d5c81 (adaln-tables --f32). Verification first; the full F32 set only if F32 tables reproduce own-table clips.
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
fin() { kill $PROG; terminate; exit 0; }
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
apt-get install -y -qq python3-numpy >/dev/null 2>&1 && echo "numpy ok"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv,noheader
mkdir -p /root/res /root/tables32 /root/pikaplug /root/new
ln -sfn /w/pika-h3-flex/fl2va /root/pikaplug/fl2va; ln -sfn /w/pika-h3-flex/ref2va /root/pikaplug/ref2va; ln -sfn /workspace/h3-rs/plug4/generator_lora.safetensors /root/pikaplug/generator_lora.safetensors
curl -sfL -o /w/weights https://github.com/zaitrarrio/weights-rs/releases/download/v0.3.0/weights-x86_64-linux && chmod +x /w/weights && /w/weights --version
curl -sf -o /root/trim.plan @GET:trim-plan.txt@ && /w/weights plan /root/trim.plan -j 16 2>&1 | tail -1
t32() { n=$1; shift; f=/root/tables32/$n.adaln.safetensors; T0=$(date +%s%3N)
  timeout 1800 /w/h3-bin adaln-tables --backend cuda --f32 "$@" --out $f > /root/res/t32-$n.log 2>&1; rc=$?
  echo "t32 $n exit $rc $(( $(date +%s%3N) - T0 )) ms: $(grep -E 'timesteps|rror' /root/res/t32-$n.log | sed -E 's/\[[^]]*\]/[…]/' | tail -1)"
  /w/h3-bin adaln-tables "$@" --out $f --check 2>&1 | grep -vE "^(contract|adapter):" | tail -1; }
par() { local p=(); for c in "$@"; do eval "t32 $c" & p+=($!); done; wait "${p[@]}"; }
B=/w/h3-base; T="--model-dir $B --transformer $B/transformer"; R="--model-dir $B --transformer /w/h3-ref2va/transformer_ref --task ref2va"
F16=/workspace/weights/h3-rs/tables/20261214-h3-859226c
echo "== verification ($(date -u +%T))"
par "h3-plug4 --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $T" "h3-turbo8 --variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v $T" "fasth3-qad-v2 --variant fasth3-qad-v2 --model-dir $B --variant-dir /w/fasth3-qad-v2"
T0=$(date +%s); /w/h3-bin encode --model-dir $B --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode.log 2>&1; echo "encode exit $? $(( $(date +%s) - T0 )) s"
E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir $B --tier 288p --frames 124 --embeds $E --seed 7 --backend cuda"; TAILN=2
# (clip() sets a global n: the loop uses m; pod 2's first try lost its comparisons to that)
for v in "plug4|--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4|h3-plug4" "qad|--variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2|fasth3-qad-v2"; do
  IFS='|' read -r m P t <<< "$v"
  clip $m-own /w/h3-bin generate $P $A --out /root/res/$m-own.y4m
  clip $m-t32 /w/h3-bin generate $P $A --tables /root/tables32/$t.adaln.safetensors --out /root/res/$m-t32.y4m
  same $m-own $m-t32; done
for m in plug4-own plug4-t32 qad-own qad-t32; do frames $m >/dev/null 2>&1; done
pack @PUT:res/p2.tgz@
cmp -s /root/res/plug4-own.y4m /root/res/plug4-t32.y4m && cmp -s /root/res/qad-own.y4m /root/res/qad-t32.y4m || { echo "F32 tables do not reproduce the own-table clips: stopping"; fin; }
echo "== every other table in F32 ($(date -u +%T))"
TR4=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors | head -1)")
TR8=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors | head -1)")
par "h3 --variant h3 $T" "h3-ref --variant h3 $R" "h3-25step --variant h3 --steps 25 $T"
par "h3-plug4-ref --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $R" "h3-turbo4 --variant h3-turbo4 --variant-dir /w/h3-turbo-fl2v $T" "h3-cfg --variant h3-cfg --variant-dir /w/longlive-plug/minimax-h3-cfg $T"
par "h3-turbo4-ref --variant h3-turbo4-ref --variant-dir $TR4 --model-dir $B --transformer /w/h3-ref2va/transformer_ref" "h3-turbo8-ref --variant h3-turbo8-ref --variant-dir $TR8 --model-dir $B --transformer /w/h3-ref2va/transformer_ref" "fasth3-v1 --variant fasth3-v1 --adapter /w/FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors $T"
par "pika-flex --variant pika-flex --task fl2va --variant-dir /w/pika-h3-flex $T" "pika-flex-ref --variant pika-flex --variant-dir /w/pika-h3-flex $R" "pika-plug4 --variant pika-plug4 --task fl2va --variant-dir /root/pikaplug $T"
par "pika-plug4-ref --variant pika-plug4 --variant-dir /root/pikaplug $R" "fasth3-trim --variant fasth3-trim --model-dir $B --transformer /root/new/fasth3-trim-8step-nvfp4/diffusion_models/fastvideo_fasth3_trim_8step_nvfp4.safetensors" "fasth3-trim-fp8 --variant fasth3-trim-fp8 --model-dir $B --variant-dir /w/fasth3-trim-8step-fp8"
stage fasth3-omni-fp8 transformer_ref; stage fasth3-omni-nvfp4-qad transformer_ref; stage fasth3-trim-8step transformer
par "fasth3-omni-fp8 --variant fasth3-omni-fp8 --model-dir $B --variant-dir /w/fasth3-omni-fp8" "fasth3-omni-nvfp4 --variant fasth3-omni-nvfp4 --model-dir $B --variant-dir /w/fasth3-omni-nvfp4-qad" "fasth3-trim-bf16 --variant fasth3-trim-bf16 --model-dir $B --variant-dir /w/fasth3-trim-8step"
rm -rf /root/w/fasth3-omni-fp8 /root/w/fasth3-omni-nvfp4-qad /root/w/fasth3-trim-8step
stage h3-8step transformer; stage fasth3-omni-8step-v1 transformer_ref; stage longlive-h3 transformer
par "fasth3-v2 --variant fasth3-v2 --model-dir /w/h3-8step" "fasth3-omni --variant fasth3-omni --model-dir $B --variant-dir /w/fasth3-omni-8step-v1" "longlive-h3 --variant longlive-h3 --model-dir $B --variant-dir /w/longlive-h3"
echo "== F32 against the F16 set: the same rows, rounded ($(date -u +%T))"
for f in /root/tables32/*.adaln.safetensors; do n=$(basename $f); echo "-- ${n%.adaln.safetensors}: $(tmeta $f | cut -c1-150); vs F16 $(tcmp $f $F16/$n)"; done
cd /root/tables32 && sha256sum *.adaln.safetensors > sha256.txt && cat sha256.txt && ls -la | tail -n +4
n=$(ls *.adaln.safetensors | wc -l); echo "$n tables"
[ "$n" = 24 ] || { echo "not 24 tables: not published"; fin; }
up h3.adaln.safetensors @PUT:tables32/h3.adaln.safetensors@
up h3-ref.adaln.safetensors @PUT:tables32/h3-ref.adaln.safetensors@
up h3-25step.adaln.safetensors @PUT:tables32/h3-25step.adaln.safetensors@
up h3-plug4.adaln.safetensors @PUT:tables32/h3-plug4.adaln.safetensors@
up h3-plug4-ref.adaln.safetensors @PUT:tables32/h3-plug4-ref.adaln.safetensors@
up h3-turbo4.adaln.safetensors @PUT:tables32/h3-turbo4.adaln.safetensors@
up h3-turbo8.adaln.safetensors @PUT:tables32/h3-turbo8.adaln.safetensors@
up h3-turbo4-ref.adaln.safetensors @PUT:tables32/h3-turbo4-ref.adaln.safetensors@
up h3-turbo8-ref.adaln.safetensors @PUT:tables32/h3-turbo8-ref.adaln.safetensors@
up h3-cfg.adaln.safetensors @PUT:tables32/h3-cfg.adaln.safetensors@
up fasth3-v1.adaln.safetensors @PUT:tables32/fasth3-v1.adaln.safetensors@
up pika-flex.adaln.safetensors @PUT:tables32/pika-flex.adaln.safetensors@
up pika-flex-ref.adaln.safetensors @PUT:tables32/pika-flex-ref.adaln.safetensors@
up pika-plug4.adaln.safetensors @PUT:tables32/pika-plug4.adaln.safetensors@
up pika-plug4-ref.adaln.safetensors @PUT:tables32/pika-plug4-ref.adaln.safetensors@
up fasth3-v2.adaln.safetensors @PUT:tables32/fasth3-v2.adaln.safetensors@
up fasth3-trim.adaln.safetensors @PUT:tables32/fasth3-trim.adaln.safetensors@
up fasth3-trim-bf16.adaln.safetensors @PUT:tables32/fasth3-trim-bf16.adaln.safetensors@
up fasth3-trim-fp8.adaln.safetensors @PUT:tables32/fasth3-trim-fp8.adaln.safetensors@
up fasth3-qad-v2.adaln.safetensors @PUT:tables32/fasth3-qad-v2.adaln.safetensors@
up fasth3-omni.adaln.safetensors @PUT:tables32/fasth3-omni.adaln.safetensors@
up fasth3-omni-fp8.adaln.safetensors @PUT:tables32/fasth3-omni-fp8.adaln.safetensors@
up fasth3-omni-nvfp4.adaln.safetensors @PUT:tables32/fasth3-omni-nvfp4.adaln.safetensors@
up longlive-h3.adaln.safetensors @PUT:tables32/longlive-h3.adaln.safetensors@
up sha256.txt @PUT:tables32/sha256.txt@; echo uploaded
V=/workspace/weights/h3-rs/tables; D=20261214-h3-13d5c81-f32
if [ -e $V/$D ]; then echo "$V/$D exists, not touched"; else
  mkdir -p $V/.tmp-$D && cp /root/tables32/*.adaln.safetensors /root/tables32/sha256.txt $V/.tmp-$D/ && (cd $V/.tmp-$D && sha256sum -c --quiet sha256.txt) && {
    echo "h3-rs $(date -u +%F): h3 adaln-tables --f32 (h3-rs 13d5c81), RTX PRO 6000 Server Edition; docs/runs/2026-12-14-runpod-pro6000-adaln-tables" > $V/.tmp-$D/.complete
    echo "h3-rs/tables/$D" > $V/.tmp-$D/.fv-source; mv $V/.tmp-$D $V/$D && echo "volume: $V/$D ($(ls $V/$D/*.safetensors | wc -l) tables, sha256 ok on the volume)"; } || echo "volume copy FAILED, left at $V/.tmp-$D"; fi
ls -la $V; du -sh $V/$D; du -sh /workspace/weights 2>/dev/null | tail -1
fin
