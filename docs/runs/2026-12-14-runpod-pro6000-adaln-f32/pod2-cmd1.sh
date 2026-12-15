set -u
# h3-rs 1e859f1 (AdaLN rows as one-row GEMMs, batch-independent). Pod 2 of the round: pod 1 ran 8 tables
# and the encoder at once and the container's memory limit killed four of them. Here: the encoder alone,
# then at most 3 tables at a time (the clips beside them), each uploaded when made, failures retried alone.
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
fin() { kill $PROG; terminate; exit 0; }
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
apt-get install -y -qq python3 python3-numpy >/dev/null 2>&1 && echo "numpy ok"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
echo "cgroup memory.max $(cat /sys/fs/cgroup/memory.max 2>/dev/null) ; $(free -g | awk '/Mem:/{print "free -g total "$2" available "$7}') ; $(nproc) cores"
echo "== h3 check --backend cuda ($(date -u +%T))"
/w/h3-bin check --backend cuda > /root/res/check.log 2>&1; echo "check exit $?"
grep -E "^(cuda|adaln)|checks pass|FAIL" /root/res/check.log
up /root/res/check.log @PUT:res/check-pod2.log@
grep -q "checks pass" /root/res/check.log || { echo "check failed: stopping"; fin; }
export H3_CUDA_LT_NTH=0
mkdir -p /root/tables32 /root/pikaplug
ln -sfn /w/pika-h3-flex/fl2va /root/pikaplug/fl2va; ln -sfn /w/pika-h3-flex/ref2va /root/pikaplug/ref2va; ln -sfn /workspace/h3-rs/plug4/generator_lora.safetensors /root/pikaplug/generator_lora.safetensors
declare -A U
U[h3]=@PUT:tables32/h3.adaln.safetensors@
U[h3-ref]=@PUT:tables32/h3-ref.adaln.safetensors@
U[h3-25step]=@PUT:tables32/h3-25step.adaln.safetensors@
U[h3-plug4]=@PUT:tables32/h3-plug4.adaln.safetensors@
U[h3-plug4-ref]=@PUT:tables32/h3-plug4-ref.adaln.safetensors@
U[h3-turbo4]=@PUT:tables32/h3-turbo4.adaln.safetensors@
U[h3-turbo8]=@PUT:tables32/h3-turbo8.adaln.safetensors@
U[h3-turbo4-ref]=@PUT:tables32/h3-turbo4-ref.adaln.safetensors@
U[h3-turbo8-ref]=@PUT:tables32/h3-turbo8-ref.adaln.safetensors@
U[h3-cfg]=@PUT:tables32/h3-cfg.adaln.safetensors@
U[fasth3-v1]=@PUT:tables32/fasth3-v1.adaln.safetensors@
U[pika-flex]=@PUT:tables32/pika-flex.adaln.safetensors@
U[pika-flex-ref]=@PUT:tables32/pika-flex-ref.adaln.safetensors@
U[pika-plug4]=@PUT:tables32/pika-plug4.adaln.safetensors@
U[pika-plug4-ref]=@PUT:tables32/pika-plug4-ref.adaln.safetensors@
U[fasth3-v2]=@PUT:tables32/fasth3-v2.adaln.safetensors@
U[fasth3-trim]=@PUT:tables32/fasth3-trim.adaln.safetensors@
U[fasth3-trim-bf16]=@PUT:tables32/fasth3-trim-bf16.adaln.safetensors@
U[fasth3-trim-fp8]=@PUT:tables32/fasth3-trim-fp8.adaln.safetensors@
U[fasth3-qad-v2]=@PUT:tables32/fasth3-qad-v2.adaln.safetensors@
U[fasth3-omni]=@PUT:tables32/fasth3-omni.adaln.safetensors@
U[fasth3-omni-fp8]=@PUT:tables32/fasth3-omni-fp8.adaln.safetensors@
U[fasth3-omni-nvfp4]=@PUT:tables32/fasth3-omni-nvfp4.adaln.safetensors@
U[longlive-h3]=@PUT:tables32/longlive-h3.adaln.safetensors@
t32() { local n=$1; shift; local f=/root/tables32/$n.adaln.safetensors T0=$(date +%s%3N)
  timeout 1800 /w/h3-bin adaln-tables --backend cuda --f32 "$@" --out $f > /root/res/t32-$n.log 2>&1; local rc=$?
  echo "t32 $n exit $rc $(( $(date +%s%3N) - T0 )) ms: $(grep -E 'timesteps|rror' /root/res/t32-$n.log | sed -E 's/\[[^]]*\]/[…]/' | tail -1)"
  [ $rc = 0 ] || { rm -f $f; return 1; }
  /w/h3-bin adaln-tables "$@" --out $f --check 2>&1 | grep -vE "^(contract|adapter):" | tail -1
  up $f "${U[$n]}" && echo "uploaded $n"; }
B=/w/h3-base; T="--model-dir $B --transformer $B/transformer"; R="--model-dir $B --transformer /w/h3-ref2va/transformer_ref --task ref2va"
TR4=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors | head -1)")
TR8=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors | head -1)")
TRIM=$(find -L /workspace/weights/fasth3-trim-8step-nvfp4.broken-2026-12-03 -name fastvideo_fasth3_trim_8step_nvfp4.safetensors | head -1)
declare -A A
A[h3-plug4]="--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $T"
A[h3-turbo8]="--variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v $T"
A[fasth3-qad-v2]="--variant fasth3-qad-v2 --model-dir $B --variant-dir /w/fasth3-qad-v2"
A[h3]="--variant h3 $T"; A[h3-ref]="--variant h3 $R"; A[h3-25step]="--variant h3 --steps 25 $T"
A[h3-plug4-ref]="--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $R"; A[h3-turbo4]="--variant h3-turbo4 --variant-dir /w/h3-turbo-fl2v $T"
A[h3-cfg]="--variant h3-cfg --variant-dir /w/longlive-plug/minimax-h3-cfg $T"
A[h3-turbo4-ref]="--variant h3-turbo4-ref --variant-dir $TR4 --model-dir $B --transformer /w/h3-ref2va/transformer_ref"
A[h3-turbo8-ref]="--variant h3-turbo8-ref --variant-dir $TR8 --model-dir $B --transformer /w/h3-ref2va/transformer_ref"
A[fasth3-v1]="--variant fasth3-v1 --adapter /w/FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors $T"
A[pika-flex]="--variant pika-flex --task fl2va --variant-dir /w/pika-h3-flex $T"; A[pika-flex-ref]="--variant pika-flex --variant-dir /w/pika-h3-flex $R"
A[pika-plug4]="--variant pika-plug4 --task fl2va --variant-dir /root/pikaplug $T"; A[pika-plug4-ref]="--variant pika-plug4 --variant-dir /root/pikaplug $R"
A[fasth3-trim]="--variant fasth3-trim --model-dir $B --transformer $TRIM"
A[fasth3-trim-fp8]="--variant fasth3-trim-fp8 --model-dir $B --variant-dir /w/fasth3-trim-8step-fp8"
A[fasth3-trim-bf16]="--variant fasth3-trim-bf16 --model-dir $B --variant-dir /w/fasth3-trim-8step"
A[fasth3-omni-fp8]="--variant fasth3-omni-fp8 --model-dir $B --variant-dir /w/fasth3-omni-fp8"
A[fasth3-omni-nvfp4]="--variant fasth3-omni-nvfp4 --model-dir $B --variant-dir /w/fasth3-omni-nvfp4-qad"
A[fasth3-v2]="--variant fasth3-v2 --model-dir /w/h3-8step"
A[fasth3-omni]="--variant fasth3-omni --model-dir $B --variant-dir /w/fasth3-omni-8step-v1"
A[longlive-h3]="--variant longlive-h3 --model-dir $B --variant-dir /w/longlive-h3"
# pool K NAME...: at most K tables at a time (in a subshell: its jobs are only the tables)
pool() { local k=$1; shift; ( for m in "$@"; do while [ $(jobs -rp | wc -l) -ge $k ]; do wait -n; done; t32 $m ${A[$m]} & done; wait ) ; }
echo "== encode alone ($(date -u +%T))"
/w/h3-bin encode --model-dir $B --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode.log 2>&1; echo "encode exit $?"; E=$(ls /root/g1/*.safetensors | head -1)
echo "== the verification tables ($(date -u +%T))"
pool 3 h3-plug4 h3-turbo8 fasth3-qad-v2
echo "== clips in the background, the other tables beside them, 3 at a time ($(date -u +%T))"
CA="--model-dir $B --tier 288p --frames 124 --embeds $E --seed 7 --backend cuda"; TAILN=2
( for v in "plug4|--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4|h3-plug4" "turbo8|--variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v|h3-turbo8" "qad|--variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2|fasth3-qad-v2"; do
  IFS='|' read -r m P t <<< "$v"
  clip $m-own /w/h3-bin generate $P $CA --out /root/res/$m-own.y4m
  clip $m-t32 /w/h3-bin generate $P $CA --tables /root/tables32/$t.adaln.safetensors --out /root/res/$m-t32.y4m
  same $m-own $m-t32; done > /root/res/clips.txt 2>&1 ) & CP=$!
pool 3 h3 h3-ref h3-25step h3-plug4-ref h3-turbo4 h3-cfg h3-turbo4-ref h3-turbo8-ref fasth3-v1 pika-flex pika-flex-ref pika-plug4 pika-plug4-ref \
  fasth3-trim fasth3-trim-fp8 fasth3-trim-bf16 fasth3-omni-fp8 fasth3-omni-nvfp4 fasth3-v2 fasth3-omni longlive-h3
echo "== waiting for the clips ($(date -u +%T))"; wait $CP; cat /root/res/clips.txt
echo "== retry any missing table alone ($(date -u +%T))"
for m in "${!A[@]}"; do [ -f /root/tables32/$m.adaln.safetensors ] || t32 $m ${A[$m]}; done
echo "cgroup memory.peak $(cat /sys/fs/cgroup/memory.peak 2>/dev/null)"
for m in plug4-own plug4-t32 turbo8-own turbo8-t32 qad-own qad-t32; do frames $m >/dev/null 2>&1; done
pack @PUT:res/f32-pod2.tgz@
ok=1; for m in plug4 turbo8 qad; do for e in y4m wav; do a=/root/res/$m-own.$e; b=/root/res/$m-t32.$e
  if [ -f $a ] && [ -f $b ]; then cmp -s $a $b || ok=0; elif [ $e = y4m ]; then ok=0; fi; done; done
cd /root/tables32 && sha256sum *.adaln.safetensors > sha256.txt && cat sha256.txt && ls -l *.safetensors | awk '{print $5, $9}'
n=$(ls *.adaln.safetensors | wc -l); echo "$n tables"; up sha256.txt @PUT:tables32/sha256.txt@
[ $ok = 1 ] || { echo "F32 tables do not reproduce the own-table clips: not published"; fin; }
[ "$n" = 24 ] || { echo "not 24 tables: not published"; fin; }
V=/workspace/weights/h3-rs/tables; D=20261214-h3-1e859f1-f32
if [ -e $V/$D ]; then echo "$V/$D exists, not touched"; else
  mkdir -p $V/.tmp-$D && cp /root/tables32/*.adaln.safetensors /root/tables32/sha256.txt $V/.tmp-$D/ && (cd $V/.tmp-$D && sha256sum -c --quiet sha256.txt) && {
    echo "h3-rs $(date -u +%F): h3 adaln-tables --f32 (h3-rs 1e859f1, rows batch-independent, H3_CUDA_LT_NTH=0), RTX PRO 6000 Server Edition; docs/runs/2026-12-14-runpod-pro6000-adaln-f32" > $V/.tmp-$D/.complete
    echo "h3-rs/tables/$D" > $V/.tmp-$D/.fv-source; mv $V/.tmp-$D $V/$D && echo "volume: $V/$D ($(ls $V/$D/*.safetensors | wc -l) tables, sha256 ok on the volume)"; } || echo "volume copy FAILED, left at $V/.tmp-$D"; fi
ls -la $V | tail -n +2; du -sh $V/$D
fin
