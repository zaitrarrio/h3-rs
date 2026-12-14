set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh; mkdir -p /root/res
curl -sf -o /root/plan.txt @GET:plan5.txt@ && echo "plan $(wc -l < /root/plan.txt) files"
curl -sf -o /root/catalog-volume.txt @GET:catalog-volume.txt@
nohup setsid bash -c 'T0=$(date +%s); /w/weights plan /root/plan.txt -j 32 --progress 60 > /root/fetch.log 2>&1; echo "fetch exit $? $(( $(date +%s) - T0 ))s" >> /root/fetch.log' >/dev/null 2>&1 &
# The boot staged all of h3-base; the parts no table reads leave the container disk (copies, not the volume).
rm -rf /root/w/h3-base/text_encoder_fp8 /root/w/h3-base/transformer_prequant_4step-vsa_mxfp8 /root/w/h3-base/transformer_prequant_sol-h3_mxfp8
ls -la /w/ | grep -E "h3-base|h3-ref2va"; tail -3 /root/boot.log | cut -c1-200; df -h / | tail -1
echo "== inputs"; ls -la /w/h3-ref2va/ /w/h3-ref2va/Minimax-h3-Turbo /w/h3-turbo-fl2v/ /w/longlive-plug/minimax-h3-cfg/ /w/pika-h3-flex /w/pika-h3-flex/fl2va /w/fasth3-v1-bf16 2>&1 | grep -vE "fv-source$" | cut -c30-
for d in fasth3-trim-8step-nvfp4 fasth3-trim-8step-nvfp4.broken-2026-12-03 fasth3-trim-8step-nvfp4-comfy fasth3-v1-bf16; do echo "-- $d"; find /workspace/weights/$d -maxdepth 3 -printf "%s %P\n" | head; cat /workspace/weights/$d/.fv-source 2>/dev/null | head -3; done
echo "== old tables"; for f in /workspace/h3-rs/tables/*.tables /workspace/h3-rs/plug4/*.tables; do echo "$(stat -c %s $f) ${f#/workspace/} $(tmeta $f)"; done
echo "== catalog volume paths (longlive-studio)"; while read p z; do s=$(stat -c %s "/workspace/$p" 2>/dev/null || echo missing); [ "$s" = "$z" ] && echo "ok" || echo "BAD $p have=$s want=$z"; done < /root/catalog-volume.txt | sort | uniq -c
TR4=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors | head -1)")
TR8=$(dirname "$(find -L /w/h3-ref2va/ -name minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors | head -1)")
echo "turbo ref dirs: $TR4 $TR8"
mkdir -p /root/pikaplug; ln -sfn /w/pika-h3-flex/fl2va /root/pikaplug/fl2va; ln -sfn /w/pika-h3-flex/ref2va /root/pikaplug/ref2va; ln -sfn /workspace/h3-rs/plug4/generator_lora.safetensors /root/pikaplug/generator_lora.safetensors
B=/w/h3-base; T="--model-dir $B --transformer $B/transformer"; R="--model-dir $B --transformer /w/h3-ref2va/transformer_ref --task ref2va"
echo "== tables on the base DiT ($(date -u +%T))"
tab h3 --variant h3 $T
tab h3-ref --variant h3 $R
tab h3-25step --variant h3 --steps 25 $T
tab h3-plug4 --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $T
tab h3-plug4-ref --variant h3-plug4 --variant-dir /workspace/h3-rs/plug4 $R
tab h3-turbo4 --variant h3-turbo4 --variant-dir /w/h3-turbo-fl2v $T
tab h3-turbo8 --variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v $T
tab h3-turbo4-ref --variant h3-turbo4-ref --variant-dir $TR4 --model-dir $B --transformer /w/h3-ref2va/transformer_ref
tab h3-turbo8-ref --variant h3-turbo8-ref --variant-dir $TR8 --model-dir $B --transformer /w/h3-ref2va/transformer_ref
tab h3-cfg --variant h3-cfg --variant-dir /w/longlive-plug/minimax-h3-cfg $T
tab fasth3-v1 --variant fasth3-v1 --adapter /w/FastH3-4-step-Preview-v1-LoRA/vsa-datafree/adapter_model.safetensors $T
tab pika-flex --variant pika-flex --task fl2va --variant-dir /w/pika-h3-flex $T
tab pika-flex-ref --variant pika-flex --variant-dir /w/pika-h3-flex $R
tab pika-plug4 --variant pika-plug4 --task fl2va --variant-dir /root/pikaplug $T
tab pika-plug4-ref --variant pika-plug4 --variant-dir /root/pikaplug $R
ls -la /root/tables; tail -2 /root/fetch.log; df -h / | tail -1
