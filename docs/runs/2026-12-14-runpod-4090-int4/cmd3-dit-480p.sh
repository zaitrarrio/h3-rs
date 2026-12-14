set -u
. /root/common.sh
export H3_CUDA_LT_NTH=0
E=$(ls /root/e/bf16-stream/01-*.safetensors); E8=$(ls /root/e/int8-host/01-*.safetensors); E4=$(ls /root/e/int4-resident/01-*.safetensors)
G="--variant h3-plug4 --model-dir $M --variant-dir /w/h3-rs/plug4 --tier 480p --seed 7"
gen() { n=$1; shift; timed $n $B generate --backend cuda --out /root/res/$n.y4m $G "$@"; frames $n; }
gen d480-int4-stream --embeds $E --weights int4 --stream-blocks --ffn-chunk 4096
gen d480-int4 --embeds $E --weights int4 --ffn-chunk 4096
gen d480-int8-stream --embeds $E --weights int8 --stream-blocks --ffn-chunk 4096
gen d480-bf16-stream --embeds $E --stream-blocks --ffn-chunk 4096
same d480-int4-stream d480-int4
same d480-bf16-stream d480-int8-stream
same d480-bf16-stream d480-int4-stream
same d480-bf16-stream d480-int4
# embeddings from the int8 / int4 encoders, the same DiT (int4 streamed) and seed
gen d480-int4-stream-e8 --embeds $E8 --weights int4 --stream-blocks --ffn-chunk 4096
gen d480-int4-stream-e4 --embeds $E4 --weights int4 --stream-blocks --ffn-chunk 4096
same d480-int4-stream d480-int4-stream-e8
same d480-int4-stream d480-int4-stream-e4
pack @PUT:res/c3.tgz@
