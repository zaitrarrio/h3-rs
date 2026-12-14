set -u
. /root/common.sh
curl -sf -o /root/cmp.py @GET:cmp.py@
cat > /root/prompts.txt <<'P'
A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.
A rainy neon-lit street in Tokyo at night, a woman in a yellow raincoat crosses under glowing signs while taxis hiss past on wet asphalt.
Close-up of an old fisherman mending a net on a wooden dock at sunset, gulls crying overhead and waves lapping against the pilings.
A chef in a busy restaurant kitchen flips vegetables in a flaming wok, steam and sizzling sounds filling the air as orders are called out.
P
# the quantized trees: time and size
TAILN=3 timed qe-int8 $B quantize-encoder --model-dir $M --encoder-weights int8
TAILN=3 timed qe-int4 $B quantize-encoder --model-dir $M --encoder-weights int4
du -sb $M/text_encoder $M/text_encoder_int8 $M/text_encoder_int4 | tee /root/res/sizes.txt
# encode the four prompts per format and placement
enc() { n=$1; shift; TAILN=8 timed enc-$n $B encode --backend cuda --model-dir $M --prompt-file /root/prompts.txt --out-dir /root/e/$n "$@"; }
enc bf16-stream --encoder stream
enc bf16-host --encoder host
enc int8-stream --encoder stream --encoder-weights int8
enc int8-host --encoder host --encoder-weights int8
enc int8-resident --encoder resident --encoder-weights int8
enc int4-stream --encoder stream --encoder-weights int4
enc int4-host --encoder host --encoder-weights int4
enc int4-resident --encoder resident --encoder-weights int4
# the bf16 encoder quantized at load (no tree) once per format, for the load time
mv $M/text_encoder_int4 $M/te4.tmp; TAILN=4 timed enc-int4-noTree $B encode --backend cuda --model-dir $M --prompt "$FOX" --out-dir /root/e/int4-notree --encoder resident --encoder-weights int4; mv $M/te4.tmp $M/text_encoder_int4
ls /root/e/*/
python3 /root/cmp.py /root/e bf16-stream | tee /root/res/embed-err.txt
pack @PUT:res/c2.tgz@
