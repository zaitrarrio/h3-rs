set -u
. /root/common.sh
# the int4 tree read straight into its packed form (the branch's second commit)
curl -sf -o /w/h3-bin2 @GET:h3-bin2@ && chmod +x /w/h3-bin2 && echo "binary 2 ok"
enc() { n=$1; shift; TAILN=8 timed enc-$n /w/h3-bin2 encode --backend cuda --model-dir $M --prompt-file /root/prompts.txt --out-dir /root/e/$n "$@"; }
enc int4b-stream --encoder stream --encoder-weights int4
enc int4b-host --encoder host --encoder-weights int4
enc int4b-resident --encoder resident --encoder-weights int4
for g in int4b-stream int4b-host int4b-resident; do for f in /root/e/int4-resident/0*.safetensors; do cmp -s $f /root/e/$g/$(basename $f) && echo "$g $(basename $f) == int4-resident" || echo "$g $(basename $f) DIFFERS"; done; done
python3 /root/cmp.py /root/e bf16-stream | tee /root/res/embed-err.txt
pack @PUT:res/c4.tgz@
