set -u
. /root/common.sh
cd /root/res/rt
p() { echo "$1 vs $2: $(ffmpeg -i $1.y4m -i $2.y4m -lavfi psnr -f null - 2>&1 | grep -o 'PSNR.*')"; }
p int8-convrot-26l dense-fasth3-trim-8step-vae-26l
p nvfp4-36l released
p nvfp4-8l nvfp4-36l
p nvfp4-8l released
p fast released
p taeh3 released
cd /root
until grep -q "publish exit" /root/res/publish.log; do sleep 15; done
sed -E "s#https?://[^ '\"]*#<url>#g" /root/res/publish.log | grep -E "PUT|exists|exit|done"
pack @PUT:res/c7.tgz@
