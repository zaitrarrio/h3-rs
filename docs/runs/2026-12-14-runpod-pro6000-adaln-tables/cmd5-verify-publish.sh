set -u
# progress: the output so far goes up every 30 s (the boot uploads it only at the end)
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
. /root/common.sh
echo "== verification clips ($(date -u +%T)): each variant computing its own tables, then with --tables"
T0=$(date +%s); /w/h3-bin encode --model-dir /w/h3-base --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode.log 2>&1; echo "encode exit $? $(( $(date +%s) - T0 )) s"
E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir /w/h3-base --tier 288p --frames 124 --embeds $E --seed 7 --backend cuda"
TAILN=6
P="--variant h3-plug4 --variant-dir /workspace/h3-rs/plug4"
clip plug4-own /w/h3-bin generate $P $A --out /root/res/plug4-own.y4m
clip plug4-tab /w/h3-bin generate $P $A --tables /root/tables/h3-plug4.adaln.safetensors --out /root/res/plug4-tab.y4m
clip plug4-old /w/h3-bin generate $P $A --tables /workspace/h3-rs/plug4/plug4.tables --out /root/res/plug4-old.y4m
same plug4-own plug4-tab; same plug4-tab plug4-old
P="--variant h3-turbo8 --variant-dir /w/h3-turbo-fl2v"
clip turbo8-own /w/h3-bin generate $P $A --out /root/res/turbo8-own.y4m
clip turbo8-tab /w/h3-bin generate $P $A --tables /root/tables/h3-turbo8.adaln.safetensors --out /root/res/turbo8-tab.y4m
same turbo8-own turbo8-tab
echo "-- turbo8 with h3-turbo4's table (must be refused: its adapter changes the modulation)"
/w/h3-bin generate $P $A --tables /root/tables/h3-turbo4.adaln.safetensors --out /root/res/x.y4m 2>&1 | grep -iE "error|computed" | head -2
P="--variant fasth3-qad-v2 --variant-dir /root/new/fasth3-qad-v2"
clip qad-own /w/h3-bin generate $P $A --out /root/res/qad-own.y4m
clip qad-tab /w/h3-bin generate $P $A --tables /root/tables/fasth3-qad-v2.adaln.safetensors --out /root/res/qad-tab.y4m
same qad-own qad-tab
for n in plug4-own plug4-tab turbo8-own turbo8-tab qad-own qad-tab; do frames $n >/dev/null 2>&1; done
pack @PUT:res/c5.tgz@
echo "== tables to the run bucket and to the volume ($(date -u +%T))"
cd /root/tables && sha256sum -c --quiet sha256.txt && echo "sha256.txt ok ($(wc -l < sha256.txt) tables)"
up /root/tables/h3.adaln.safetensors @PUT:tables/h3.adaln.safetensors@
up /root/tables/h3-ref.adaln.safetensors @PUT:tables/h3-ref.adaln.safetensors@
up /root/tables/h3-25step.adaln.safetensors @PUT:tables/h3-25step.adaln.safetensors@
up /root/tables/h3-plug4.adaln.safetensors @PUT:tables/h3-plug4.adaln.safetensors@
up /root/tables/h3-plug4-ref.adaln.safetensors @PUT:tables/h3-plug4-ref.adaln.safetensors@
up /root/tables/h3-turbo4.adaln.safetensors @PUT:tables/h3-turbo4.adaln.safetensors@
up /root/tables/h3-turbo8.adaln.safetensors @PUT:tables/h3-turbo8.adaln.safetensors@
up /root/tables/h3-turbo4-ref.adaln.safetensors @PUT:tables/h3-turbo4-ref.adaln.safetensors@
up /root/tables/h3-turbo8-ref.adaln.safetensors @PUT:tables/h3-turbo8-ref.adaln.safetensors@
up /root/tables/h3-cfg.adaln.safetensors @PUT:tables/h3-cfg.adaln.safetensors@
up /root/tables/fasth3-v1.adaln.safetensors @PUT:tables/fasth3-v1.adaln.safetensors@
up /root/tables/pika-flex.adaln.safetensors @PUT:tables/pika-flex.adaln.safetensors@
up /root/tables/pika-flex-ref.adaln.safetensors @PUT:tables/pika-flex-ref.adaln.safetensors@
up /root/tables/pika-plug4.adaln.safetensors @PUT:tables/pika-plug4.adaln.safetensors@
up /root/tables/pika-plug4-ref.adaln.safetensors @PUT:tables/pika-plug4-ref.adaln.safetensors@
up /root/tables/fasth3-v2.adaln.safetensors @PUT:tables/fasth3-v2.adaln.safetensors@
up /root/tables/fasth3-trim.adaln.safetensors @PUT:tables/fasth3-trim.adaln.safetensors@
up /root/tables/fasth3-trim-bf16.adaln.safetensors @PUT:tables/fasth3-trim-bf16.adaln.safetensors@
up /root/tables/fasth3-trim-fp8.adaln.safetensors @PUT:tables/fasth3-trim-fp8.adaln.safetensors@
up /root/tables/fasth3-qad-v2.adaln.safetensors @PUT:tables/fasth3-qad-v2.adaln.safetensors@
up /root/tables/fasth3-omni.adaln.safetensors @PUT:tables/fasth3-omni.adaln.safetensors@
up /root/tables/fasth3-omni-fp8.adaln.safetensors @PUT:tables/fasth3-omni-fp8.adaln.safetensors@
up /root/tables/fasth3-omni-nvfp4.adaln.safetensors @PUT:tables/fasth3-omni-nvfp4.adaln.safetensors@
up /root/tables/longlive-h3.adaln.safetensors @PUT:tables/longlive-h3.adaln.safetensors@
up /root/tables/sha256.txt @PUT:tables/sha256.txt@; echo "uploaded"
V=/workspace/weights/h3-rs/tables; D=20261214-h3-859226c; mkdir -p $V
if [ -e $V/$D ]; then echo "$V/$D exists, not touched"; else
  mkdir -p $V/.tmp-$D && cp /root/tables/*.adaln.safetensors /root/tables/sha256.txt $V/.tmp-$D/ && (cd $V/.tmp-$D && sha256sum -c --quiet sha256.txt) && {
    echo "h3-rs $(date -u +%F): h3 adaln-tables (h3-rs main 859226c + --check), RTX PRO 6000 Server Edition; docs/runs/2026-12-14-runpod-pro6000-adaln-tables" > $V/.tmp-$D/.complete
    echo "h3-rs/tables/$D" > $V/.tmp-$D/.fv-source; mv $V/.tmp-$D $V/$D && echo "volume: $V/$D ($(ls $V/$D/*.safetensors | wc -l) tables, sha256 ok on the volume)"; } || echo "volume copy FAILED, left at $V/.tmp-$D"; fi
# longlive-studio's catalog reads these two at the flat path (the 20261210 files it pins by SHA-256)
for n in fasth3-omni longlive-h3; do f=$V/$n.adaln.safetensors; [ -e $f ] && { echo "$f exists"; continue; }
  cp /root/old/$n.adaln.safetensors $V/.tmp-$n && echo "$(sha256sum < $V/.tmp-$n | cut -c1-64)" && mv $V/.tmp-$n $f && echo "flat $f"; done
ls -la $V $V/$D | head -40
tail -6 /root/volcopy.log; tail -1 /root/omni-v1.log; du -sh /workspace; df -h / | tail -1
kill $PROG
