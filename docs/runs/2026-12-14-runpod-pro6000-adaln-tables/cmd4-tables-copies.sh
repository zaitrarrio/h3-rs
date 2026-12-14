set -u
# progress: the output so far goes up every 30 s (the boot uploads it only at the end)
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
apt-get install -y -qq python3-numpy >/dev/null 2>&1 && echo "numpy ok"
until grep -q "fetch exit" /root/fetch.log; do sleep 15; done; grep -vE "^\s*$" /root/fetch.log | tail -4
du -sh /root/new/*; df -h / | tail -1
NEW="fasth3-trim-8step-fp8:0a358bc0b5c38fd9f97f2fdcbe11c086df25b754 fasth3-qad-v2:a0dc05a76acdba7733c196b67b424889b6a2272b fasth3-omni-fp8:aa4da103b67bced87d08ae917fc92559eff9c818 fasth3-omni-nvfp4-qad:f01e6a23ac6066aa9eb622cf94b6259442e70ec2"
# Volume copies (background): temporary name, every file against the tree's sha256.txt READ BACK FROM THE VOLUME, markers, rename.
cat > /root/volcopy.sh <<'EOS'
for tr in $NEW; do t=${tr%%:*}; r=${tr#*:}; v=/workspace/weights/$t; tmp=/workspace/weights/.tmp-$t-20261214
  [ -e $v ] && { echo "$t: $v exists, not touched"; continue; }
  T0=$(date +%s); mkdir -p $tmp; (cd /root/new/$t && find . -type d -exec mkdir -p $tmp/{} \; && find . -type f -print0 | xargs -0 -P 8 -I{} cp {} $tmp/{})
  T1=$(date +%s); bad=$(cd $tmp && grep -v "^$" sha256.txt | xargs -P 16 -L 1 sh -c 'echo "$0  $1" | sha256sum -c --quiet - >/dev/null 2>&1 || echo "$1"' | wc -l)
  n=$(grep -c . $tmp/sha256.txt); T2=$(date +%s)
  if [ "$bad" = 0 ]; then echo "h3-rs $(date -u +%F): R2 fv-weights/weights/$t/$r/ (the Hub's $r), every file checked against sha256.txt on the volume" > $tmp/.complete; echo $r > $tmp/.fv-revision; echo "r2:fv-weights/weights/$t/$r" > $tmp/.fv-source
    mv $tmp $v && echo "$t: $(du -sb $v | cut -f1) bytes, copy $((T1-T0)) s, sha256 $n/$n ok $((T2-T1)) s, renamed to $v"
  else echo "$t: $bad of $n files FAILED sha256 on the volume; left at $tmp"; fi
done; echo "volcopy done"
EOS
NEW="$NEW" nohup setsid bash /root/volcopy.sh > /root/volcopy.log 2>&1 &
# FastH3 Omni V1 on the volume (outside FV_EU_VOLUME_TREES, uncompared): every file against the Hub's SHA-256 (fastvideo-rs weights-sha256.tsv).
curl -sf -o /root/omni-v1.sha256 @GET:omni-v1.sha256@
nohup setsid bash -c 'T0=$(date +%s); cd /workspace/weights/fasth3-omni-8step-v1 && xargs -P 14 -L 1 sh -c "echo \"\$0  \$1\" | sha256sum -c - 2>&1" < /root/omni-v1.sha256 > /root/omni-v1.log; echo "omni-v1 $(grep -c ": OK$" /root/omni-v1.log) OK of $(wc -l < /root/omni-v1.sha256) in $(( $(date +%s) - T0 ))s" >> /root/omni-v1.log' >/dev/null 2>&1 &
B=/w/h3-base
echo "== tables on the fetched trees ($(date -u +%T))"
tab fasth3-trim-fp8 --variant fasth3-trim-fp8 --model-dir $B --variant-dir /root/new/fasth3-trim-8step-fp8
tab fasth3-qad-v2 --variant fasth3-qad-v2 --model-dir $B --variant-dir /root/new/fasth3-qad-v2
tab fasth3-omni-fp8 --variant fasth3-omni-fp8 --model-dir $B --variant-dir /root/new/fasth3-omni-fp8
tab fasth3-omni-nvfp4 --variant fasth3-omni-nvfp4 --model-dir $B --variant-dir /root/new/fasth3-omni-nvfp4-qad
tab fasth3-trim --variant fasth3-trim --model-dir $B --transformer /root/new/fasth3-trim-8step-nvfp4/diffusion_models/fastvideo_fasth3_trim_8step_nvfp4.safetensors
tab fasth3-trim-bf16 --variant fasth3-trim-bf16 --model-dir $B --variant-dir /w/fasth3-trim-8step
echo "== tables on staged volume trees"
stage h3-8step transformer; tab fasth3-v2 --variant fasth3-v2 --model-dir /w/h3-8step; rm -rf /root/w/h3-8step; ln -sfn /workspace/weights/h3-8step /w/h3-8step
stage fasth3-omni-8step-v1 transformer_ref; tab fasth3-omni --variant fasth3-omni --model-dir $B --variant-dir /w/fasth3-omni-8step-v1; rm -rf /root/w/fasth3-omni-8step-v1; ln -sfn /workspace/weights/fasth3-omni-8step-v1 /w/fasth3-omni-8step-v1
stage longlive-h3 transformer; tab longlive-h3 --variant longlive-h3 --model-dir $B --variant-dir /w/longlive-h3; rm -rf /root/w/longlive-h3; ln -sfn /workspace/weights/longlive-h3 /w/longlive-h3
echo "== against the earlier tables ($(date -u +%T))"
curl -sf -o /root/old-r2.txt @GET:old-r2-tables.txt@ && mkdir -p /root/old && /w/weights plan /root/old-r2.txt -j 4 > /dev/null 2>&1; ls -la /root/old
for p in "h3 /workspace/h3-rs/tables/base.tables" "h3-25step /workspace/h3-rs/tables/base25.tables" "fasth3-v1 /workspace/h3-rs/tables/v1-vsa.tables" "fasth3-v1 /workspace/h3-rs/tables/v1.tables" \
  "fasth3-v2 /workspace/h3-rs/tables/v2.tables" "fasth3-omni /workspace/h3-rs/tables/omni.tables" "pika-flex /workspace/h3-rs/tables/pika.tables" "pika-flex-ref /workspace/h3-rs/tables/pika.tables" \
  "h3-plug4 /workspace/h3-rs/plug4/plug4.tables" "h3-plug4-ref /workspace/h3-rs/plug4/plug4-ref.tables" "fasth3-omni /root/old/fasth3-omni.adaln.safetensors" "longlive-h3 /root/old/longlive-h3.adaln.safetensors"; do
  set -- $p; echo "-- $1 vs ${2#/workspace/}: $(tmeta $2 | cut -c1-160)"; echo "   new: $(tmeta /root/tables/$1.adaln.safetensors | cut -c1-160)"
  echo "   payload sha256 new $(tsum /root/tables/$1.adaln.safetensors | cut -c1-16) old $(tsum $2 | cut -c1-16); $(tcmp /root/tables/$1.adaln.safetensors $2)"; done
echo "-- h3 vs h3-cfg: $(tcmp /root/tables/h3.adaln.safetensors /root/tables/h3-cfg.adaln.safetensors)"
echo "-- h3 vs h3-plug4: $(tcmp /root/tables/h3.adaln.safetensors /root/tables/h3-plug4.adaln.safetensors)"
echo "-- h3 vs h3-turbo8: $(tcmp /root/tables/h3.adaln.safetensors /root/tables/h3-turbo8.adaln.safetensors)"
echo "-- h3 vs pika-flex: $(tcmp /root/tables/h3.adaln.safetensors /root/tables/pika-flex.adaln.safetensors)"
echo "-- h3-ref vs pika-flex-ref: $(tcmp /root/tables/h3-ref.adaln.safetensors /root/tables/pika-flex-ref.adaln.safetensors)"
(cd /root/tables && sha256sum *.adaln.safetensors > sha256.txt && cat sha256.txt && ls -la)
cat /root/res/tab-*.log | grep -E "timesteps" | sed -E 's/\[[^]]*\]/[…]/' > /root/res/tab-summary.txt
tail -3 /root/volcopy.log; tail -1 /root/omni-v1.log; df -h / /workspace | cat
kill $PROG
