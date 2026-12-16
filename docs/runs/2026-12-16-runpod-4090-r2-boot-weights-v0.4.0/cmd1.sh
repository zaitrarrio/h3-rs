echo "== gpu"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc; free -g | awk '/Mem/{print $2" GB RAM"}'
echo "== weights CLI"; /w/weights --version
echo "== boot fetch lines"; grep -E "weights CLI|R2:|FAILED|moved of|tail splits|slow GETs|weights .* in [0-9]+s" /root/boot.log | sed -E "s#https?://[^ '\"]*#<url>#g" | tail -20
echo "== sha256"; cd /w/fasth3-qad-v2 && head -3 sha256.txt | cut -c1-120; T=$(date +%s); sha256sum -c sha256.txt; echo "sha256 rc=$? in $(( $(date +%s) - T ))s"
echo "== sizes"; du -sh /w/fasth3-qad-v2; ls /w/fasth3-qad-v2
echo "== h3"; /w/h3-bin --version
