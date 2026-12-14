set -u
. /root/common.sh
pub() { r=$(curl -s -o /dev/null -w '%{http_code}' -X PUT --upload-file "$1" "$2"); echo "PUT $(basename $1) $(stat -c %s $1) -> $r"; }
grep -E "model-0000[12]-of-00004" /root/publish.sh | sed 's/ &$//' > /root/retry.sh
for i in 1 2 3; do T0=$(date +%s); . /root/retry.sh 2>&1 | tee /root/retry.log; echo "pass $i $(( $(date +%s) - T0 )) s"; grep -q -- "-> 500\|-> 000\|-> 4" /root/retry.log || break; done
