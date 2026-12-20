#!/usr/bin/env bash
# 로컬: Colab T4 세션 하나를 만들고 실험 파일을 올린 뒤 VM 준비를 백그라운드로 시작한다.  bash clsetup.sh NAME
set -uo pipefail
S=/tmp/claude-0/s/670686015110/scratchpad; export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring; C=$S/colabcli/bin/colab
X=/home/user/i-playground/comma_vcc/colab/e21exp; N=$1
$C sessions 2>&1 | grep -q "^\[$N\]" || timeout 900 $C new --gpu T4 -s $N 2>&1 | tail -1
echo '!mkdir -p /content/e21/results' | $C exec -s $N --timeout 60 >/dev/null 2>&1
for f in $S/work/maps.u8.xz $S/dl158/archive.zip $X/*.sh $X/*.py $X/q*.txt $X/results/*; do $C upload -s $N $f /content/e21/$( [ "$(basename $(dirname $f))" = results ] && echo results/)$(basename $f) >/dev/null 2>&1 || echo "upload 실패 $f"; done
printf '%s\n' 'import subprocess' 'subprocess.Popen("cd /content/e21 && bash remote_setup.sh > setup.log 2>&1", shell=True, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)' 'print("setup launched")' | $C exec -s $N --timeout 60 2>&1 | tail -1
