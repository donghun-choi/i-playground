#!/usr/bin/env bash
# 로컬: 8분마다 VM 의 작은 결과 파일들을 묶어 받아 온다 (런타임 유휴 종료 방지 겸). DONEFILE 이 생기면 멈춘다.
S=/tmp/claude-0/s/670686015110/scratchpad; export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring; C=$S/colabcli/bin/colab
DONEFILE=$1; JOB=${JOB:-night3}; mkdir -p $S/work/fetch
while true; do
  out=$(printf '%s\n' 'import subprocess, os' \
    'subprocess.run("cd /content/e21 && tar czf /content/out.tgz --ignore-failed-read $(ls -d *.out pk_*/*.json pk_*/carrier_r*.bin rg_*/grow.json sub_*/report.txt sub_*/seconds.txt sub_*/evaluate.log rsteps/*.json setup.log 2>/dev/null)", shell=True)' \
    'L="/content/e21/setup.log"' \
    "if os.path.exists(L) and 'setup OK' in open(L).read() and not os.path.exists('/content/e21/$JOB.out'): subprocess.Popen('cd /content/e21 && bash $JOB.sh > $JOB.out 2>&1', shell=True, start_new_session=True); print('LAUNCHED')" \
    "print('DONE' if os.path.exists('/content/e21/$DONEFILE') else 'RUN')" | timeout 200 $C exec -s e21 --timeout 120 2>&1)
  if echo "$out" | grep -qi "lost\|not found\|No active"; then
    if timeout 60 $C sessions 2>&1 | grep -q "\[e21\]"; then echo "exec 오류지만 세션 있음 $(date +%T): $(echo "$out" | tail -1 | cut -c1-120)"; sleep 60; continue; fi
    echo "세션 없음 $(date +%T)"; exit 2; fi
  timeout 300 $C download -s e21 /content/out.tgz $S/work/fetch/out.tgz >/dev/null 2>&1 && (cd $S/work/fetch && tar xzf out.tgz) && echo "받음 $(date +%T)"
  echo "$out" | grep -q "^LAUNCHED" && echo "${JOB:-night3} 시작 $(date +%T)"
  echo "$out" | grep -q "^DONE" && { echo "끝 $(date +%T)"; exit 0; }
  sleep ${INTERVAL:-480}
done
