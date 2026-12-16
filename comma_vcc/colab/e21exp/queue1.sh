#!/usr/bin/env bash
# 변형 대기열 1: 학습 일정·학습률·배치·재생 창. 앞 작업 (기준선) 이 끝나면 차례로 돈다. Colab VM 에서 실행.
set -uo pipefail
cd /content/e21
while pgrep -f "run_variant.sh base" >/dev/null; do sleep 20; done
K='s/^WIN, BAND, CTX, BS, UNI, LAG = 16, 96, 32, 4, 0.25, 2$/WIN, BAND, CTX, BS, UNI, LAG = '
bash run_variant.sh sched30 's/^SCHED = .*/SCHED = (30, 15, 10)/'
bash run_variant.sh lr3 's/lr=2e-3/lr=3e-3/'
bash run_variant.sh lr15 's/lr=2e-3/lr=1.5e-3/'
bash run_variant.sh bs8 "${K}16, 96, 32, 8, 0.25, 2/"
bash run_variant.sh win32 "${K}32, 96, 32, 4, 0.25, 2/"
echo QUEUE1_DONE
