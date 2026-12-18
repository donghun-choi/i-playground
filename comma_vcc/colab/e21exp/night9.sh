#!/usr/bin/env bash
# 야간 9 (Colab VM, 야간 8 끝난 뒤): 문맥 24 위에 꺼진 문맥 하나 더 켜기 (16·26·30·45) / 켜진 문맥 하나 끄기 (9·22), 600장
cd /content/e21
while [ ! -f night8.done ]; do sleep 30; done
bash queue_run.sh q600d.txt > q600d.out 2>&1
echo NIGHT9_DONE > night9.done
