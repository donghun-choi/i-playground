#!/usr/bin/env bash
# 야간 11 (Colab VM): 문맥 24 위에서 TCM 수치 파라미터 하나씩 (600장). c600_m24_re 는 같은 설정 재실행 (크기 재현성 확인)
cd /content/e21
bash queue_run.sh q600e.txt > q600e.out 2>&1
echo NIGHT11_DONE > night11.done
