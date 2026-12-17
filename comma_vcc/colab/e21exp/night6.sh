#!/usr/bin/env bash
# 야간 6 (Colab VM): TCM 문맥 켜기 후보를 600장으로 확인 (기준 96,928 B)
cd /content/e21
bash queue_run.sh q600b.txt > q600b.out 2>&1
echo NIGHT6_DONE > night6.done
