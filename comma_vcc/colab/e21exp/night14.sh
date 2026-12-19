#!/usr/bin/env bash
# 야간 14 (Colab VM): lr=21·23 (문맥 24 위, 600장). lr=22 가 96,808 B 로 최선, 20·24 는 손해
cd /content/e21
bash queue_run.sh q600g.txt > q600g.out 2>&1
echo NIGHT14_DONE > night14.done
