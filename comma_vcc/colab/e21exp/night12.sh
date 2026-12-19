#!/usr/bin/env bash
# 야간 12 (Colab VM): ① 문맥24+lr=22 토큰 (96,808 B) + carrier_tz2y 공식 평가 ② lr=24·26 (문맥 24 위, 600장)
cd /content/e21
bash make_sub.sh m24lr22 /content/e21/results/carrier_tz2y.bin /content/e21/var/c600_m24_lr22/out.tcm > sub_m24lr22.out 2>&1
bash queue_run.sh q600f.txt > q600f.out 2>&1
echo NIGHT12_DONE > night12.done
