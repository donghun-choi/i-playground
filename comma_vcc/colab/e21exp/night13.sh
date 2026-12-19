#!/usr/bin/env bash
# 야간 13 (Colab VM): 문맥24+lr=22 토큰 공식 평가 재시도 (첫 시도는 렌더러 디더에서 CUDA OOM, 177 s)
cd /content/e21
bash make_sub.sh m24lr22b /content/e21/results/carrier_tz2y.bin /content/e21/var/c600_m24_lr22/out.tcm > sub_m24lr22b.out 2>&1
echo NIGHT13_DONE > night13.done
