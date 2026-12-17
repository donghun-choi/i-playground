#!/usr/bin/env bash
# 야간 1 (Colab VM): 갈래 A = pose 간격 실험 → 600장 TCM 조합, 갈래 B = 남은 TCM 파라미터 (200장)
cd /content/e21
( bash pose_sweep.sh > pose_sweep.out 2>&1
  printf '%s\n' "c600_lr220 P:lr2=20" "c600_lr220_m10 P:lr2=20 M:10" > q600.txt
  bash queue_run.sh q600.txt > q600.out 2>&1 ) &
( sleep 10; FRAMES=200 bash queue_run.sh qrest.txt > qrest.out 2>&1 ) &
wait
echo NIGHT1_DONE > night1.done
