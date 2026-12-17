#!/usr/bin/env bash
# 야간 4 (Colab VM): 야간 3 이 끝나면 tz x2 knob 에서 출발해 근사 거르기 없이 (모든 쌍 정확 경로) 더 넓게 재피팅
cd /content/e21
PY=/content/challenge/.venv/bin/python
while [ ! -f night3.done ]; do sleep 20; done
TZMUL=2 KMUL=1 INIT=/content/e21/pk_2_1/knobs_r2.npy EXACTALL=1 DELTAS=1,-1,2,-2 \
  $PY pose_knobs.py /content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip /content/e21/pk_2x 3 > pk_2x.out 2>&1
echo NIGHT4_DONE > night4.done
