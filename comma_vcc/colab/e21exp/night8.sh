#!/usr/bin/env bash
# 야간 8 (Colab VM, 야간 7 끝난 뒤 하나씩): ① tz×1.5 넓은 재피팅 2라운드 ② tz×2 넓은 재피팅 (carrier_tz2x 에서 이어서, ±1·±2·±3) 2라운드
cd /content/e21
PY=/content/challenge/.venv/bin/python
while [ ! -f night7.done ]; do sleep 30; done
A="/content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip"
TZMUL=1.5 KMUL=1 EXACTALL=1 DELTAS=1,-1,2,-2 $PY pose_knobs.py $A /content/e21/pk_15x 2 > pk_15x.out 2>&1
TZMUL=2 KMUL=1 EXACTALL=1 DELTAS=1,-1,2,-2,3,-3 INITCAR=/content/e21/results/carrier_tz2x.bin \
  $PY pose_knobs.py $A /content/e21/pk_2y 2 > pk_2y.out 2>&1
echo NIGHT8_DONE > night8.done
