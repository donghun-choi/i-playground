#!/usr/bin/env bash
# 야간 10 (Colab VM, 하나씩): ① 문맥24 토큰 + carrier_tz2y 공식 평가 ② carrier_tz2y 에서 knob 을 0 쪽으로 당겨 바이트 줄이기
#   (쌍 pose 손해 한도 t 를 늘려 가며 누적, 한도마다 carrier·점수 기록, 최선은 pk_z/carrier_zbest.bin)
cd /content/e21
PY=/content/challenge/.venv/bin/python
A="/content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip"
bash make_sub.sh m24tz2y /content/e21/results/carrier_tz2y.bin /content/e21/results/tokens_m24.tcm > sub_m24tz2y.out 2>&1
TZMUL=2 KMUL=1 INITCAR=/content/e21/results/carrier_tz2y.bin ZEROT=2e-9,5e-9,1e-8,2e-8,4e-8,8e-8 \
  $PY pose_knobs.py $A /content/e21/pk_z 0 > pk_z.out 2>&1
echo NIGHT10_DONE > night10.done
