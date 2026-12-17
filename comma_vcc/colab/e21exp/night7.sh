#!/usr/bin/env bash
# 야간 7 (Colab VM, 한 번에 하나씩): ① 문맥24 토큰 + 넓은 재피팅 carrier 합친 archive 공식 평가
# ② TCM 문맥 24 와 다른 후보 조합 600장 ③ 원래 격자 (tz×1) 넓은 재피팅
# 미리 results/ (tokens_m24.tcm, carrier_tz2x.bin) 를 /content/e21/results/ 에 올려 둔다.
cd /content/e21
PY=/content/challenge/.venv/bin/python
bash make_sub.sh m24tz2x /content/e21/results/carrier_tz2x.bin /content/e21/results/tokens_m24.tcm > sub_m24tz2x.out 2>&1
bash queue_run.sh q600c.txt > q600c.out 2>&1
TZMUL=1 KMUL=1 EXACTALL=1 DELTAS=1,-1,2,-2 \
  $PY pose_knobs.py /content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip /content/e21/pk_1x 2 > pk_1x.out 2>&1
echo NIGHT7_DONE > night7.done
