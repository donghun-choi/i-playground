#!/usr/bin/env bash
# 야간 2 (Colab VM): 갈래 A = tz x2 재피팅 carrier 로 공식 평가, 갈래 B = pose 간격 추가 실험
cd /content/e21
( bash make_sub.sh tz2 /content/e21/pk_2_1/carrier_r2.bin > sub_tz2.out 2>&1 ) &
( for cfg in "3 1" "4 1" "2 1.25" "1.5 1"; do
    set -- $cfg
    TZMUL=$1 KMUL=$2 /content/challenge/.venv/bin/python pose_knobs.py /content/e21/base /content/challenge /content/e21/maps.u8 \
      /content/e21/archive.zip "/content/e21/pk_$1_$2" 2 > "pk_$1_$2.out" 2>&1
  done ) &
wait
echo NIGHT2_DONE > night2.done
