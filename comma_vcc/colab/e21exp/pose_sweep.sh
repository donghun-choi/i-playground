#!/usr/bin/env bash
# pose knob 간격 실험 (Colab VM): "TZMUL KMUL" 마다 재피팅 2라운드. 결과 /content/e21/pk_<tz>_<k>/
set -uo pipefail
cd /content/e21
for cfg in "2 2" "1 2" "2 1" "3 3"; do
  set -- $cfg
  TZMUL=$1 KMUL=$2 /content/challenge/.venv/bin/python pose_knobs.py /content/e21/base /content/challenge /content/e21/maps.u8 \
    /content/e21/archive.zip "/content/e21/pk_$1_$2" 2 > "pk_$1_$2.out" 2>&1
done
echo POSE_SWEEP_DONE
