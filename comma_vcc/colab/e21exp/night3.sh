#!/usr/bin/env bash
# 야간 3 (Colab VM): 메모리 부족으로 런타임이 죽지 않게 한 번에 하나씩.
# tz x2 재피팅 → 그 carrier 로 공식 평가 → 렌더러 텐서별 간격 민감도 → pose 간격 추가 실험
cd /content/e21
PY=/content/challenge/.venv/bin/python
pk() { TZMUL=$1 KMUL=$2 $PY pose_knobs.py /content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip "/content/e21/pk_$1_$2" 2 > "pk_$1_$2.out" 2>&1; }
pk 2 1
bash make_sub.sh tz2 /content/e21/pk_2_1/carrier_r2.bin > sub_tz2.out 2>&1
$PY renderer_steps.py /content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip /content/e21/rsteps 1.5,2 > rsteps.out 2>&1
pk 3 1; pk 4 1; pk 2 1.25
echo NIGHT3_DONE > night3.done
