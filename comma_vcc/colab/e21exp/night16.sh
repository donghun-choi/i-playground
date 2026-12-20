#!/usr/bin/env bash
# 야간 16 (Colab VM, 하나씩): 토큰 맵 손실 부호화 (율-왜곡) 첫 시도.
# ① 기준 (문맥24+lr=22) 인코드를 다시 돌리며 픽셀별 부호 길이·CNN argmax 저장 (D:1). 바이트는 96,808 그대로여야 한다
# ② rd_flips.py: 비싼 픽셀을 바꾼 토큰 맵 6개 (cnn τ=8·10·12·16, sp τ=10·14)
# ③ 각각 600장 인코드 (q600i.txt) → 바이트
# ④ 예상 점수 (바꾼 픽셀 = seg 불일치 픽셀로 가정) 가 가장 좋은 것 하나를 공식 평가 → 가정 확인
cd /content/e21
PY=/content/challenge/.venv/bin/python
grep -q PYTORCH_CUDA_ALLOC_CONF base/inflate.sh || \
  sed -i '0,/^set -euo pipefail$/s//set -euo pipefail\nexport PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"/' base/inflate.sh
bash run_variant.sh c600_l22_dump M:24 P:lr=22 D:1 > dump.out 2>&1
cat var/c600_l22_dump/result.json >> dump.out
ls -l var/c600_l22_dump/bits.i16 var/c600_l22_dump/amax.u8 >> dump.out 2>&1
$PY rd_flips.py maps.u8 var/c600_l22_dump/bits.i16 var/c600_l22_dump/amax.u8 rd > rd_stats.out 2>&1
bash queue_run.sh q600i.txt > q600i.out 2>&1
$PY - > rd_pick.out 2>&1 <<'PY'
import json, os
st = json.load(open('rd/rd_stats.json'))['variants']
base = 96808
best = None
for name, v in st.items():
    r = f'var/c600_rd_{name}/result.json'
    if not os.path.exists(r):
        continue
    b = json.load(open(r))['bytes']
    est = v['seg_cost'] - (base - b) * 25 / 37545489
    print(name, 'flips', v['flips'], 'bytes', b, 'saved', base - b, 'est', round(est, 6))
    if best is None or est < best[1]:
        best = (name, est)
print('BEST', best[0], best[1])
PY
B=$(awk '/^BEST/{print $2}' rd_pick.out)
if [ -n "$B" ]; then
  bash make_sub.sh rd_$B /content/e21/results/carrier_tz2y.bin /content/e21/var/c600_rd_$B/out.tcm /content/e21/rd/maps_$B.u8   # (실행 때는 상대 경로였어서 실패 — 고침) > sub_rd.out 2>&1
fi
echo NIGHT16_DONE > night16.done
