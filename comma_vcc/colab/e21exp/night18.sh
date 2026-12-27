#!/usr/bin/env bash
# 야간 18 (Colab VM, 하나씩): 렌더러 재학습 첫 시도 (renderer_grow.py).
# ① 진단: 1위 렌더러 그대로, 토큰 대신 원본 seg (ref) 를 그리면 불일치가 얼마인가 (토큰 손실이 오류 몫인가)
# ② 블록 하나 덧붙이기 (dilation 8, 처음 출력 = 1위), 기존 고정
# ③ 기존만 낮은 lr 다듬기 (예전 3e-5 는 나빠졌다 → 3e-6)
# ④ 블록 덧붙이기 + 기존 낮은 lr
# ⑤ ②–④ 중 점수 변화 (pose 빼고) 가 가장 좋은 것이 −0.0003 보다 좋으면: pose knob 재피팅 (carrier_tz2y 에서) → 공식 평가
cd /content/e21
PY=/content/challenge/.venv/bin/python
A="/content/e21/base /content/challenge"
grep -q PYTORCH_CUDA_ALLOC_CONF base/inflate.sh || \
  sed -i '0,/^set -euo pipefail$/s//set -euo pipefail\nexport PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"/' base/inflate.sh
[ -f ref.u8 ] || xz -dc ref.u8.xz > ref.u8
ADD= EPOCHS=0 $PY renderer_grow.py $A /content/e21/ref.u8 /content/e21/archive.zip rg_refdiag > rg_refdiag.out 2>&1
ADD=8 EPOCHS=8 LR_NEW=1e-3 $PY renderer_grow.py $A /content/e21/maps.u8 /content/e21/archive.zip rg_a8 > rg_a8.out 2>&1
ADD= EPOCHS=6 LR_OLD=3e-6 $PY renderer_grow.py $A /content/e21/maps.u8 /content/e21/archive.zip rg_old > rg_old.out 2>&1
ADD=8 EPOCHS=8 LR_NEW=1e-3 LR_OLD=3e-6 $PY renderer_grow.py $A /content/e21/maps.u8 /content/e21/archive.zip rg_a8o > rg_a8o.out 2>&1
$PY - > rg_pick.out 2>&1 <<'PY'
import json, os
best = None
for d in ('rg_a8', 'rg_old', 'rg_a8o'):
    f = f'{d}/grow.json'
    if not os.path.exists(f):
        print(d, '없음'); continue
    g = json.load(open(f))
    print(d, 'best_d_score', g.get('best_d_score'), 'bytes', g.get('best_bytes'))
    if g.get('best_d_score') is not None and (best is None or g['best_d_score'] < best[1]):
        best = (d, g['best_d_score'])
print('BEST', *(best or ('', 1)))
PY
B=$(awk '/^BEST/{print $2}' rg_pick.out); V=$(awk '/^BEST/{print $3}' rg_pick.out)
if [ -n "$B" ] && $PY -c "import sys; sys.exit(0 if float('$V') < -0.0003 else 1)"; then
  TZMUL=2 KMUL=1 EXACTALL=1 DELTAS=1,-1,2,-2 INITCAR=/content/e21/results/carrier_tz2y.bin \
    $PY pose_knobs.py $A /content/e21/maps.u8 /content/e21/$B/archive_best.zip /content/e21/pk_rg 2 > pk_rg.out 2>&1
  C=$(ls pk_rg/carrier_r2.bin pk_rg/carrier_r1.bin 2>/dev/null | head -1)
  [ -n "$C" ] && REND=/content/e21/$B/renderer_best.bin bash make_sub.sh rg /content/e21/$C /content/e21/results/tokens_m24lr22.tcm > sub_rg.out 2>&1
fi
echo NIGHT18_DONE > night18.done
