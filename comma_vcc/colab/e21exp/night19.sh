#!/usr/bin/env bash
# 야간 19 (Colab VM, 야간 18 다음): 렌더러 학습이 왜 정확한 평가에서 나빠지나.
# 야간 18: 블록 덧붙이기 학습 손실은 줄었는데 정확한 경로 불일치는 14,010 → 14,986 px 로 늘었다.
# ① 1위 렌더러: 정확한 경로 (디더 → uint8 → 축소) vs 학습 경로 (렌더 출력 그대로) 불일치
# ② 블록 덧붙이기 4에폭, 두 경로 같이 — 학습 경로에서는 줄고 정확한 경로에서만 느나?
# ③ 교차 엔트로피 손실, ④ 날카로운 τ (0.02→0.005) — 손실 모양 문제인지
cd /content/e21
PY=/content/challenge/.venv/bin/python
A="/content/e21/base /content/challenge /content/e21/maps.u8 /content/e21/archive.zip"
ADD= EPOCHS=0 DIRECT=1 $PY renderer_grow.py $A rg_pathdiag > rg_pathdiag.out 2>&1
ADD=8 EPOCHS=4 DIRECT=1 LR_NEW=1e-3 $PY renderer_grow.py $A rg_a8d > rg_a8d.out 2>&1
ADD=8 EPOCHS=6 DIRECT=1 LR_NEW=3e-4 LOSS=ce $PY renderer_grow.py $A rg_a8ce > rg_a8ce.out 2>&1
ADD=8 EPOCHS=6 DIRECT=1 LR_NEW=3e-4 TAU=0.02,0.005 $PY renderer_grow.py $A rg_a8t > rg_a8t.out 2>&1
echo NIGHT19_DONE > night19.done
