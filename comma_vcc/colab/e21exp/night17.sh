#!/usr/bin/env bash
# 야간 17 (Colab VM): seg 불일치가 어디서 나는지 (errmap.py) — 기준과 야간 16 의 rd 변형 비교.
# 질문: 바꾼 토큰 픽셀이 원래부터 렌더 오류였나? (그렇다면 그 픽셀은 seg 비용 없이 바꿀 수 있다)
cd /content/e21
CH=/content/challenge; PY=$CH/.venv/bin/python
# 야간 16 의 공식 평가는 make_sub.sh 에 상대 경로를 넘겨 실패했다 (make_sub 가 cd 한다) → 여기서 절대 경로로.
# 평가할 변형: sp10 (바꾼 픽셀 1,280, 아낀 1,449 B = 9.1 비트/픽셀, 손익분기 10.2 에 가장 가깝고 신호가 크다)
B=${B:-sp10}
# ① rd 변형 공식 평가 (inflated 남김) → errmap
bash make_sub.sh rd_$B /content/e21/results/carrier_tz2y.bin /content/e21/var/c600_rd_$B/out.tcm /content/e21/rd/maps_$B.u8 > sub_rd.out 2>&1
(cd $CH && $PY /content/e21/errmap.py submissions/e21_rd_$B /content/e21/rd/maps_$B.u8 /content/e21/err_rd) > err_rd.out 2>&1
# ② 기준 (문맥24+lr=22 토큰 + carrier_tz2y) 다시 평가하고 errmap
bash make_sub.sh base /content/e21/results/carrier_tz2y.bin /content/e21/results/tokens_m24lr22.tcm > sub_base.out 2>&1
(cd $CH && $PY /content/e21/errmap.py submissions/e21_base /content/e21/maps.u8 /content/e21/err_base) > err_base.out 2>&1
# ③ 겹침: 바꾼 픽셀 중 기준에서 이미 오류였던 것, rd 에서 오류인 것
$PY - "$B" > overlap.out 2>&1 <<'PY'
import sys, json, numpy as np
B = sys.argv[1]; H, W = 384, 512
r = lambda p: np.memmap(p, dtype=np.uint8, mode='r').reshape(-1, H, W)
tok, flip = r('maps.u8'), r(f'rd/maps_{B}.u8')
ref, cb = r('err_base/ref.u8'), r('err_base/comp.u8')
f = tok != flip
eb = ref != cb
out = {'variant': B, 'flips': int(f.sum()), 'flips_already_err_in_base': int((f & eb).sum()),
       'base_err': int(eb.sum())}
try:
    cr = r('err_rd/comp.u8'); er = ref != cr
    out.update({'rd_err': int(er.sum()), 'flips_err_in_rd': int((f & er).sum()),
                'nonflip_err_change': int((er & ~f).sum()) - int((eb & ~f).sum())})
except Exception as e:
    out['rd_err'] = repr(e)
print(json.dumps(out, indent=1))
PY
rm -rf $CH/submissions/e21_base/inflated $CH/submissions/e21_rd_*/inflated
echo NIGHT17_DONE > night17.done
