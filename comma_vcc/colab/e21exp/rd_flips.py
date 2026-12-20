"""토큰 맵 손실 부호화 (율-왜곡) 후보 만들기.

1위 토큰 맵은 무손실이다. 부호 길이가 큰 픽셀 몇 개를 '예측하기 쉬운 값' 으로 바꾸면 바이트가 준다.
대가: 바꾼 픽셀 하나 = seg 불일치 픽셀 하나 (렌더러가 토큰 맵을 따른다고 가정)
  점수 + 100 / (600·384·512) = 8.48e-7,  바이트 하나 = 25 / 37,545,489 = 6.66e-7
  → 픽셀 하나를 바꿔서 10.2 비트 넘게 아껴야 이득.

입력 (run_variant.sh 의 D:1 로 만든 것):
  maps.u8   (N,384,512) uint8   원래 토큰 맵
  bits.i16  (N,384,512) int16   픽셀별 부호 길이 (Q4 비트, /16 = 비트)
  amax.u8   (N,384,512) uint8   온라인 CNN 의 가장 그럴듯한 클래스
출력: OUT/maps_<모드><τ>.u8, OUT/rd_stats.json

  python rd_flips.py maps.u8 bits.i16 amax.u8 OUT
모드:
  cnn τ : 부호 길이 > τ 비트이고 CNN argmax 가 다르면 argmax 로
  sp  τ : 부호 길이 > τ 비트이고 8-이웃 중 5개 이상이 같은 다른 클래스면 그 클래스로
"""
import json
import os
import sys

import numpy as np

H, W = 384, 512
PIX = 600 * H * W
SEG_PER_PIX = 100 / PIX
SCORE_PER_BYTE = 25 / 37_545_489
CNN_TAUS = (8, 10, 12, 16)
SP_TAUS = (10, 14)
HIST_TAUS = (2, 4, 6, 8, 10, 12, 16, 20, 30)


def neighbor_mode(m):
    """8-이웃에서 가장 많은 클래스와 그 수 (가장자리는 edge 패딩)."""
    p = np.pad(m, 1, mode='edge')
    cnt = np.zeros((5, H, W), np.uint8)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            nb = p[dy:dy + H, dx:dx + W]
            for c in range(5):
                cnt[c] += nb == c
    return cnt.argmax(0).astype(np.uint8), cnt.max(0)


def main(maps_path, bits_path, amax_path, out):
    os.makedirs(out, exist_ok=True)
    M = np.memmap(maps_path, dtype=np.uint8, mode='r').reshape(-1, H, W)
    B = np.memmap(bits_path, dtype=np.int16, mode='r').reshape(-1, H, W)
    A = np.memmap(amax_path, dtype=np.uint8, mode='r').reshape(-1, H, W)
    n = B.shape[0]
    assert A.shape[0] == n and M.shape[0] >= n, (M.shape, B.shape, A.shape)
    variants = [('cnn', t) for t in CNN_TAUS] + [('sp', t) for t in SP_TAUS]
    files = {v: open(f'{out}/maps_{v[0]}{v[1]}.u8', 'wb') for v in variants}
    flips = {v: 0 for v in variants}
    saved_bits_ub = {v: 0.0 for v in variants}      # 바꾼 픽셀이 원래 쓰던 비트 (아낄 수 있는 상한)
    hist = {t: [0, 0.0] for t in HIST_TAUS}          # 부호 길이 > t 인 픽셀 수, 그 비트 합
    total_bits = 0.0
    for k in range(n):
        m = np.array(M[k])
        b = B[k].astype(np.float64) / 16
        a = np.array(A[k])
        total_bits += b.sum()
        for t in HIST_TAUS:
            s = b > t
            hist[t][0] += int(s.sum())
            hist[t][1] += float(b[s].sum())
        mode, mcnt = neighbor_mode(m)
        for v in variants:
            kind, t = v
            if kind == 'cnn':
                sel = (b > t) & (a != m)
                new = np.where(sel, a, m)
            else:
                sel = (b > t) & (mode != m) & (mcnt >= 5)
                new = np.where(sel, mode, m)
            flips[v] += int(sel.sum())
            saved_bits_ub[v] += float(b[sel].sum())
            new.astype(np.uint8).tofile(files[v])
    for f in files.values():
        f.close()
    stats = {'frames': n, 'total_bytes_from_bits': round(total_bits / 8, 1),
             'hist': {str(t): {'pixels': c, 'bits': round(s, 1),
                               'score_ub': round(c * SEG_PER_PIX - s / 8 * SCORE_PER_BYTE, 6)}
                      for t, (c, s) in hist.items()},
             'variants': {}}
    for v in variants:
        name = f'{v[0]}{v[1]}'
        stats['variants'][name] = {
            'file': f'{out}/maps_{name}.u8', 'flips': flips[v], 'seg_cost': round(flips[v] * SEG_PER_PIX, 6),
            'saved_bytes_ub': round(saved_bits_ub[v] / 8, 1),
            'score_ub': round(flips[v] * SEG_PER_PIX - saved_bits_ub[v] / 8 * SCORE_PER_BYTE, 6)}
    json.dump(stats, open(f'{out}/rd_stats.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:5])
