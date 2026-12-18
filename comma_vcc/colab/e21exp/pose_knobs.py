"""1위 (PR #158) pose knob (쌍마다 9개 정수) 를 평가 경로로 다시 맞춘다 (Colab T4).

짝수 프레임 i = dither(slave(홀수 프레임 i 축소, 토큰 i, knob i)) 라서 knob i 는 쌍 i 의 pose 에만 영향을 준다.
  1. 홀수 프레임 (1위 렌더 경로, 8장씩) 과 GT pose (공식 평가와 같은 Dali 로더) 를 한 번 계산
  2. knob 차원·폭마다 ±delta 후보를 모든 쌍에 대해 근사 경로 (디더 없이 축소 = slave 출력) 로 재고,
     좋아진 쌍만 정확한 경로 (디더 → uint8 → bilinear 축소) 로 다시 재서 받아들인다
  3. 새 knob 을 1위 carrier 형식으로 다시 부호화 (아래 Enc 는 1위 dz_bitcoder.Decoder 의 짝)

    python pose_knobs.py <1위 코드> <챌린지> <maps.u8> <archive.zip> <출력 디렉터리> [라운드 수]
"""

import json
import os
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE, CH, MAPS, ARCHIVE, OUT = sys.argv[1:6]
ROUNDS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
sys.path[:0] = [BASE, CH]
import driver_cp3 as D  # noqa: E402
import dz_bitcoder as BC  # noqa: E402
import e21_format  # noqa: E402
from frame_utils import DaliVideoDataset, rgb_to_yuv6  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402

EH, EW = 384, 512
CHUNK = 24
DELTAS = tuple(int(v) for v in os.environ.get("DELTAS", "1,-1,3,-3").split(","))
EXACTALL = os.environ.get("EXACTALL", "0") == "1"  # 근사 경로로 거르지 않고 모든 쌍을 정확한 경로로 잰다
INIT = os.environ.get("INIT", "")  # 시작 knob (.npy, 같은 간격의 정수 격자)
ZEROT = [float(v) for v in os.environ.get("ZEROT", "").split(",") if v]  # 0 쪽으로 당기기: 쌍 pose 손해 허용 한도들 (차례로, 누적)
ZOTHER = int(os.environ.get("ZOTHER", "109106"))  # carrier 를 뺀 archive 바이트 (점수 계산용, 문맥24 토큰 기준)
INITCAR = os.environ.get("INITCAR", "")  # 시작 knob 을 carrier 파일에서 읽는다 (같은 간격이어야 함)


# ---------------------------------------------------------------- carrier 부호기 (dz_bitcoder.Decoder 의 짝, LZMA 식 carry)
class Enc:
    def __init__(self):
        self.low, self.range, self.cache, self.csize, self.out = 0, 0xFFFFFFFF, 0, 1, bytearray()

    def _shift(self):
        if (self.low & 0xFFFFFFFF) < 0xFF000000 or self.low >> 32:
            carry, temp = self.low >> 32, self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.csize -= 1
                if self.csize == 0:
                    break
            self.cache = (self.low & 0xFFFFFFFF) >> 24
        self.csize += 1
        self.low = ((self.low & 0xFFFFFFFF) << 8) & 0xFFFFFFFF

    def encode(self, model, bit):
        bound = (self.range >> BC.PROB_BITS) * model.p0()
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        model.update(bit)
        while self.range < 1 << 24:
            self.range = (self.range << 8) & 0xFFFFFFFF
            self._shift()

    def finish(self):
        for _ in range(5):
            self._shift()
        return bytes(self.out[1:])  # LZMA 의 맨 앞 0 바이트 (디코더는 4바이트로 시작)


def encode_carrier(head, rho, q):
    enc = Enc()
    D.dz_motion._knob_pass(enc, BC.Models(), q, rho, True)
    body = enc.finish()
    # 디코더는 끝을 넘으면 0 을 읽으므로 끝의 0 바이트는 잘라도 같다
    while body and body[-1] == 0:
        body = body[:-1]
    return head + bytes(rho) + body


def decode_knobs(blob):
    N, tz_step, step = D.dz_motion.HEAD.unpack_from(blob)
    K = len(D.dz_motion.KNOBS)
    hs = D.dz_motion.HEAD.size
    rho = list(blob[hs : hs + K])
    q = np.zeros((N, K), np.int64)
    D.dz_motion._knob_pass(BC.Decoder(blob[hs + K :]), BC.Models(), q, rho, False)
    return blob[:hs], rho, q, np.float32(tz_step), np.float32(step)


def dequant(q, tz_step, step):
    x = q.astype(np.float32)
    x[:, 0] *= tz_step
    x[:, 1:] *= step
    return x


# ---------------------------------------------------------------- 준비
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
D.configure("cuda")
T0 = time.time()
out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)
parts = e21_format.unpack(zipfile.ZipFile(ARCHIVE).read("p"))
head, rho, q0, tz_step, step = decode_knobs(parts["carrier"])
assert np.array_equal(dequant(q0, tz_step, step), D.dz_motion.decode_blob(parts["carrier"]))
again = encode_carrier(head, rho, q0.copy())
print(f"carrier 재부호화: {len(again)} B (원래 {len(parts['carrier'])} B, 같은 바이트 {again == parts['carrier']})", flush=True)
_, _, qchk, _, _ = decode_knobs(again)
assert np.array_equal(qchk, q0), "carrier 부호기 왕복 실패"
# 간격 바꾸기 (환경변수 TZMUL, KMUL): 헤더의 간격만 바꾸고 원래 실수값을 새 격자로 반올림 → 디코더는 그대로
TZMUL, KMUL = float(os.environ.get("TZMUL", "1")), float(os.environ.get("KMUL", "1"))
if TZMUL != 1 or KMUL != 1:
    x0 = dequant(q0, tz_step, step)
    tz_step, step = np.float32(tz_step * TZMUL), np.float32(step * KMUL)
    q0 = np.round(x0 / np.array([tz_step] + [step] * (x0.shape[1] - 1), np.float32)).astype(np.int64)
    head = D.dz_motion.HEAD.pack(len(q0), float(tz_step), float(step))
    print(f"간격 tz x{TZMUL}, 나머지 x{KMUL}: carrier {len(encode_carrier(head, rho, q0.copy()))} B (재피팅 전)", flush=True)

maps = torch.from_numpy(np.fromfile(MAPS, np.uint8).reshape(600, EH, EW))
semantic = D.dz_render.decode(parts["renderer"]).eval().to(dev)
dither = D.dz_dither.Dither(dev)
seen = torch.empty(600, 3, EH, EW, device=dev)
with torch.no_grad():
    for s in range(0, 600, 8):  # inflate 와 같은 배치 (8장)
        tok = maps[s : s + 8].long().to(dev)
        master = dither.full(semantic(tok, torch.arange(s, min(s + 8, 600), device=dev))).float()
        seen[s : s + 8] = F.interpolate(master, size=(EH, EW), mode="bilinear")
print(f"홀수 프레임 {time.time() - T0:.0f}s", flush=True)

net = DistortionNet().eval().to(device=dev)
net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
ds = DaliVideoDataset(["0.mkv"], data_dir=Path(CH) / "videos", batch_size=16, device=dev, num_threads=2, seed=1234, prefetch_queue_depth=4)
ds.prepare_data()
gt = []
with torch.inference_mode():
    for _, _, g in torch.utils.data.DataLoader(ds, batch_size=None):
        pin, _ = net.preprocess_input(g.to(dev))
        gt.append(net.posenet(pin)["pose"][:, :6].float())
gt = torch.cat(gt)
print(f"GT pose {tuple(gt.shape)} {time.time() - T0:.0f}s", flush=True)


def pose_dist(idx, x, exact):
    """쌍 idx 들의 pose 거리 (평가와 같은 수식). x: (n,9) knob 실수값."""
    tok = maps[idx].long().to(dev)
    with torch.inference_mode():
        T = D.dz_motion.slave(seen[idx], tok, torch.from_numpy(x).to(dev))
        if exact:
            ev = F.interpolate(dither.full(T).float(), size=(EH, EW), mode="bilinear")
        else:
            ev = T.clamp(0.0, 255.0)
        pair = torch.stack([ev, seen[idx]], 1)  # (n,2,3,H,W): 짝수, 홀수
        b, t = pair.shape[:2]
        yuv = rgb_to_yuv6(pair.flatten(0, 1)).reshape(b, t * 6, EH // 2, EW // 2)
        o = net.posenet(yuv)["pose"][:, :6].float()
        return (o - gt[idx]).pow(2).mean(1).cpu().numpy()


def all_dist(q, exact):
    x = dequant(q, tz_step, step)
    return np.concatenate([pose_dist(np.arange(s, min(s + CHUNK, 600)), x[s : s + CHUNK], exact) for s in range(0, 600, CHUNK)])


q = np.load(INIT).astype(np.int64) if INIT else q0.copy()
if INITCAR:
    _, rho_i, q, tz_i, st_i = decode_knobs(Path(INITCAR).read_bytes())
    assert tz_i == tz_step and st_i == step and rho_i == rho, (tz_i, tz_step, st_i, step)
d_ex = all_dist(q, True)
d_ap = all_dist(q, False)
print(f"시작: 정확 {d_ex.mean():.4g}, 근사 {d_ap.mean():.4g} ({time.time() - T0:.0f}s)", flush=True)
log = [{"round": 0, "exact": float(d_ex.mean())}]
for rnd in range(1, ROUNDS + 1):
    changed = 0
    for k in range(q.shape[1]):
        for dl in DELTAS:
            cand = q.copy()
            cand[:, k] += dl
            ap = all_dist(cand, False)
            idx = np.arange(len(q)) if EXACTALL else np.flatnonzero(ap < d_ap)
            if len(idx) == 0:
                continue
            xc = dequant(cand, tz_step, step)
            ex = np.concatenate([pose_dist(idx[i : i + CHUNK], xc[idx[i : i + CHUNK]], True) for i in range(0, len(idx), CHUNK)])
            ok = idx[ex < d_ex[idx]]
            q[ok, k] = cand[ok, k]
            d_ex[ok] = ex[ex < d_ex[idx]]
            d_ap[ok] = ap[ok]  # EXACTALL 이어도 근사값은 기록만
            changed += len(ok)
        print(f"  라운드 {rnd} knob {k}: 정확 {d_ex.mean():.4g} (바뀐 쌍 누적 {changed}) {time.time() - T0:.0f}s", flush=True)
    blob = encode_carrier(head, rho, q.copy())
    log.append({"round": rnd, "exact": float(d_ex.mean()), "changed": changed, "carrier_bytes": len(blob)})
    print(f"라운드 {rnd}: pose {d_ex.mean():.4g}, carrier {len(blob)} B", flush=True)
    (out / f"carrier_r{rnd}.bin").write_bytes(blob)
    np.save(out / f"knobs_r{rnd}.npy", q)
    json.dump({"log": log, "pose_per_pair": d_ex.tolist()}, open(out / "pose_knobs.json", "w"))
    if changed == 0:
        break
# ---------------------------------------------------------------- 바이트 줄이기: knob 을 0 쪽으로 한 칸씩, 쌍 pose 손해가 t 보다 작으면 받아들인다
def score(pm, nbytes):  # seg 는 1위 렌더러 그대로 (0.00011876)
    return 100 * 0.00011876 + float(np.sqrt(10 * pm)) + 25 * (ZOTHER + nbytes) / 37545489


best = (score(d_ex.mean(), len(encode_carrier(head, rho, q.copy()))), "start")
print(f"0 당기기 시작: pose {d_ex.mean():.4g}, 점수 {best[0]:.6f}", flush=True)
for t in ZEROT:
    changed = 0
    for k in range(q.shape[1]):
        nz = np.flatnonzero(q[:, k] != 0)
        if len(nz) == 0:
            continue
        cand = q.copy()
        cand[nz, k] -= np.sign(q[nz, k])
        xc = dequant(cand, tz_step, step)
        ex = np.concatenate([pose_dist(nz[i : i + CHUNK], xc[nz[i : i + CHUNK]], True) for i in range(0, len(nz), CHUNK)])
        acc = ex - d_ex[nz] < t
        ok = nz[acc]
        q[ok, k] = cand[ok, k]
        d_ex[ok] = ex[acc]
        changed += len(ok)
    blob = encode_carrier(head, rho, q.copy())
    sc = score(d_ex.mean(), len(blob))
    print(f"0 당기기 t={t:g}: 바뀐 {changed}, pose {d_ex.mean():.4g}, carrier {len(blob)} B, 점수 {sc:.6f} ({time.time() - T0:.0f}s)", flush=True)
    (out / f"carrier_z{t:g}.bin").write_bytes(blob)
    log.append({"zero_t": t, "exact": float(d_ex.mean()), "changed": changed, "carrier_bytes": len(blob), "score": sc})
    json.dump({"log": log, "pose_per_pair": d_ex.tolist()}, open(out / "pose_knobs.json", "w"))
    if sc < best[0]:
        best = (sc, f"carrier_z{t:g}.bin")
        (out / "carrier_zbest.bin").write_bytes(blob)
if ZEROT:
    print(f"0 당기기 최선: {best}", flush=True)
print("끝", time.time() - T0, flush=True)
