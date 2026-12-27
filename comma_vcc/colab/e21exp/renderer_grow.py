"""1위 (PR #158) 렌더러에 블록을 덧붙여 (처음엔 출력이 그대로인 초기화) 다시 학습한다 (Colab T4).

렌더러 = mix 1x1 → Block(dw 3x3 dilation d → pw 1x1 → GroupNorm → gelu, 잔차) × len(dilations) → head 3x3.
1위 형식은 dilation 목록을 archive 에 적으므로 블록 수가 달라도 1위 디코더 (dz_render.decode) 가 그대로 푼다.
새 블록은 GroupNorm 의 weight·bias 를 0 으로 두면 잔차가 0 → 처음 출력이 1위와 비트 단위로 같다.
가중치는 정수 q × 텐서별 fp16 간격 (새 텐서 간격은 마지막 기존 블록의 같은 텐서 간격). forward 는 반올림 격자 (STE).
손실: 렌더 출력의 SegNet margin 에 sigmoid(-margin/τ) (τ 선형 감소), 목표는 원본 SegNet argmax (공식 평가와 같은 Dali 로더).
에폭마다 정확한 경로 (디더 → uint8 → 축소 → SegNet) 로 600장 불일치를 재고, 점수 (100·seg + 25·bytes/37,545,489) 가
가장 좋은 렌더러를 1위 형식으로 저장한다 (pose 는 따로 다시 맞춰야 한다: 홀수 프레임이 바뀌면 carrier 가 안 맞는다).

    python renderer_grow.py <1위 코드> <챌린지> <토큰 maps.u8> <archive.zip> <출력 디렉터리>
환경변수: ADD (덧붙일 dilation, 예 "8" / "8,16" / "" = 덧붙이지 않고 기존만 다듬기), EPOCHS (기본 8),
         LR_NEW (새 블록, 기본 1e-3), LR_OLD (기존, 기본 0 = 고정), TAU ("0.06,0.02"), SEED, BS (기본 4),
         LOSS (sig / ce), DIRECT=1 (학습 경로 불일치도 잰다)
출력: grow.json (에폭별 seg·바이트·점수 변화), renderer_best.bin, archive_best.zip (렌더러만 바꾼 archive)
"""

import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE, CH, MAPS, ARCHIVE, OUT = sys.argv[1:6]
ADD = tuple(int(v) for v in os.environ.get("ADD", "8").split(",") if v)
EPOCHS = int(os.environ.get("EPOCHS", "8"))
LR_NEW = float(os.environ.get("LR_NEW", "1e-3"))
LR_OLD = float(os.environ.get("LR_OLD", "0"))
TAU0, TAU1 = (float(v) for v in os.environ.get("TAU", "0.06,0.02").split(","))
SEED = int(os.environ.get("SEED", "0"))
BS = int(os.environ.get("BS", "4"))
DIRECT = os.environ.get("DIRECT", "0") == "1"  # 정확한 경로와 학습 경로 (디더 없이) 의 불일치를 같이 잰다
LOSS = os.environ.get("LOSS", "sig")  # sig: sigmoid(-margin/τ), ce: 교차 엔트로피
sys.path[:0] = [BASE, CH, str(Path(__file__).resolve().parent)]
import driver_cp3 as D  # noqa: E402
import dz_bitcoder as BC  # noqa: E402
import e21_format  # noqa: E402
from frame_utils import DaliVideoDataset  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402
from pose_knobs_lib import Enc  # noqa: E402

EH, EW = 384, 512
RATE = 25 / 37_545_489
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
D.configure("cuda")
torch.manual_seed(SEED)
T0 = time.time()
out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1위 렌더러 풀기
parts = e21_format.unpack(e21_format.read_archive(ARCHIVE))
blob = parts["renderer"]
width, hk, fdim, nd = struct.unpack_from("<BBBB", blob)
dil0 = tuple(blob[4 : 4 + nd])
R0 = D.dz_render.Renderer(width, dil0, fdim, head_kernel=hk)
shapes0 = D.dz_render.shapes_of(R0)
o = 4 + nd
steps0 = np.frombuffer(blob[o : o + 2 * len(shapes0)], dtype="<f2")
q0 = D.dz_render._pass(BC.Decoder(blob[o + 2 * len(shapes0) :]), shapes0, None)
step_of = {n: steps0[i] for i, (n, _) in enumerate(shapes0)}

# ---------------------------------------------------------------- 덧붙인 렌더러 (처음 출력 = 1위)
dil = dil0 + ADD
G = D.dz_render.Renderer(width, dil, fdim, head_kernel=hk)
shapes = D.dz_render.shapes_of(G)
last = f"blocks.{nd - 1}."
steps = []
for n, _ in shapes:
    if n in step_of:
        steps.append(step_of[n])
    else:  # 새 블록 텐서: 마지막 기존 블록의 같은 텐서 간격
        steps.append(step_of[last + n.split(".", 2)[2]])
steps = np.array(steps, dtype="<f2")
new_names = {n for n, _ in shapes if n not in step_of}
init = {}
for i, (n, _) in enumerate(shapes):
    s = float(steps[i])
    if n in q0:
        init[n] = q0[n].astype(np.int64)
    else:
        p = dict(G.named_parameters())[n].detach().cpu().numpy()
        if n.endswith("norm.weight") or n.endswith("norm.bias"):
            p = np.zeros_like(p)
        init[n] = np.round(p / s).astype(np.int64)
step_t = {n: torch.tensor(float(steps[i]), device=dev) for i, (n, _) in enumerate(shapes)}
G.load_state_dict({n: torch.from_numpy(init[n].astype(np.float32) * float(steps[i])) for i, (n, _) in enumerate(shapes)})
G = G.to(dev)


def encode_renderer(q):
    enc = Enc()
    D.dz_render._pass(enc, shapes, q)
    body = enc.finish()
    while body and body[-1] == 0:
        body = body[:-1]
    return struct.pack("<BBBB", width, hk, fdim, len(dil)) + bytes(dil) + steps.tobytes() + body


if not ADD:
    assert encode_renderer(q0) == blob, "렌더러 부호기가 1위 바이트를 재현하지 못함"


def check_roundtrip(q, rb):
    """1위 디코더 (dz_render.decode) 로 풀어서 같은 가중치가 나오는지."""
    M = D.dz_render.decode(rb)
    sd = M.state_dict()
    for i, (n, _) in enumerate(shapes):
        want = torch.from_numpy(q[n].astype(np.float32) * float(steps[i]))
        assert torch.equal(sd[n], want), f"왕복 실패 {n}"


maps = torch.from_numpy(np.fromfile(MAPS, np.uint8).reshape(600, EH, EW))
net = DistortionNet().eval().to(device=dev)
net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
for p in net.parameters():
    p.requires_grad_(False)
ds = DaliVideoDataset(["0.mkv"], data_dir=Path(CH) / "videos", batch_size=16, device=dev, num_threads=2, seed=1234, prefetch_queue_depth=4)
ds.prepare_data()
gt = []
with torch.inference_mode():
    for _, _, g in torch.utils.data.DataLoader(ds, batch_size=None):
        _, sin = net.preprocess_input(g.to(dev))
        gt.append(net.segnet(sin).argmax(1).to(torch.uint8))
gt = torch.cat(gt)
print(f"GT seg {tuple(gt.shape)}, 렌더러 dilation {dil0} → {dil}, 새 텐서 {len(new_names)} ({time.time() - T0:.0f}s)", flush=True)


def qparams():
    return {n: p + ((p / step_t[n]).round() * step_t[n] - p).detach() for n, p in G.named_parameters()}


def current_q():
    return {n: (p.detach() / step_t[n]).round().to(torch.int64).cpu().numpy() for n, p in G.named_parameters()}


@torch.no_grad()
def exact_eval(q):
    """1위 inflate 와 같은 경로 (8장씩 렌더 → 디더 → uint8 → 축소 → SegNet) 의 600장 불일치, 장별 불일치."""
    R = D.dz_render.Renderer(width, dil, fdim, head_kernel=hk)
    R.load_state_dict({n: torch.from_numpy(q[n].astype(np.float32) * float(steps[i])) for i, (n, _) in enumerate(shapes)})
    R = R.eval().to(dev)
    dither = D.dz_dither.Dither(dev)
    per, direct = [], 0
    for s in range(0, 600, 8):
        tok = maps[s : s + 8].long().to(dev)
        img = R(tok, torch.arange(s, min(s + 8, 600), device=dev))
        master = dither.full(img).float()
        view = F.interpolate(master, size=(EH, EW), mode="bilinear")
        per += (net.segnet(view).argmax(1) != gt[s : s + 8]).sum((1, 2)).tolist()
        if DIRECT:  # 학습 경로 (디더·uint8·축소 없이 렌더 출력 그대로) 의 불일치
            direct += (net.segnet(img).argmax(1) != gt[s : s + 8]).sum().item()
    if DIRECT:
        print(f"  [경로 비교] 정확한 경로 {sum(per)} px / 학습 경로 (렌더 출력 그대로) {direct} px", flush=True)
    return sum(per) / (600 * EH * EW), per


q_init = {n: init[n] for n, _ in shapes}
rb0 = encode_renderer(q_init)
check_roundtrip(q_init, rb0)
base, per0 = exact_eval(q_init)
print(f"시작: 불일치 {base:.8f} ({sum(per0)} px), 렌더러 {len(rb0)} B (1위 {len(blob)} B) {time.time() - T0:.0f}s", flush=True)
log = [{"epoch": 0, "seg": base, "px": sum(per0), "bytes": len(rb0), "d_score": 100 * (base - 0.00011876) + RATE * (len(rb0) - len(blob))}]
groups = [{"params": [p for n, p in G.named_parameters() if n in new_names], "lr": LR_NEW}]
if LR_OLD > 0:
    groups.append({"params": [p for n, p in G.named_parameters() if n not in new_names], "lr": LR_OLD})
for n, p in G.named_parameters():
    p.requires_grad_(n in new_names or LR_OLD > 0)
groups = [g for g in groups if g["params"]]
best = None
if EPOCHS and groups:
    opt = torch.optim.Adam(groups)
    nstep = EPOCHS * (600 // BS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nstep, eta_min=0.0)
    step = 0
    rng = np.random.default_rng(SEED)
    for ep in range(EPOCHS):
        G.train()
        perm = rng.permutation(600)
        tl = 0.0
        for b in range(0, 600 - BS + 1, BS):
            idx = perm[b : b + BS]
            tok = maps[idx].long().to(dev)
            img = torch.func.functional_call(G, qparams(), (tok, torch.from_numpy(idx).to(dev)))
            logits = net.segnet(img).float()
            y = gt[idx].long()
            true = logits.gather(1, y[:, None])[:, 0]
            other = logits.scatter(1, y[:, None], -1e4).amax(1)
            tau = TAU0 + (TAU1 - TAU0) * step / max(nstep - 1, 1)
            loss = torch.sigmoid(-(true - other) / tau).mean() if LOSS == "sig" else F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tl += loss.item()
        G.eval()
        q = current_q()
        seg, per = exact_eval(q)
        rb = encode_renderer(q)
        d = 100 * (seg - 0.00011876) + RATE * (len(rb) - len(blob))
        log.append({"epoch": ep + 1, "seg": seg, "px": sum(per), "bytes": len(rb), "d_score": d, "train_loss": tl / (600 // BS)})
        print(f"에폭 {ep + 1}: 불일치 {seg:.8f} ({sum(per)} px), 렌더러 {len(rb)} B, 점수 변화 {d:+.6f} (pose 빼고) "
              f"loss {tl / (600 // BS):.5f} ({time.time() - T0:.0f}s)", flush=True)
        if best is None or d < best[0]:
            check_roundtrip(q, rb)
            best = (d, rb, per)
            (out / "renderer_best.bin").write_bytes(rb)
            e21_format.write_archive(str(out / "archive_best.zip"),
                                     e21_format.pack(rb, parts["carrier"], parts["token_stream"], nn=bool(parts["flags"] & e21_format.FLAG_NN)))
        json.dump({"add": ADD, "lr_new": LR_NEW, "lr_old": LR_OLD, "log": log, "best_d_score": best[0], "best_bytes": len(best[1]),
                   "per_frame_start": per0, "per_frame_best": best[2]}, open(out / "grow.json", "w"))
else:
    json.dump({"add": ADD, "log": log, "per_frame_start": per0}, open(out / "grow.json", "w"))
print(f"끝 ({time.time() - T0:.0f}s)", flush=True)
