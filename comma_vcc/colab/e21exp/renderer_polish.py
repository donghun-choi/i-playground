"""1위 (PR #158) 렌더러를 격자 고정 QAT + 뒤집힐 확률 손실로 다듬는다 (Colab T4).

렌더러 가중치 = 정수 q × 텐서별 fp16 간격. 간격은 그대로 두고 float 가중치를 학습하되 forward 는 반올림 격자 (STE).
손실: 홀수 프레임 렌더 (평가가 보는 축소 ≈ 렌더 출력, 1위 디더가 0.004 이내로 되돌린다) 의 SegNet margin 에
sigmoid(-margin/τ) (τ 선형 감소). 목표는 GT 프레임의 SegNet argmax (공식 평가와 같은 Dali 로더).
에폭마다 정확한 경로 (디더 → uint8 → 축소 → SegNet) 로 600장 불일치를 재고, 가장 좋은 q 를 1위 형식으로 부호화해 저장한다.

    python renderer_polish.py <1위 코드> <챌린지> <maps.u8> <archive.zip> <출력 디렉터리> [에폭 lr τ0,τ1 시드]
"""

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE, CH, MAPS, ARCHIVE, OUT = sys.argv[1:6]
EPOCHS = int(sys.argv[6]) if len(sys.argv) > 6 else 5
LR = float(sys.argv[7]) if len(sys.argv) > 7 else 3e-5
TAU0, TAU1 = (float(v) for v in (sys.argv[8] if len(sys.argv) > 8 else "0.06,0.02").split(","))
SEED = int(sys.argv[9]) if len(sys.argv) > 9 else 0
BS = 4
sys.path[:0] = [BASE, CH, str(Path(__file__).resolve().parent)]
import driver_cp3 as D  # noqa: E402
import dz_bitcoder as BC  # noqa: E402
import e21_format  # noqa: E402
from frame_utils import DaliVideoDataset  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402
from pose_knobs_lib import Enc  # noqa: E402

EH, EW = 384, 512
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
D.configure("cuda")
torch.manual_seed(SEED)
T0 = time.time()
out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)
parts = e21_format.unpack(zipfile.ZipFile(ARCHIVE).read("p"))
blob = parts["renderer"]
width, hk, fdim, nd = blob[0], blob[1], blob[2], blob[3]
G = D.dz_render.Renderer(width, tuple(blob[4 : 4 + nd]), fdim, head_kernel=hk)
shapes = D.dz_render.shapes_of(G)
o = 4 + nd
steps = np.frombuffer(blob[o : o + 2 * len(shapes)], dtype="<f2").astype(np.float32)
q0 = D.dz_render._pass(BC.Decoder(blob[o + 2 * len(shapes) :]), shapes, None)
head = blob[: o + 2 * len(shapes)]


def encode_renderer(q):
    enc = Enc()
    D.dz_render._pass(enc, shapes, q)
    body = enc.finish()
    while body and body[-1] == 0:
        body = body[:-1]
    return head + body


assert encode_renderer(q0) == blob, "렌더러 부호기가 1위 바이트를 재현하지 못함"
step_t = {name: torch.tensor(steps[i], device=dev) for i, (name, _) in enumerate(shapes)}
G.load_state_dict({name: torch.from_numpy(q0[name].astype(np.float32) * steps[i]) for i, (name, _) in enumerate(shapes)})
G = G.to(dev)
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
print(f"GT seg {tuple(gt.shape)} {time.time() - T0:.0f}s", flush=True)


def qparams():
    """STE 격자 파라미터 (functional_call 용)."""
    return {n: p + ((p / step_t[n]).round() * step_t[n] - p).detach() for n, p in G.named_parameters()}


def current_q():
    return {n: (p.detach() / step_t[n]).round().to(torch.int64).cpu().numpy() for n, p in G.named_parameters()}


@torch.no_grad()
def exact_eval(q):
    """1위 inflate 와 같은 경로 (8장씩 렌더 → 디더 → uint8 → 축소 → SegNet) 의 600장 불일치."""
    R = D.dz_render.Renderer(width, tuple(blob[4 : 4 + nd]), fdim, head_kernel=hk)
    R.load_state_dict({n: torch.from_numpy(q[n].astype(np.float32) * steps[i]) for i, (n, _) in enumerate(shapes)})
    R = R.eval().to(dev)
    dither = D.dz_dither.Dither(dev)
    wrong = 0
    for s in range(0, 600, 8):
        tok = maps[s : s + 8].long().to(dev)
        master = dither.full(R(tok, torch.arange(s, min(s + 8, 600), device=dev))).float()
        view = F.interpolate(master, size=(EH, EW), mode="bilinear")
        wrong += (net.segnet(view).argmax(1) != gt[s : s + 8]).sum().item()
    return wrong / (600 * EH * EW)


base = exact_eval(q0)
print(f"시작 불일치 {base:.8f} (렌더러 {len(blob)} B) {time.time() - T0:.0f}s", flush=True)
opt = torch.optim.Adam(G.parameters(), lr=LR)
nstep = EPOCHS * (600 // BS)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nstep, eta_min=LR * 0.1)
best = (base, q0, blob)
log = [{"epoch": 0, "seg": base, "bytes": len(blob)}]
step = 0
rng = np.random.default_rng(SEED)
for ep in range(EPOCHS):
    G.train()
    perm = rng.permutation(600)
    for b in range(0, 600 - BS + 1, BS):
        idx = perm[b : b + BS]
        tok = maps[idx].long().to(dev)
        img = torch.func.functional_call(G, qparams(), (tok, torch.from_numpy(idx).to(dev)))
        logits = net.segnet(img).float()
        y = gt[idx].long()
        true = logits.gather(1, y[:, None])[:, 0]
        other = logits.scatter(1, y[:, None], -1e4).amax(1)
        tau = TAU0 + (TAU1 - TAU0) * step / max(nstep - 1, 1)
        loss = torch.sigmoid(-(true - other) / tau).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        step += 1
    G.eval()
    q = current_q()
    seg = exact_eval(q)
    rb = encode_renderer(q)
    log.append({"epoch": ep + 1, "seg": seg, "bytes": len(rb)})
    print(f"에폭 {ep + 1}: 불일치 {seg:.8f}, 렌더러 {len(rb)} B, seg 항 {100 * seg:.5f} + rate {25 * (len(rb) - len(blob)) / 37545489:+.6f} ({time.time() - T0:.0f}s)", flush=True)
    score_d = 100 * (seg - best[0]) + 25 * (len(rb) - len(best[2])) / 37545489
    if score_d < 0:
        best = (seg, q, rb)
        (out / "renderer_best.bin").write_bytes(rb)
    json.dump({"log": log, "best_seg": best[0], "best_bytes": len(best[2])}, open(out / "polish.json", "w"))
print(f"끝: 최고 불일치 {best[0]:.8f} ({base:.8f} 에서), 렌더러 {len(best[2])} B", flush=True)
