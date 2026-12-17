"""1위 렌더러의 텐서별 간격 민감도 (Colab T4): 텐서 하나씩 간격을 S 배로 키워 다시 반올림하고
렌더러 바이트와 600장 SegNet 불일치 (1위 inflate 와 같은 경로) 를 잰다. 재학습 없음.

    python renderer_steps.py <1위 코드> <챌린지> <maps.u8> <archive.zip> <출력 디렉터리> [S목록 예: 1.25,1.5,2]
점수 변화 = 100·Δseg + 25·Δbytes/37,545,489 (pose 영향은 따로 확인해야 한다).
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
MULS = [float(v) for v in (sys.argv[6] if len(sys.argv) > 6 else "1.25,1.5,2").split(",")]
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
T0 = time.time()
out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)
parts = e21_format.unpack(zipfile.ZipFile(ARCHIVE).read("p"))
blob = parts["renderer"]
width, hk, fdim, nd = blob[0], blob[1], blob[2], blob[3]
shapes = D.dz_render.shapes_of(D.dz_render.Renderer(width, tuple(blob[4 : 4 + nd]), fdim, head_kernel=hk))
o = 4 + nd
steps0 = np.frombuffer(blob[o : o + 2 * len(shapes)], dtype="<f2").copy()
q0 = D.dz_render._pass(BC.Decoder(blob[o + 2 * len(shapes) :]), shapes, None)


def encode_renderer(q, steps16):
    enc = Enc()
    D.dz_render._pass(enc, shapes, q)
    body = enc.finish()
    while body and body[-1] == 0:
        body = body[:-1]
    return bytes(blob[:o]) + steps16.astype("<f2").tobytes() + body


assert encode_renderer(q0, steps0) == blob, "렌더러 부호기가 1위 바이트를 재현하지 못함"
maps = torch.from_numpy(np.fromfile(MAPS, np.uint8).reshape(600, EH, EW))
net = DistortionNet().eval().to(device=dev)
net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
ds = DaliVideoDataset(["0.mkv"], data_dir=Path(CH) / "videos", batch_size=16, device=dev, num_threads=2, seed=1234, prefetch_queue_depth=4)
ds.prepare_data()
gt = []
with torch.inference_mode():
    for _, _, g in torch.utils.data.DataLoader(ds, batch_size=None):
        _, sin = net.preprocess_input(g.to(dev))
        gt.append(net.segnet(sin).argmax(1).to(torch.uint8))
gt = torch.cat(gt)
dither = D.dz_dither.Dither(dev)


@torch.no_grad()
def exact_eval(q, steps16):
    R = D.dz_render.Renderer(width, tuple(blob[4 : 4 + nd]), fdim, head_kernel=hk)
    st = steps16.astype(np.float32)
    R.load_state_dict({n: torch.from_numpy(q[n].astype(np.float32) * st[i]) for i, (n, _) in enumerate(shapes)})
    R = R.eval().to(dev)
    wrong = 0
    for s in range(0, 600, 8):
        tok = maps[s : s + 8].long().to(dev)
        master = dither.full(R(tok, torch.arange(s, min(s + 8, 600), device=dev))).float()
        view = F.interpolate(master, size=(EH, EW), mode="bilinear")
        wrong += (net.segnet(view).argmax(1) != gt[s : s + 8]).sum().item()
    return wrong / (600 * EH * EW)


seg0 = exact_eval(q0, steps0)
print(f"기준: 불일치 {seg0:.8f}, 렌더러 {len(blob)} B, 텐서 {len(shapes)}개 ({time.time() - T0:.0f}s)", flush=True)
rows = []
for i, (name, shp) in enumerate(shapes):
    for m in MULS:
        st = steps0.copy()
        st[i] = np.float16(float(steps0[i]) * m)
        q = dict(q0)
        q[name] = np.round(q0[name] * (float(steps0[i]) / float(st[i]))).astype(q0[name].dtype)
        rb = encode_renderer(q, st)
        seg = exact_eval(q, st)
        d = 100 * (seg - seg0) + 25 * (len(rb) - len(blob)) / 37545489
        rows.append({"tensor": name, "size": int(np.prod(shp)), "mul": m, "bytes": len(rb), "seg": seg, "dscore": d})
        print(f"{name:30s} n={int(np.prod(shp)):6d} x{m}: {len(rb) - len(blob):+5d} B, seg {seg:.8f}, 점수 {d:+.6f} ({time.time() - T0:.0f}s)", flush=True)
        json.dump({"seg0": seg0, "bytes0": len(blob), "rows": rows}, open(out / "steps.json", "w"))
print("STEPS_DONE", flush=True)
