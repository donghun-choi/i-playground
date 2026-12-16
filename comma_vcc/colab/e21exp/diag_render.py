"""1위 (PR #158) 프레임 진단 (Colab T4): 1위 렌더 경로로 프레임을 만들고, 공식 평가와 같은 데이터로더·네트워크로
쌍마다 SegNet 불일치와 틀린 픽셀의 margin, PoseNet 거리를 잰다.

    python diag_render.py <1위 코드 디렉터리> <챌린지 디렉터리> <maps.u8> <archive.zip> <out.json>
margin = (복원 프레임 logit 중 GT 클래스) - (나머지 클래스 최댓값). 틀린 픽셀은 음수, 0 에 가까울수록 쉽게 뒤집힌다.
"""

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

BASE, CH, MAPS, ARCHIVE, OUT = sys.argv[1:6]
sys.path[:0] = [BASE, CH]
import driver_cp3 as D  # noqa: E402  (1위 렌더 경로)
import e21_format  # noqa: E402
from frame_utils import DaliVideoDataset, TensorVideoDataset  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402

dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
D.configure("cuda")
t0 = time.time()
parts = e21_format.unpack(zipfile.ZipFile(ARCHIVE).read("p"))
maps = np.fromfile(MAPS, np.uint8).reshape(600, 384, 512)
semantic = D.dz_render.decode(parts["renderer"])
knobs = torch.from_numpy(D.dz_motion.decode_blob(parts["carrier"]))
inflated = Path("/content/e21/diag_inflated")
inflated.mkdir(parents=True, exist_ok=True)
raw = inflated / "0.raw"
if not raw.exists() or raw.stat().st_size != 1200 * 874 * 1164 * 3:
    D.render_motion(D._Shim(), semantic, knobs, torch.from_numpy(maps), raw, dev, direct=True, batch=8)
torch.cuda.synchronize()
print(f"렌더 {time.time() - t0:.0f}s", flush=True)

net = DistortionNet().eval().to(device=dev)
net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
kw = dict(batch_size=16, device=dev, num_threads=2, seed=1234, prefetch_queue_depth=4)
ds_gt = DaliVideoDataset(["0.mkv"], data_dir=Path(CH) / "videos", **kw)
ds_gt.prepare_data()
ds_rec = TensorVideoDataset(["0.mkv"], data_dir=inflated, **kw)
ds_rec.prepare_data()
bins = np.array([-1e9, -2, -1, -0.5, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.5, 1e9])
hist_wrong = np.zeros(len(bins) - 1, np.int64)
hist_right_near = np.zeros(len(bins) - 1, np.int64)
seg_per, pose_per = [], []
with torch.inference_mode():
    for (_, _, g), (_, _, r) in zip(torch.utils.data.DataLoader(ds_gt, batch_size=None), torch.utils.data.DataLoader(ds_rec, batch_size=None)):
        g, r = g.to(dev), r.to(dev)
        pg, sg = net(g)
        pr, sr = net(r)
        pose_per.append(net.posenet.compute_distortion(pg, pr).cpu())
        cls = sg.argmax(1)
        wrong = sr.argmax(1) != cls
        seg_per.append(wrong.float().mean((1, 2)).cpu())
        true = sr.gather(1, cls[:, None])[:, 0]
        other = sr.scatter(1, cls[:, None], -1e4).amax(1)
        m = (true - other).cpu().numpy()
        w = wrong.cpu().numpy()
        hist_wrong += np.histogram(m[w], bins)[0]
        hist_right_near += np.histogram(m[(~w) & (m < 0.5)], bins)[0]
seg_per, pose_per = torch.cat(seg_per).numpy(), torch.cat(pose_per).numpy()
res = {
    "segnet": float(seg_per.mean()), "posenet": float(pose_per.mean()), "pairs": len(seg_per),
    "wrong_pixels": int(hist_wrong.sum()), "margin_bins": bins[1:-1].tolist(),
    "hist_wrong": hist_wrong.tolist(), "hist_right_below_0.5": hist_right_near.tolist(),
    "seg_top_pairs": np.argsort(-seg_per)[:10].tolist(), "seg_top_values": np.sort(seg_per)[::-1][:10].tolist(),
    "pose_top_pairs": np.argsort(-pose_per)[:10].tolist(), "pose_top_values": np.sort(pose_per)[::-1][:10].tolist(),
    "seg_per_pair": seg_per.tolist(), "pose_per_pair": pose_per.tolist(), "seconds": round(time.time() - t0),
}
json.dump(res, open(OUT, "w"))
print(json.dumps({k: v for k, v in res.items() if not k.endswith("_per_pair")}, indent=1), flush=True)
