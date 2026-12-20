"""seg 불일치가 어디서 나는지 픽셀 단위로 저장한다 (Colab VM, challenge 디렉터리에서 실행).

evaluate.py 와 같은 데이터 경로 (DaliVideoDataset / TensorVideoDataset, seq_len 쌍, SegNet 은 쌍의 마지막 프레임) 로
원본·복원 SegNet argmax 를 구해
  OUT/ref.u8   (600,384,512)  원본 argmax (= 평가 기준. 토큰 맵과 같아야 한다)
  OUT/comp.u8  (600,384,512)  복원 argmax
  OUT/errmap.json             전체 불일치율 (evaluate.py 값과 같아야 한다), 토큰 맵과의 비교
를 쓴다.
  cd /content/challenge && .venv/bin/python /content/e21/errmap.py SUBMISSION_DIR TOKENS_U8 OUT
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from frame_utils import DaliVideoDataset, TensorVideoDataset  # noqa: E402
from modules import DistortionNet, posenet_sd_path, segnet_sd_path  # noqa: E402

H, W = 384, 512


def main(sub_dir, tok_path, out):
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cuda', 0)
    torch.cuda.set_device(dev)
    net = DistortionNet().eval().to(device=dev)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, dev)
    names = Path('public_test_video_names.txt').read_text().splitlines()
    kw = dict(batch_size=16, device=dev, num_threads=2, seed=1234, prefetch_queue_depth=4)
    ds_gt = DaliVideoDataset(names, data_dir=Path('videos'), **kw)
    ds_gt.prepare_data()
    ds_c = TensorVideoDataset(names, data_dir=Path(sub_dir) / 'inflated', **kw)
    ds_c.prepare_data()
    dl_gt = torch.utils.data.DataLoader(ds_gt, batch_size=None, num_workers=0)
    dl_c = torch.utils.data.DataLoader(ds_c, batch_size=None, num_workers=0)
    fr, fc = open(f'{out}/ref.u8', 'wb'), open(f'{out}/comp.u8', 'wb')
    n = err = 0
    with torch.inference_mode():
        for (_, _, g), (_, _, c) in zip(dl_gt, dl_c):
            _, sg = net(g.to(dev))
            _, sc = net(c.to(dev))
            ag, ac = sg.argmax(1).to(torch.uint8), sc.argmax(1).to(torch.uint8)
            err += int((ag != ac).sum())
            n += ag.shape[0]
            ag.cpu().numpy().tofile(fr)
            ac.cpu().numpy().tofile(fc)
    fr.close()
    fc.close()
    ref = np.memmap(f'{out}/ref.u8', dtype=np.uint8, mode='r').reshape(-1, H, W)
    comp = np.memmap(f'{out}/comp.u8', dtype=np.uint8, mode='r').reshape(-1, H, W)
    tok = np.memmap(tok_path, dtype=np.uint8, mode='r').reshape(-1, H, W)[:n]
    r = {'pairs': n, 'seg_dist': err / (n * H * W),
         'tok_vs_ref_px': int((tok != ref).sum()), 'tok_vs_comp_px': int((tok != comp).sum()),
         'err_px': err, 'err_px_per_frame': err / n}
    # 오류 픽셀이 어떤 클래스·어디에 몰리는지
    e = ref != comp
    r['err_by_ref_class'] = np.bincount(ref[e], minlength=5).tolist()
    r['err_by_comp_class'] = np.bincount(comp[e], minlength=5).tolist()
    per = e.reshape(n, -1).sum(1)
    r['err_per_frame_q'] = {q: float(np.quantile(per, q)) for q in (0.5, 0.9, 0.99, 1.0)}
    r['err_frames_top10'] = np.argsort(per)[::-1][:10].tolist()
    json.dump(r, open(f'{out}/errmap.json', 'w'), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
