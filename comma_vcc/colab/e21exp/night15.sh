#!/usr/bin/env bash
# 야간 15 (Colab VM, 하나씩):
# ① 렌더러 OOM 완화: base/inflate.sh 에 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (수치는 그대로, 할당기만) 를 넣고
#    문맥24+lr=22 토큰 + carrier_tz2y 공식 평가 (sub_m24lr22x). results/tokens_m24lr22.tcm 를 쓴다
# ② 문맥24+lr=22 위에서 다른 수치 파라미터 하나씩 (q600h.txt, 600장)
cd /content/e21
grep -q PYTORCH_CUDA_ALLOC_CONF base/inflate.sh || \
  sed -i '0,/^set -euo pipefail$/s//set -euo pipefail\nexport PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"/' base/inflate.sh
grep -n PYTORCH_CUDA_ALLOC_CONF base/inflate.sh > inflate_patch.out
bash make_sub.sh m24lr22x /content/e21/results/carrier_tz2y.bin /content/e21/results/tokens_m24lr22.tcm > sub_m24lr22x.out 2>&1
bash queue_run.sh q600h.txt > q600h.out 2>&1
echo NIGHT15_DONE > night15.done
