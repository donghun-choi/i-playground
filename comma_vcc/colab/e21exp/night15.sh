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
# 제출용 폴더 묶기: 평가한 그대로 (driver_cp3.py EXPECT_CARRIER, inflate.sh 할당기 줄, archive.zip) + report.txt.
# 실제 토큰을 만든 인코더 값 (lr=22, 문맥 24 켠 off 마스크) 은 encoder_params_used.txt 로 따로 둔다 (평가한 파일은 건드리지 않음).
S=/content/challenge/submissions/e21_m24lr22x
cp /content/e21/var/c600_m24_lr22/encoder_params.txt "$S/encoder_params_used.txt" 2>/dev/null || \
  sed 's/^lr=20$/lr=22/; s/^off=35196311805312$/off=35196295028096/' "$S/encoder_params.txt" > "$S/encoder_params_used.txt"
cp /content/e21/sub_m24lr22x/report.txt "$S/report.txt" 2>/dev/null || true
rm -rf "$S/__pycache__" "$S/inflated" "$S/archive"
tar -czf /content/e21/final_sub.tgz -C /content/challenge/submissions e21_m24lr22x
ls -l /content/e21/final_sub.tgz > final_sub.out
bash queue_run.sh q600h.txt > q600h.out 2>&1
echo NIGHT15_DONE > night15.done
