#!/usr/bin/env bash
# Colab T4: 현재 1위 (PR #158 tcm_online_nn, MIT, 0.0883) 를 공식 평가와 같은 방식으로 재현하고 토큰 맵 600장을 받아 온다.
#
# 외부 코드 실행: 챌린지 저장소의 PR #158 제출물을 받아서 그 C 파일 (tcm_row/tcm_row.c) 을 컴파일하고
# 그 Python 디코더 (inflate.sh, e21_codec.py) 를 실행한다. 이 저장소의 코드가 아니다.
#
#   bash comma_vcc/colab/e21_job.sh [--push]
# 결과: comma_vcc/colab/results_e21/ (report.txt, summary.json, 로그, 토큰 맵 maps.u8.xz), --push 면 colab-results 브랜치로
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VCC="$(dirname "$HERE")"
ROOT="$(dirname "$VCC")"
CH="$VCC/challenge"
RES="$HERE/results_e21"
WORK="/content/e21_work"
REPO="commaai/comma_video_compression_challenge"
SUB="tcm_online_nn"
PR=158
ARCHIVE_URL="https://github.com/wzqvip/comma_video_compression_challenge/releases/download/e21-v1/archive.zip"
ARCHIVE_SHA="885248321457eb72f48e1e1819bc655d5efc25756b979f0079d28328fac526af"
TOKEN_SHA="bb4e302afd794a98d8d20f1fbf2790e6ca427a8a1610dc48adaf173ec85aac40"
PUSH=0
[ "${1:-}" = "--push" ] && PUSH=1
mkdir -p "$RES" "$WORK"

log() { echo "[e21 $(date +%H:%M:%S)] $*" | tee -a "$RES/job.log"; }

# ---------------------------------------------------------------- 1. 챌린지 저장소 (master) + PR 제출물 + LFS 파일
if [ ! -d "$CH/.git" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 "https://github.com/$REPO.git" "$CH"
fi
git -C "$CH" fetch -q --depth 1 origin "pull/$PR/head:pr$PR" 2>/dev/null || git -C "$CH" fetch -q --depth 1 -f origin "pull/$PR/head:pr$PR"
rm -rf "$CH/submissions/$SUB"
git -C "$CH" archive "pr$PR" "submissions/$SUB" | tar -x -C "$CH"
log "챌린지 master $(git -C "$CH" rev-parse --short HEAD), PR #$PR $(git -C "$CH" rev-parse --short "pr$PR")"
for f in videos/0.mkv models/segnet.safetensors models/posenet.safetensors; do
  oid="$(git -C "$CH" show "HEAD:$f" | sed -n 's/^oid sha256://p')"
  if [ -f "$CH/$f" ] && [ "$(sha256sum "$CH/$f" | cut -d' ' -f1)" = "$oid" ]; then continue; fi
  log "LFS 받는 중: $f"
  curl -sSfL -o "$CH/$f.tmp" "https://media.githubusercontent.com/media/$REPO/master/$f"
  mv "$CH/$f.tmp" "$CH/$f"
  [ "$(sha256sum "$CH/$f" | cut -d' ' -f1)" = "$oid" ] || { log "해시 불일치: $f"; exit 1; }
done

# ---------------------------------------------------------------- 2. 공식 러너와 같은 환경 (uv sync --group cu128)
command -v uv >/dev/null || pip install -q uv
(cd "$CH" && uv sync -q --group cu128)
command -v ffmpeg >/dev/null || (apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null)
(cd "$CH" && uv run -q --group cu128 python -c "
import torch, platform
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| GPU', torch.cuda.get_device_name(0), '| CPU', platform.processor() or platform.machine())
") | tee -a "$RES/job.log"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee -a "$RES/job.log"
nproc | sed 's/^/vCPU /' | tee -a "$RES/job.log"

# ---------------------------------------------------------------- 3. 1위 archive
A="$CH/submissions/$SUB/archive.zip"
[ -f "$A" ] || curl -sSfL -o "$A" "$ARCHIVE_URL"
[ "$(sha256sum "$A" | cut -d' ' -f1)" = "$ARCHIVE_SHA" ] || { log "archive 해시 불일치"; exit 1; }
log "archive $(stat -c%s "$A") B, sha256 확인"

# ---------------------------------------------------------------- 4. 공식 평가 (unzip + inflate + 평가), 시간 측정
if [ ! -f "$RES/report.txt" ]; then
  log "evaluate.sh 시작 (T4 에서 약 18분 예상)"
  t0=$(date +%s)
  (cd "$CH" && uv run -q --group cu128 bash evaluate.sh --device cuda --submission-dir "./submissions/$SUB") > "$RES/evaluate.log" 2>&1
  t1=$(date +%s)
  cp "$CH/submissions/$SUB/report.txt" "$RES/report.txt"
  sha256sum "$CH/submissions/$SUB/inflated/0.raw" | cut -d' ' -f1 > "$RES/raw.sha256"
  echo "$((t1 - t0))" > "$RES/evaluate_seconds.txt"
  log "evaluate.sh $((t1 - t0)) s, $(grep -i 'final score' "$RES/report.txt")"
  rm -rf "$CH/submissions/$SUB/inflated" "$CH/submissions/$SUB/archive"
fi

# ---------------------------------------------------------------- 5. 토큰 맵 600장 (같은 디코더를 맵만 저장하게 한 번 더)
if [ ! -f "$RES/maps.u8.xz" ]; then
  MARCH=x86-64
  if grep -qw sse4_2 /proc/cpuinfo; then MARCH=x86-64-v2; fi
  if grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
  cc -O3 -march="$MARCH" -funroll-loops -std=c11 -ffp-contract=off -fPIC -shared -o "$WORK/tcm_row.so" "$CH/submissions/$SUB/tcm_row/tcm_row.c"
  (cd "$CH/submissions/$SUB" && uv run -q --project "$CH" --group cu128 python -c "
import sys, zipfile, e21_format
p = zipfile.ZipFile('archive.zip').read('p')
open(sys.argv[1], 'wb').write(e21_format.unpack(p)['token_stream'])
" "$WORK/tok.tcm")
  log "토큰 스트림 $(stat -c%s "$WORK/tok.tcm") B 복호화 시작"
  t0=$(date +%s)
  (cd "$CH/submissions/$SUB" && TCM_LIB="$WORK/tcm_row.so" uv run -q --project "$CH" --group cu128 \
     python e21_codec.py decode "$WORK/tok.tcm" --out "$WORK/maps.u8" --device cuda --log "$RES/decode_frames.log") > "$RES/decode.log" 2>&1
  t1=$(date +%s)
  sha="$(sha256sum "$WORK/maps.u8" | cut -d' ' -f1)"
  echo "$sha" > "$RES/maps.sha256"
  log "토큰 맵 복호화 $((t1 - t0)) s, sha256 ${sha:0:16} ($([ "$sha" = "$TOKEN_SHA" ] && echo 기대값과 같음 || echo 기대값과 다름))"
  echo "$((t1 - t0))" > "$RES/decode_seconds.txt"
  xz -T0 -9 -c "$WORK/maps.u8" > "$RES/maps.u8.xz"
  log "maps.u8.xz $(stat -c%s "$RES/maps.u8.xz") B (원본 (600,384,512) uint8)"
fi

# ---------------------------------------------------------------- 6. 요약 + push
python3 - "$RES" <<'EOF'
import json, re, sys
from pathlib import Path
res = Path(sys.argv[1])
rep = (res / "report.txt").read_text() if (res / "report.txt").exists() else ""
def num(pat):
    m = re.search(pat, rep)
    return float(m.group(1).replace(",", "")) if m else None
s = {
    "segnet": num(r"SegNet Distortion:\s*([\d.e-]+)"), "posenet": num(r"PoseNet Distortion:\s*([\d.e-]+)"),
    "bytes": num(r"file size:\s*([\d,]+)"), "final_score_line": next((l.strip() for l in rep.splitlines() if "Final score" in l), None),
    "evaluate_seconds": int((res / "evaluate_seconds.txt").read_text()) if (res / "evaluate_seconds.txt").exists() else None,
    "decode_seconds": int((res / "decode_seconds.txt").read_text()) if (res / "decode_seconds.txt").exists() else None,
    "raw_sha256": (res / "raw.sha256").read_text().strip() if (res / "raw.sha256").exists() else None,
    "maps_sha256": (res / "maps.sha256").read_text().strip() if (res / "maps.sha256").exists() else None,
}
if s["segnet"] is not None:
    s["score"] = 100 * s["segnet"] + (10 * s["posenet"]) ** 0.5 + 25 * s["bytes"] / 37_545_489
(res / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
print(json.dumps(s, indent=2, ensure_ascii=False))
EOF

if [ "$PUSH" = 1 ]; then
  cd "$ROOT"
  git add "comma_vcc/colab/results_e21"
  git commit -q -m "colab: 1위 (PR #158) T4 재현 + 토큰 맵" || true
  for i in 1 2 3 4; do git push -q origin HEAD && break || sleep $((2 ** i)); done
  log "push 완료: $(git rev-parse --short HEAD)"
fi
