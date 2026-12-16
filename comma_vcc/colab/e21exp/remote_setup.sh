#!/usr/bin/env bash
# Colab VM 준비 (colab CLI 로 올려서 실행): 공식 러너 환경 + PR #158 (tcm_online_nn, MIT) 코드 + 토큰 맵.
# 외부 코드: PR #158 의 tcm_row.c 를 컴파일하고, 이후 run_variant.sh 가 그 인코더를 돌린다.
#   bash remote_setup.sh            (/content/e21/maps.u8.xz 가 먼저 올라와 있어야 한다)
set -euo pipefail
E=/content/e21
CH=/content/challenge
REPO=commaai/comma_video_compression_challenge
TOKEN_SHA=bb4e302afd794a98d8d20f1fbf2790e6ca427a8a1610dc48adaf173ec85aac40
mkdir -p "$E"
[ -d "$CH/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 "https://github.com/$REPO.git" "$CH"
git -C "$CH" fetch -q --depth 1 -f origin pull/158/head:pr158
rm -rf "$E/base" && mkdir -p "$E/base"
git -C "$CH" archive pr158 submissions/tcm_online_nn | tar -x -C "$E/base" --strip-components=2
for f in videos/0.mkv models/segnet.safetensors models/posenet.safetensors; do   # LFS (평가용)
  oid="$(git -C "$CH" show "HEAD:$f" | sed -n 's/^oid sha256://p')"
  if [ -f "$CH/$f" ] && [ "$(sha256sum "$CH/$f" | cut -d' ' -f1)" = "$oid" ]; then continue; fi
  curl -sSfL -o "$CH/$f.tmp" "https://media.githubusercontent.com/media/$REPO/master/$f" && mv "$CH/$f.tmp" "$CH/$f"
  [ "$(sha256sum "$CH/$f" | cut -d' ' -f1)" = "$oid" ] || { echo "해시 불일치: $f" >&2; exit 1; }
done
command -v uv >/dev/null || pip install -q uv
(cd "$CH" && uv sync -q --group cu128)
MARCH=x86-64
grep -qw sse4_2 /proc/cpuinfo && MARCH=x86-64-v2
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo && MARCH=x86-64-v3
cc -O3 -march="$MARCH" -funroll-loops -std=c11 -ffp-contract=off -fPIC -shared -o "$E/tcm_row.so" "$E/base/tcm_row/tcm_row.c"
[ -f "$E/maps.u8" ] || xz -dc "$E/maps.u8.xz" > "$E/maps.u8"
[ "$(sha256sum "$E/maps.u8" | cut -d' ' -f1)" = "$TOKEN_SHA" ] || { echo "토큰 맵 해시 불일치" >&2; exit 1; }
"$CH/.venv/bin/python" -c "import torch; print('setup OK', torch.__version__, torch.cuda.get_device_name(0))"
