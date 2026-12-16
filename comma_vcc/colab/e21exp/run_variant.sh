#!/usr/bin/env bash
# 토큰 스트림 인코더 (PR #158 e21_codec.py) 변형 하나를 돌려 크기를 잰다. Colab VM 에서 실행.
#   bash run_variant.sh NAME [sed 식 ...]        예) bash run_variant.sh sched30 's/^SCHED = .*/SCHED = (30, 15, 10)/'
# sed 식은 변형 디렉터리의 e21_codec.py 에 차례로 적용된다 (없으면 원본 그대로 = 기준선).
# 결과: /content/e21/var/NAME/{out.tcm, enc.log, run.log, result.json}.  FRAMES 환경변수로 장 수 (기본 600).
set -euo pipefail
E=/content/e21
NAME="${1:?NAME}"; shift
V="$E/var/$NAME"
mkdir -p "$E/var" && rm -rf "$V" && cp -r "$E/base" "$V"
for expr in "$@"; do sed -i -E "$expr" "$V/e21_codec.py"; done
diff -u "$E/base/e21_codec.py" "$V/e21_codec.py" > "$V/patch.diff" || true
t0=$(date +%s)
(cd "$V" && TCM_LIB="$E/tcm_row.so" /content/challenge/.venv/bin/python e21_codec.py encode --frames "${FRAMES:-600}" \
   --tokens "$E/maps.u8" --params encoder_params.txt --out out.tcm --log enc.log --device cuda) > "$V/run.log" 2>&1
t1=$(date +%s)
python3 - "$V" "$NAME" "$((t1 - t0))" <<'EOF'
import json, os, sys
v, name, sec = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = {"name": name, "bytes": os.path.getsize(f"{v}/out.tcm"), "seconds": sec, "frames": int(os.environ.get("FRAMES", "600"))}
json.dump(r, open(f"{v}/result.json", "w"))
print(json.dumps(r))
EOF
