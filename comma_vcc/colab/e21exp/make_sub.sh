#!/usr/bin/env bash
# (Colab VM) 1위 archive 의 carrier 만 바꿔 새 제출 폴더를 만들고 공식 evaluate.sh 를 돌린다.
#   bash make_sub.sh NAME CARRIER_BIN [TOKEN_STREAM] [TOKEN_MAP]   → /content/e21/sub_NAME/{report.txt,evaluate.log}
# TOKEN_STREAM: e21_codec.py encode 출력 (.tcm). 없으면 1위 토큰 스트림 그대로.
# TOKEN_MAP: 그 스트림을 만든 토큰 맵 (원래 맵과 다를 때만) → driver_cp3.py 의 EXPECT_TOKEN (sha256 확인용 상수) 를 바꾼다.
# 디코더 변경은 driver_cp3.py 의 확인용 상수 (EXPECT_CARRIER, EXPECT_TOKEN) 뿐.
set -euo pipefail
NAME=$1; CAR=$2; TOK=${3:-}
E=/content/e21; CH=/content/challenge; SUB=e21_$NAME; D=$CH/submissions/$SUB
rm -rf "$D"; mkdir -p "$D"; cp -r "$E/base/." "$D/"; rm -rf "$D/__pycache__"
NC=$(stat -c%s "$CAR")
REND=${REND:-}   # 환경변수: 바꿀 렌더러 (1위 형식 .bin, renderer_grow.py 출력). 없으면 1위 렌더러
NR=12141; [ -n "$REND" ] && NR=$(stat -c%s "$REND")
sed -i "s/^EXPECT_RENDERER, EXPECT_CARRIER = 12141, 4248/EXPECT_RENDERER, EXPECT_CARRIER = $NR, $NC/" "$D/driver_cp3.py"
grep -q "EXPECT_RENDERER, EXPECT_CARRIER = $NR, $NC" "$D/driver_cp3.py"
TOKMAP=${4:-}
if [ -n "$TOKMAP" ]; then
  TSHA=$(sha256sum "$TOKMAP" | cut -d' ' -f1)
  sed -i "s/^EXPECT_TOKEN = \".*\"/EXPECT_TOKEN = \"$TSHA\"/" "$D/driver_cp3.py"
  grep -q "^EXPECT_TOKEN = \"$TSHA\"" "$D/driver_cp3.py"
fi
cd "$D" && "$CH/.venv/bin/python" - "$E/archive.zip" "$CAR" "$D/archive.zip" "$TOK" "$REND" <<'PY'
import sys, e21_format as F
p = F.unpack(F.read_archive(sys.argv[1]))
car = open(sys.argv[2], 'rb').read()
if len(sys.argv) > 4 and sys.argv[4]:
    p['token_stream'] = open(sys.argv[4], 'rb').read()
if len(sys.argv) > 5 and sys.argv[5]:
    p['renderer'] = open(sys.argv[5], 'rb').read()
F.write_archive(sys.argv[3], F.pack(p['renderer'], car, p['token_stream'], nn=bool(p['flags'] & F.FLAG_NN)))
q = F.unpack(F.read_archive(sys.argv[3]))
assert q['carrier'] == car and q['renderer'] == p['renderer'] and q['token_stream'] == p['token_stream']
print('archive', __import__('os').path.getsize(sys.argv[3]), 'B, renderer', len(p['renderer']), 'carrier', len(car), 'token', len(p['token_stream']))
PY
mkdir -p "$E/sub_$NAME"; t0=$(date +%s)
(cd "$CH" && uv run -q --group cu128 bash evaluate.sh --device cuda --submission-dir "./submissions/$SUB") > "$E/sub_$NAME/evaluate.log" 2>&1 || true
t1=$(date +%s)
cp "$D/report.txt" "$E/sub_$NAME/report.txt" 2>/dev/null || true
echo "$((t1 - t0))" > "$E/sub_$NAME/seconds.txt"
rm -rf "$D/archive"; [ "${KEEP_INFLATED:-1}" = 1 ] || rm -rf "$D/inflated"   # errmap.py 가 inflated 를 쓴다
echo "SUB_DONE $NAME $((t1 - t0))s"; tail -5 "$E/sub_$NAME/report.txt" 2>/dev/null || tail -20 "$E/sub_$NAME/evaluate.log"
