#!/usr/bin/env bash
# 대기열 파일의 변형을 차례로 돌린다 (Colab VM). 줄마다 "NAME 인자 ..." (인자는 run_variant.sh 와 같음, 공백 없이).
#   FRAMES=200 bash queue_run.sh list.txt
set -uo pipefail
cd /content/e21
while read -r name args; do
  [ -z "$name" ] && continue
  [ -f "var/$name/result.json" ] && continue
  # shellcheck disable=SC2086
  bash run_variant.sh "$name" $args || echo "{\"name\": \"$name\", \"error\": 1}"
done < "$1"
echo "QUEUE_DONE $1"; touch "/content/e21/$(basename "$1" .txt).done"
