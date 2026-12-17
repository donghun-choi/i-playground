#!/usr/bin/env bash
# 야간 5 (Colab VM): 야간 4 가 끝나면 가장 마지막 라운드 carrier 로 공식 평가
cd /content/e21
while [ ! -f night4.done ]; do sleep 20; done
CAR=$(ls pk_2x/carrier_r*.bin | sort | tail -1)
bash make_sub.sh tz2x "/content/e21/$CAR" > sub_tz2x.out 2>&1
echo NIGHT5_DONE > night5.done
