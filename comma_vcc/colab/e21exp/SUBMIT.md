# 제출 안내 (직접 보고 따라 하기)

챌린지 규칙상 PR 을 여는 것, PR 설명과 공개 댓글을 쓰는 것은 직접 해야 한다 ("write full PR description and public facing comments" 금지).
이 문서는 절차만 적는다. PR 설명 문구는 들어 있지 않다.

## 0. 지금 상황 (2026-12-28 기준)

- 우리 최선: **0.088118** (T4 공식 evaluate.sh, 113,245 B, seg 0.00011876, pose 7.007e-8)
- 순위표 1위: tcm_online_nn (PR #158) 0.088 (README 표, 갱신 날짜 표시 없음). 12-16 이후 새 PR 없음
- **주의: PR #160 (darskkaa_nx, 12-16, 아직 열려 있음, 봇 평가 댓글 없음)** 이 자체 보고한 값은 seg 0.00004194, 96,386 B, 점수 0.07.
  이게 확인되면 우리 0.0881 은 1위가 아니다 (#158 은 넘는다).
- 12-20 이후 시도한 구조 변경 (토큰 맵 율-왜곡, 렌더러 재학습) 은 전부 손해라 제출물에 넣지 않았다 (NOTES.md).
- 남은 위험: 첫 공식 평가가 렌더러에서 CUDA OOM 으로 한 번 실패했다 (재시도는 통과). 1위 코드의 렌더러에서 난 것.
  `inflate.sh` 에 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 를 넣은 판으로 다시 평가해 통과했다 (4번).

## 1. 1위 (#158) 대비 바뀐 것 (PR 설명을 직접 쓸 때 참고)

| 부분 | 바뀐 것 | 효과 |
| --- | --- | --- |
| 토큰 스트림 | 같은 1위 인코더 (TCM + 온라인 CNN) 로 다시 인코드. 파라미터 `lr=20→22`, off 마스크에서 문맥 24 켜기 | 96,928 → 96,808 B. 디코드된 토큰 맵은 똑같다 (sha bb4e302a…) |
| carrier (pose knob) | 600쌍 × 9 knob 을 평가 경로 (디더 → uint8 → bilinear 축소 → PoseNet) 로 다시 맞춤. tz 간격 ×2, 모든 쌍 정확 경로 탐욕 재조정 (pose_knobs.py) | 4,248 → 4,187 B, pose 7.795e-8 → 7.007e-8 |
| `driver_cp3.py` | `EXPECT_CARRIER = 4248 → 4187` (carrier 크기 확인 상수) 한 줄 | 디코더 동작은 그대로 |
| `inflate.sh` | `export PYTORCH_CUDA_ALLOC_CONF=...expandable_segments:True` 한 줄 | 수치 그대로, GPU 메모리 단편화 OOM 완화 |
| 렌더러 | 그대로 | seg 0.00011876 그대로 |

디코더 쪽은 인코더 파라미터를 스트림 헤더에서 읽으므로 `lr`·off 마스크가 바뀌어도 코드 수정이 없다.
PR #158 코드는 MIT 라이선스다. 폴더의 `NOTICE.txt` 를 지우지 말고, 1위 코드 위에 만든 것임을 밝힌다.

## 2. 받을 파일

`night15.sh` 가 평가한 폴더를 그대로 묶어 `results/final/` 에 커밋해 두었다.

```
comma_vcc/colab/e21exp/results/final/e21_m24lr22x/
  archive.zip            ← 113,245 B. PR 에 첨부 (저장소에는 넣지 않음, .gitignore 대상)
  report.txt             ← PR 템플릿에 붙여 넣을 평가 결과
  inflate.sh, *.py, tcm_row/ ...   ← 제출 코드 (1위 코드 + 위 두 줄)
  encoder_params_used.txt  ← 실제 토큰을 만든 인코더 값 (참고용)
```

## 3. 절차

### 3-1. 포크와 브랜치
1. GitHub 에서 `commaai/comma_video_compression_challenge` 를 Fork.
2. 내 컴퓨터에서:
   ```bash
   git clone https://github.com/<내아이디>/comma_video_compression_challenge.git
   cd comma_video_compression_challenge
   git checkout -b <제출이름>
   ```

### 3-2. 제출 폴더 넣기
1. 제출 이름을 정한다 (예: `<내아이디>_tcm_refit`). 폴더 이름 = PR 템플릿의 submission name 과 정확히 같아야 한다.
2. 복사:
   ```bash
   cp -r <i-playground>/comma_vcc/colab/e21exp/results/final/e21_m24lr22x submissions/<제출이름>
   ```
3. `archive.zip`, `report.txt` 는 커밋하지 않는다 (.gitignore 가 막는다). `git status` 로 확인.
4. 폴더 안 문서 (`README.md`, `NOTICE.txt`) 는 1위 것이다. 크레딧 줄과 내가 바꾼 점은 **직접** 적는다.
   `CLAUDE_CHANGES.md` 처럼 1위가 남긴 파일은 그대로 두거나 직접 판단해서 정리한다.

### 3-3. (권장) 직접 다시 평가해 보기 — Colab T4
제출 전 내 손으로 한 번 돌려 본다 (약 20분, 공식 러너와 같은 T4).
```bash
# Colab 셀 (런타임: T4 GPU)
!git clone https://github.com/<내아이디>/comma_video_compression_challenge.git ch && cd ch && git checkout <제출이름>
%cd ch
!sudo apt-get -qq install -y git-lfs ffmpeg && git lfs install && git lfs pull
!pip -q install uv && uv sync -q --group cu128
# archive.zip 을 submissions/<제출이름>/ 에 업로드한 뒤:
!uv run --group cu128 bash evaluate.sh --device cuda --submission-dir ./submissions/<제출이름>
!cat submissions/<제출이름>/report.txt
```
확인할 것: `Submission file size: 113,245 bytes`, `SegNet Distortion: 0.00011876`, 끝까지 에러 없이 (특히 OOM 없이) 30분 안.

### 3-4. 커밋과 푸시
```bash
git add submissions/<제출이름>
git commit -m "<직접 쓰기>"
git push -u origin <제출이름>
```

### 3-5. PR 열기
1. GitHub 에서 내 포크 → "Compare & pull request" → base: `commaai/comma_video_compression_challenge` `master`.
2. 템플릿 항목을 **직접** 채운다:
   - submission name: 폴더 이름 그대로
   - archive.zip: PR 설명 칸에 파일을 끌어다 놓아 첨부. 생긴 링크가 `curl -L <링크> -o a.zip` 으로 받아지는지 확인
   - report.txt: 파일 내용 붙여 넣기
   - GPU 필요: yes (디코드가 CUDA 에서 돈다)
   - compression script: 1위 `compress.sh` 만으로는 이 carrier 와 토큰이 재현되지 않는다 (carrier 는 pose_knobs.py 로 재조정, 토큰은 바뀐 파라미터).
     넣을지, 어떻게 설명할지 직접 결정
   - competitive / innovative, additional comments: 직접 쓰기 (위 1번 표 참고)
3. 제출 후 github-actions 봇이 평가 댓글을 단다. 점수·크기가 report.txt 와 같은지 본다.
   OOM 으로 실패하면 그 로그를 보고 다시 판단한다.

## 4. OOM 완화판 결과 (2026-12-20 03:55 UTC, T4 공식 evaluate.sh)

- `inflate.sh` 12번째 줄: `export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"`
- 결과: **통과**. 113,245 B, SegNet 0.00011876, PoseNet 0.00000007 (정확값 7.007e-8), 토큰 sha256 bb4e302a… OK
- 시간: 디코드 1,038 s, 전체 1,113 s (줄 없는 판 2차 969 s, 예전 평가들 974–1,070 s). 한도 1,800 s 까지 약 690 s 여유
- 점수: 0.088118 (봇 표시는 0.09 로 반올림)
- **채택**: 이 판을 제출한다. OOM 은 가끔 나는 것이라 한 번 통과로 다 막았다고 단정은 못 하지만,
  실패 로그의 원인 ("reserved but unallocated" 6.25 GiB = 메모리 단편화) 을 바로 겨냥하는 설정이고 수치에는 영향이 없다.
- 폴더: `results/final/e21_m24lr22x/` (평가한 그대로)
  - `archive.zip` sha256 `aa1232d130a652734b095710a778d53a1d714e97c6bd83cb80abf31e1c6b69a8`
    (안의 carrier = results/carrier_tz2y.bin, 토큰 = results/tokens_m24lr22.tcm 과 바이트 단위로 같음을 확인)
  - `driver_cp3.py` 54번째 줄 `EXPECT_RENDERER, EXPECT_CARRIER = 12141, 4187`
  - `encoder_params.txt` 는 1위 원본 (lr=20) 그대로, 실제 토큰을 만든 값은 `encoder_params_used.txt` (lr=22, off=35196295028096)
- 이 폴더를 3-2 단계에서 그대로 복사하면 된다. 줄 없는 판을 원하면 `inflate.sh` 12번째 줄만 지운다 (2차 평가 통과, 969 s).
