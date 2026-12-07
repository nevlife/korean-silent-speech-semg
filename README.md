# 무음발화 sEMG 한국어 60단어 분류

5채널 얼굴 근전도(sEMG) 신호로 소리 없이 발화한 한국어 단어 60개를 분류한다. 최종 모델은 InceptionTime, Mantis-8M 미세조정, 리만 분류기의 앙상블이고, 테스트 정확도는 94.74%(475개)다. 방법과 결과는 발표자료에 있다. 이 문서는 결과를 다시 만드는 방법만 다룬다.

## 폴더 구성

```text
run_all.sh               전체 실행: 정제 → 누수 검사 → 개발 교차검증 → 앙상블 선택 → 최종 학습 → 테스트 평가
run_final_only.sh        고정된 앙상블 구성으로 최종 학습과 테스트 평가
run_predict_only.sh      저장된 가중치로 테스트 예측과 평가 (학습 없음)
src/
  data.py                파일 읽기 (마지막 측정 구간 추출)
  prepare.py             정제와 분할 → data/meta.csv
  verify_leakage.py      개발과 테스트 사이 누수 검사
  common.py              공통 경로, 분할, 지표, 시드
  inception.py           InceptionTime
  mantis_ft.py           Mantis-8M 미세조정 (.venv-tsfm에서 실행)
  riemann.py             리만 분류기
  ensemble_select.py     개발 데이터로 앙상블 조합과 Temperature 선택
  evaluate.py            고정된 앙상블로 테스트 평가
  near_dup_check.py      개발과 테스트 사이 근사 중복 검사 (선택)
  mcnemar_test.py        앙상블과 구성 모델의 McNemar 검정 (선택)
frozen/
  ensemble_choice_FROZEN.json    테스트 평가 전에 고정한 앙상블 구성과 Temperature
  expected_test_results.json     기대 결과
weights/                 최종 모델 가중치 (InceptionTime 5개, Mantis-8M 3개)
data/meta.csv            파일마다 사용 여부, 제외 사유, 분할
```

## 환경

| 항목 | 값 |
| --- | --- |
| OS, GPU | Linux, NVIDIA RTX 4070 SUPER (driver 580.178.04) |
| Python | 3.12.3 |
| 주요 라이브러리 | torch 2.15.0 (CUDA 13.2), scikit-learn 1.9.1, pyriemann 0.12, mantis-tsfm 1.1.0 |
| 사전학습 가중치 | HuggingFace `paris-noah/Mantis-8M`, revision `bc7d5ab40c02133386a28e2c127f35c17c86901d`. 처음 실행할 때 내려받는다 |

Mantis는 다른 라이브러리와 의존성이 충돌해서 가상환경을 두 개 쓴다.

```bash
uv venv .venv -p 3.12      && uv pip install -p .venv      -r requirements.lock.txt
uv venv .venv-tsfm -p 3.12 && uv pip install -p .venv-tsfm -r requirements-tsfm.lock.txt
```

## 데이터

과제에서 받은 `segments.zip`을 `dataset/segments.zip`에 둔다. 실행 스크립트가 `data/segments/`에 압축을 푼다. `mukmul_15`의 CRC 오류와 `mukmul_16` 추출 실패는 원본 압축 파일의 문제이며, 이 두 파일은 사용하지 않는다.

## 실행

저장소 루트에서 실행한다.

| 명령 | 하는 일 | 시간 |
| --- | --- | --- |
| `./run_all.sh` | 정제부터 테스트 평가까지 전체 | 약 1.5시간 |
| `./run_final_only.sh` | 고정된 앙상블 구성으로 최종 학습과 테스트 평가 | 약 25분 |
| `./run_predict_only.sh` | `weights/`의 가중치로 예측과 평가 | 약 2분 |

`python src/...`를 직접 실행할 때도 저장소 루트에서 실행한다. 경로는 모두 루트 기준 상대경로다.

## 결과 확인

```bash
cmp results/final/test_results.json frozen/expected_test_results.json
```

`results/final/test_results.json`에는 정확도, 균형 정확도, Macro F1, Cohen's κ, Top-3/5 정확도, 로그 손실, 부트스트랩 95% 신뢰구간, 단어별 F1, 자주 혼동한 단어 쌍이 들어 있다. 혼동행렬 그림은 `results/final/confusion_test.png`다.

## 재현성

- 시드: 교차검증 fold k는 k. InceptionTime은 교차검증 100·s+k, 최종 1000+s(s = 0–4). Mantis는 교차검증 k, 1000+k, 2000+k, 최종 0, 1000, 2000.
- cuDNN deterministic 모드를 사용한다.
- 위 환경에서 `run_all.sh`와 `run_predict_only.sh`의 결과가 `frozen/expected_test_results.json`과 바이트 단위로 같음을 확인했다. 교차검증 예측과 테스트 예측도 원본과 같았다. `run_final_only.sh`는 따로 실행하지 않았고, `run_all.sh`의 최종 학습 단계와 같은 명령을 실행한다.
- GPU 종류나 드라이버가 다르면 부동소수점 연산 순서가 달라져 학습 결과가 조금 달라질 수 있다. 그 경우 `./run_predict_only.sh`로 저장된 가중치의 결과를 확인한다.

## 개발 도구

포매터와 린터는 pre-commit으로 실행한다(ruff-format, flake8, shellcheck, markdownlint).

```bash
pipx install pre-commit && pre-commit install
pre-commit run --all-files
```
