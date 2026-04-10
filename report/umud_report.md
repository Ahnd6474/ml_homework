# UMUD Challenge Report

## 1. 문제 정의

이번 프로젝트는 Kaggle의 `UMUD Challenge: Muscle Architecture in Ultrasound Data` 문제를 대상으로 했다. 실제 대회 데이터를 확인한 결과 일반적인 `train.csv` 형태가 아니라, 학습용 초음파 이미지와 바이너리 마스크가 제공되는 구조였다. 따라서 마스크에서 기하 정보를 추출해 회귀 타깃을 만들고, 그 타깃을 예측하는 비전 트랜스포머 회귀 모델을 학습했다.

최종 예측 타깃은 다음 3개이다.

- muscle thickness
- pennation angle
- fascicle length

## 2. 데이터 처리 및 EDA

EDA는 `python run_eda.py --config configs/umud_mt_deit_small.yaml` 및 `python run_eda.py --config configs/umud_pa_fl_deit_small.yaml` 명령으로 재현 가능하게 만들었다. 스크립트는 데이터 개수, 결측치, 타깃 통계, 히스토그램, 상관관계, 샘플 해상도 요약을 자동 생성한다.

학습용 라벨은 `python scripts/prepare_umud_dataset.py`로 생성했다. 이 과정에서:

- `apo mask`의 두 선 성분을 검출해 muscle thickness를 계산
- `fasc mask`의 흰 선분들을 합쳐 fascicle 방향과 길이를 계산
- 원본 fascicle 영상에서 aponeurosis 선을 추가 검출해 pennation angle을 근사

하는 방식을 사용했다.

## 3. 모델링 전략

이번 과제는 사용자가 요청한 대로 비전 트랜스포머 기반으로 구성했다. 백본은 Facebook 공개 소형 모델인 `facebook/deit-small-patch16-224`를 사용했다.

선정 이유는 다음과 같다.

- 소형 모델이라 메모리 부담이 비교적 낮다.
- ImageNet 사전학습 가중치를 바로 활용할 수 있다.
- ViT 계열이라 전역 문맥 정보를 활용할 수 있다.

모델 구조는 다음과 같다.

- 입력 이미지를 224x224로 정규화
- DeiT-Small backbone 통과
- CLS 토큰 특징 추출
- LayerNorm, Dropout, MLP 회귀 헤드
- `mt_mm`용 단일 타깃 회귀 모델 1개
- `pa_deg`, `fl_mm`용 2타깃 회귀 모델 1개

학습 전략은 다음과 같다.

- 3-Fold 교차검증
- 초반 1 epoch backbone freeze
- AdamW optimizer
- cosine decay scheduler with warmup
- SmoothL1Loss
- gradient clipping

## 4. 재현 방법

```bash
python -m pip install -r requirements.txt
python scripts/download_kaggle_data.py
python scripts/prepare_umud_dataset.py
python run_eda.py --config configs/umud_mt_deit_small.yaml
python run_eda.py --config configs/umud_pa_fl_deit_small.yaml
python run_train.py --config configs/umud_mt_deit_small.yaml
python run_train.py --config configs/umud_pa_fl_deit_small.yaml
python run_predict.py --config configs/umud_mt_deit_small.yaml
python run_predict.py --config configs/umud_pa_fl_deit_small.yaml
python scripts/build_submission.py
python scripts/build_report_pdf.py
```

## 5. 한계와 가정

마스크에서 만든 라벨은 공식 정답이 아니라 기하 추출 기반의 pseudo label이다. 따라서 실제 리더보드 최적화 기준에서는 오차가 누적될 수 있다. 특히:

- fascicle 영상에서 aponeurosis 선 검출 실패 시 근사식 fallback 사용
- `mm per pixel`을 상수로 근사
- pennation angle 정의를 영상 기반으로 근사

라는 한계가 있다.

## 6. AI 사용 내역

본 프로젝트에서는 AI를 코드 구조 설계, 보고서 초안 작성, 실험 파이프라인 구성에 사용했다. 상세 내역은 `report/ai_usage_log.md`와 `prompts/full_prompt_log.md`에 정리했다.

## 7. 참고 자료

- Kaggle competition: https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data
- Hugging Face model card: https://huggingface.co/facebook/deit-small-patch16-224
- DeiT paper: https://arxiv.org/abs/2012.12877
