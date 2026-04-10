# UMUD Challenge DeiT-Small Baseline

`UMUD Challenge: Muscle Architecture in Ultrasound Data` 대회를 위한 PyTorch 기반 프로젝트입니다.  
Facebook 공개 비전 트랜스포머 체크포인트인 `facebook/deit-small-patch16-224`를 백본으로 사용했고, 실제 대회 데이터 구조에 맞춰 마스크에서 기하 라벨을 추출한 뒤 회귀 학습을 수행합니다.

## 핵심 구성

- `DeiT-Small` 백본 + 회귀 헤드
- K-Fold 학습
- 다중 타깃 회귀 점수 계산(`MAE`, `RMSE`)
- EDA 자동화 스크립트
- 제출 파일 생성 스크립트
- 보고서 Markdown + PDF 생성 스크립트
- AI 사용 내역 공개 파일 포함

## 빠른 시작

### 1. 의존성 설치

```bash
python -m pip install -r requirements.txt
```

### 2. Kaggle 데이터 다운로드

```bash
python scripts/download_kaggle_data.py
```

### 3. 학습용 CSV 생성

```bash
python scripts/prepare_umud_dataset.py
```

### 4. EDA 실행

```bash
python run_eda.py --config configs/umud_mt_deit_small.yaml
python run_eda.py --config configs/umud_pa_fl_deit_small.yaml
```

### 5. 학습

```bash
python run_train.py --config configs/umud_mt_deit_small.yaml
python run_train.py --config configs/umud_pa_fl_deit_small.yaml
```

### 6. 예측 및 제출 파일 생성

```bash
python run_predict.py --config configs/umud_mt_deit_small.yaml
python run_predict.py --config configs/umud_pa_fl_deit_small.yaml
python scripts/build_submission.py
```

### 7. 보고서 PDF 생성

```bash
python scripts/build_report_pdf.py
```

## 데이터 관련 가정

실제 다운로드 결과 학습용 정답 CSV는 제공되지 않았고, 아래 구조로 제공됩니다.

- `apo_imgs_v1` + `apo_masks_v1`
- `fasc_imgs_v1` + `fasc_masks_v1`
- `test_images_v2`

따라서 `scripts/prepare_umud_dataset.py`가 다음 라벨을 자동 생성합니다.

- `mt_mm`: aponeurosis 마스크 두 선 사이 평균 거리 기반
- `pa_deg`: fascicle 마스크 각도와 영상에서 검출한 aponeurosis 각도 차이 기반
- `fl_mm`: fascicle 선 길이 기반

## 참고 링크

- Kaggle 대회: https://www.kaggle.com/competitions/umud-challenge-muscle-architecture-in-ultrasound-data
- DeiT 모델: https://huggingface.co/facebook/deit-small-patch16-224
