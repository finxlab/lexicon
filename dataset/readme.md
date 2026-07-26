# Dataset 모듈 설명

## 개요
이 모듈은 FVQ-VAE 프로젝트에서 사용되는 금융 시계열 데이터를 처리하기 위한 데이터셋 클래스와 유틸리티 함수들을 제공합니다.

## 데이터 구조
Handler로 감싸진 데이터는 다음과 같은 순서로 컬럼이 구성됩니다:
```
[feature, label]
```
- `feature`: Alpha158 기본 특성 데이터 (가격, 거래량, 기술적 지표 등)
- `label`: 예측 대상이 되는 미래 수익률 (RET_1D..RET_{H}D)

## 주요 클래스 및 함수

### DailyBatchSamplerRandom
날짜별로 데이터를 배치 단위로 샘플링하는 클래스입니다.

**특징:**
- 각 날짜의 모든 주식 데이터를 하나의 배치로 처리
- `shuffle` 옵션으로 날짜 순서를 무작위화 가능
- 시계열 데이터의 시간적 순서를 보장하면서도 효율적인 배치 처리

**매개변수:**
- `data_source`: 데이터셋 객체
- `shuffle`: 날짜 순서를 섞을지 여부 (기본값: False)

### init_data_loader
데이터로더를 초기화하는 함수입니다.

**매개변수:**
- `handler`: 데이터셋 핸들러 객체
- `shuffle`: 배치 순서를 섞을지 여부
- `num_workers`: 데이터 로딩에 사용할 워커 수 (기본값: 0)
- `index`: 인덱스 정보도 함께 반환할지 여부 (기본값: False)

**반환값:**
- `index=False`: `(data_loader, num_batches_per_epoch)`
- `index=True`: `(data_loader, handler, num_batches_per_epoch)`

**주요 기능:**
- 모든 데이터를 자동으로 float 타입으로 변환
- GPU 메모리 효율성을 위한 `pin_memory=True` 설정

## 유틸리티 함수

### calc_ic(pred, label)
예측값과 실제값 간의 상관계수를 계산합니다.
- **반환값**: `(IC, RIC)` - Pearson 상관계수와 Spearman 순위 상관계수

### zscore(x)
Z-score 정규화를 수행합니다.
- 평균을 빼고 표준편차로 나누어 표준화

### drop_extreme(x)
극값을 제거하는 마스크를 생성합니다.
- 상위 2.5%와 하위 2.5% 값을 제외
- **반환값**: `(mask, filtered_data)`

### drop_na(x)
결측값(NaN)을 제거하는 마스크를 생성합니다.
- **반환값**: `(mask, filtered_data)`

### drop_duplicates(x, tolerance=1e-10)
시계열 데이터에서 완전히 동일한 행을 가진 주식을 감지합니다.

**매개변수:**
- `x`: 입력 텐서 (N, T, F) 형태
  - N: 주식 수
  - T: 시계열 길이 (예: 8일)
  - F: 특성 차원 (예: 221개 특성)
- `tolerance`: 부동소수점 비교 허용 오차

**반환값:**
- `mask`: 중복이 없는 주식은 True, 중복이 있으면 False

**동작 원리:**
1. 각 행에 대해 가중치 기반 해시값 계산
2. 주식별로 해시값을 정렬하여 중복 검사
3. 하나라도 중복된 행이 있으면 해당 주식 전체를 제외

## 사용 예시

```python
# 데이터로더 초기화
data_loader, num_batches = init_data_loader(
    handler=my_dataset_handler,
    shuffle=True,
    num_workers=4
)

# 배치 데이터 처리
for batch_data in data_loader:
    # batch_data는 [feature, label] 순서로 구성됨
    features = batch_data[:, :, :feature_dim]
    labels = batch_data[:, :, -label_dim:]

    # 모델 학습/추론 수행
    ...
```

## 주의사항

1. **데이터 순서**: Handler로 감싸진 데이터는 반드시 `[feature, label]` 순서로 구성되어야 합니다.

2. **메모리 효율성**: 대용량 데이터 처리 시 `num_workers`와 `pin_memory` 설정을 적절히 조정하세요.

3. **시간적 순서**: `DailyBatchSamplerRandom`은 날짜 내에서는 순서를 보장하지만, 날짜 간 순서는 `shuffle` 옵션에 따라 달라집니다.

4. **데이터 품질**: 극값 제거, 결측값 처리, 중복 제거 등의 전처리 함수를 적절히 활용하여 데이터 품질을 관리하세요.
