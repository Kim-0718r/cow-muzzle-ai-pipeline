# Cow Muzzle AI Pipeline

소 사진을 업로드하면 YOLOv8m-OBB로 비문 위치를 회전 박스로 찾고, crop된 비문 이미지를 DINOv2 embedding으로 변환한 뒤 FAISS에서 유사 벡터를 검색합니다. 검색된 `cow_id` 목록은 PostgreSQL 조회로 넘겨 소 정보를 반환합니다.

## 담당 범위

```text
image upload
  -> YOLOv8m-OBB muzzle detection
  -> crop muzzle region
  -> DINOv2 embedding
  -> FAISS top-k vector search
  -> PostgreSQL cow lookup
  -> API response
```

## 실행 준비

이 프로젝트는 Python 3.11 사용을 권장합니다. Python 3.14에서는 `torch`, `faiss-cpu`, `numpy` 같은 AI 라이브러리 설치가 실패할 수 있습니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

`.env`에서 아래 값을 실제 환경에 맞게 수정하세요.

- `YOLO_MODEL_PATH`: 학습된 YOLOv8m-OBB 비문 검출 모델 경로
- `FAISS_INDEX_PATH`: 등록된 소 embedding으로 만든 FAISS index 경로
- `FAISS_IDS_PATH`: FAISS row 순서와 매칭되는 `cow_id` 배열 `.npy`
- `DATABASE_URL`: PostgreSQL 연결 문자열

## 전체 작업 순서

### 0. 데이터셋 확인

Roboflow에서 받은 YOLO OBB 데이터셋이 올바른 구조인지 먼저 확인합니다.

```bash
python3 scripts/check_dataset.py
```

정상이면 split별 이미지/라벨 개수와 함께 `Dataset looks valid for YOLO OBB training.`가 출력됩니다.

### 1. YOLO OBB 데이터셋 넣기

비문 위치 검출 학습 데이터는 아래 위치에 넣습니다.

```text
datasets/muzzle_yolo/
  images/train/
  images/val/
  labels/train/
  labels/val/
```

이미지와 라벨 파일명은 같아야 합니다.

```text
datasets/muzzle_yolo/images/train/cow_001.jpg
datasets/muzzle_yolo/labels/train/cow_001.txt
```

라벨은 YOLO OBB 형식입니다.

```text
0 x1 y1 x2 y2 x3 y3 x4 y4
```

class는 하나만 씁니다.

```text
0 = muzzle
```

### 2. YOLOv8m-OBB 학습

로컬 맥북에서 빠른 동작 확인만 할 때:

```bash
python3 scripts/train_yolo.py --smoke
```

서버 컴퓨터에서 제대로 학습할 때:

```bash
python3 scripts/train_yolo.py \
  --model yolov8m-obb.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 8 \
  --device 0
```

학습이 끝나면 보통 아래 위치에 best weight가 생깁니다.

```text
runs/muzzle/yolov8m_obb/weights/best.pt
```

이 파일을 `models/yolov8m_muzzle_best.pt`로 복사하거나 `.env`의 `YOLO_MODEL_PATH`를 해당 경로로 바꿉니다.

```env
YOLO_MODEL_PATH=./runs/muzzle/yolov8m_obb/weights/best.pt
```

학습된 모델이 이미지 한 장에서 비문을 찾고 crop하는지 먼저 확인할 수 있습니다.

```bash
python3 scripts/test_yolo_obb_crop.py \
  --image ./datasets/muzzle_yolo/images/test/your_test_image.jpg \
  --output ./data/crops/test_obb_crop.jpg
```

### 2-1. 등록용 이미지 대량 crop

서버에서 학습한 `best.pt`가 준비되면, 등록할 소 원본 사진들을 한 번에 crop합니다.

```bash
python3 scripts/batch_crop_enrolled.py \
  --input ./data/raw_enroll_images \
  --output ./data/enrolled_crops \
  --model ./runs/muzzle/yolov8m_obb/weights/best.pt
```

입력 파일명 앞부분은 PostgreSQL의 `cow_id`와 맞추는 것을 권장합니다.

```text
data/raw_enroll_images/1001_front.jpg
data/raw_enroll_images/1002_front.jpg
```

crop 결과:

```text
data/enrolled_crops/1001_front_muzzle.jpg
data/enrolled_crops/1002_front_muzzle.jpg
```

### 3. 등록할 소 비문 crop 준비

FAISS는 “이미 등록된 소들의 비문 crop”이 있어야 검색할 수 있습니다. 등록용 crop 이미지는 아래 폴더에 넣습니다.

```text
data/enrolled_crops/
```

파일명 앞부분은 PostgreSQL의 `cow_id`와 같게 둡니다.

```text
data/enrolled_crops/1001_front.jpg
data/enrolled_crops/1002_front.jpg
```

### 4. FAISS 인덱스 생성

```bash
python3 scripts/build_faiss_index.py \
  --input ./data/enrolled_crops \
  --output-index ./data/faiss/cow_muzzle.index \
  --output-ids ./data/faiss/cow_ids.npy
```

FAISS 검색만 따로 확인하려면:

```bash
python3 scripts/test_faiss_search.py \
  --image ./data/enrolled_crops/1001_front_muzzle.jpg
```

### 5. PostgreSQL에 소 정보 넣기

테이블 생성:

```bash
psql "$DATABASE_URL" -f sql/schema.sql
```

FAISS 파일명에 들어간 `cow_id`와 PostgreSQL의 `cows.cow_id`가 일치해야 합니다.

예:

```sql
INSERT INTO cows (cow_id, cow_code, breed, owner_name)
VALUES (1001, 'COW-1001', 'Hanwoo', 'Kim');
```

### 6. API 서버 실행

```bash
uvicorn app.main:app --reload
```

### 7. 이미지 업로드 테스트

```bash
curl -X POST http://localhost:8000/identify \
  -F "file=@sample_cow.jpg"
```

## 서버 실행

```bash
uvicorn app.main:app --reload
```

## API

### `POST /identify`

소 이미지를 업로드해서 가장 유사한 등록 소를 조회합니다.

```bash
curl -X POST http://localhost:8000/identify \
  -F "file=@sample_cow.jpg"
```

### `GET /health`

서버 상태를 확인합니다.

## FAISS 인덱스 생성

등록용 비문 crop 이미지 파일명을 `cow_id_설명.jpg` 형태로 두면 FAISS 인덱스를 만들 수 있습니다.

```bash
python scripts/build_faiss_index.py \
  --input ./data/enrolled_crops \
  --output-index ./data/faiss/cow_muzzle.index \
  --output-ids ./data/faiss/cow_ids.npy
```

이 구현은 DINOv2 embedding을 L2 정규화하고 `IndexFlatIP`로 저장합니다. 따라서 `/identify` 응답의 `score`는 cosine similarity처럼 해석할 수 있습니다.

## PostgreSQL 예시 테이블

```sql
CREATE TABLE cows (
    cow_id BIGINT PRIMARY KEY,
    cow_code VARCHAR(64) NOT NULL,
    breed VARCHAR(64),
    birth_date DATE,
    owner_name VARCHAR(100),
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE cow_images (
    image_id BIGSERIAL PRIMARY KEY,
    cow_id BIGINT REFERENCES cows(cow_id),
    image_path TEXT NOT NULL,
    crop_path TEXT,
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE identification_logs (
    log_id BIGSERIAL PRIMARY KEY,
    request_image_path TEXT NOT NULL,
    crop_path TEXT,
    top_cow_id BIGINT,
    top_score DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT now()
);
```
