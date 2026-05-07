# Server Runbook

서버 컴퓨터에서 학습하고 API 실행까지 가는 순서입니다.

## 1. 환경 준비

Python 3.11 환경을 권장합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GPU 서버에서 PyTorch CUDA 버전이 따로 필요하면 서버 CUDA 버전에 맞는 PyTorch를 먼저 설치한 뒤 `requirements.txt`를 설치하세요.

## 2. 데이터셋 배치

Roboflow YOLOv8-OBB 데이터셋을 아래 구조로 둡니다.

```text
datasets/muzzle_yolo/images/train
datasets/muzzle_yolo/images/val
datasets/muzzle_yolo/images/test
datasets/muzzle_yolo/labels/train
datasets/muzzle_yolo/labels/val
datasets/muzzle_yolo/labels/test
```

검사:

```bash
python scripts/check_dataset.py
```

## 3. YOLOv8m-OBB 학습

```bash
python scripts/train_yolo.py \
  --model yolov8m-obb.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 8 \
  --device 0
```

결과:

```text
runs/muzzle/yolov8m_obb/weights/best.pt
```

## 4. Crop 테스트

```bash
python scripts/test_yolo_obb_crop.py \
  --image ./datasets/muzzle_yolo/images/test/테스트이미지.jpg \
  --model ./runs/muzzle/yolov8m_obb/weights/best.pt \
  --output ./data/crops/test_obb_crop.jpg
```

## 5. 등록 이미지 대량 crop

```bash
python scripts/batch_crop_enrolled.py \
  --input ./data/raw_enroll_images \
  --output ./data/enrolled_crops \
  --model ./runs/muzzle/yolov8m_obb/weights/best.pt
```

## 6. FAISS 생성

```bash
python scripts/build_faiss_index.py \
  --input ./data/enrolled_crops \
  --output-index ./data/faiss/cow_muzzle.index \
  --output-ids ./data/faiss/cow_ids.npy
```

## 7. DB 생성

```bash
psql "$DATABASE_URL" -f sql/schema.sql
```

## 8. API 실행

`.env`의 `YOLO_MODEL_PATH`, `FAISS_INDEX_PATH`, `FAISS_IDS_PATH`, `DATABASE_URL`을 서버 경로에 맞게 설정합니다.

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
