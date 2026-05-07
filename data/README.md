# Runtime Data Directory

실행 중 생성되거나 모델 검색에 필요한 데이터가 들어가는 폴더입니다.

```text
data/
  uploads/          # API로 업로드된 원본 이미지 저장
  crops/            # YOLO가 찾은 비문 crop 저장
  enrolled_crops/   # 등록된 소들의 비문 crop 이미지
  faiss/            # FAISS index와 cow_id 배열
```

## 등록 crop 파일명 규칙

`scripts/build_faiss_index.py`는 파일명 앞부분을 `cow_id`로 읽습니다.

```text
data/enrolled_crops/1001_front.jpg
data/enrolled_crops/1002_left.jpg
data/enrolled_crops/1003_20260506.jpg
```

위 파일들은 각각 `cow_id = 1001`, `1002`, `1003`으로 FAISS에 등록됩니다.
