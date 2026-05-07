# YOLOv8m-OBB Muzzle Dataset

이 폴더에는 YOLOv8m-OBB 비문 검출 학습용 데이터를 넣습니다.

## 폴더 구조

```text
datasets/muzzle_yolo/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  data.yaml
```

## 라벨 형식

라벨은 Ultralytics YOLO OBB 형식입니다.

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

좌표는 모두 이미지 크기 기준 0~1 사이로 정규화된 값입니다.

이 프로젝트는 비문 위치만 찾으면 되므로 class는 1개입니다.

```text
0 muzzle
```

예시:

```text
0 0.31 0.42 0.55 0.39 0.58 0.60 0.34 0.63
```

## 파일명 매칭

이미지와 라벨 파일명은 같아야 합니다.

```text
images/train/cow_001.jpg
labels/train/cow_001.txt
```

## 라벨링 도구

아래 도구 중 하나를 쓰면 됩니다.

- Roboflow
- CVAT
- LabelImg
- makesense.ai

내보내기/export 형식은 `YOLOv8-OBB` 또는 `Oriented Bounding Box` 형식으로 선택하세요.
