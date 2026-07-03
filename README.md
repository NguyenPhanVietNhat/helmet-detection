# Helmet Detection API

API phát hiện người đội/không đội mũ bảo hiểm từ ảnh, sử dụng YOLOv8 fine-tuned.

**Tác giả:** Nguyễn Phan Việt Nhật
**Model:** YOLOv8s fine-tuned trên dataset OnlyTusik (4370 ảnh) — mAP@50 = 87.5%

## Cấu trúc dự án

```
helmet_api/
├── app/
│   ├── main.py                    # Entry point FastAPI
│   ├── services/
│   │   └── helmet_service.py      # Singleton load model + predict logic
│   ├── routers/
│   │   └── predict.py             # Endpoints /predict, /predict/batch
│   └── models/
│       └── schemas.py             # Pydantic request/response models
├── weights/
│   └── helmet_best.pt             # ⚠️ Đặt model đã train vào đây
└── requirements.txt
```

## Cài đặt

```bash
pip install -r requirements.txt
```

**Quan trọng:** Copy file `helmet_best.pt` (đã download từ Colab) vào thư mục `weights/`.

## Chạy server

```bash
uvicorn app.main:app --reload
```

Mở trình duyệt: `http://localhost:8000/docs` để test API qua giao diện Swagger.

## API Endpoints

### `POST /api/v1/predict`

Upload 1 ảnh, nhận về kết quả detect.

**Request:**
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -F "file=@image.jpg" \
  -F "conf=0.25"
```

**Response:**
```json
{
  "success": true,
  "filename": "image.jpg",
  "total_detections": 5,
  "helmet_count": 3,
  "no_helmet_count": 2,
  "processing_time_ms": 145,
  "detections": [
    {
      "class_name": "with helmet",
      "confidence": 0.8435,
      "bbox": [120.5, 80.2, 200.1, 180.7]
    }
  ]
}
```

### `POST /api/v1/predict/batch`

Upload nhiều ảnh cùng lúc (tối đa 10).

### `POST /api/v1/predict/visualize`

Upload ảnh → nhận về **ảnh đã vẽ bounding box** (trả về file ảnh, không phải JSON).

- Khung **xanh lá** = có đội mũ bảo hiểm
- Khung **đỏ** = không đội mũ bảo hiểm
- Khung **vàng** = người đi xe máy

```bash
curl -X POST "http://localhost:8000/api/v1/predict/visualize" \
  -F "file=@image.jpg" \
  --output result.jpg
```

Endpoint này dùng để demo trực quan — test thử ngay trên Swagger UI (`/docs`), click "Try it out" → upload ảnh → xem kết quả vẽ box trực tiếp.

## Model Performance

| Metric | Giá trị |
|---|---|
| mAP@50 | 0.875 |
| Precision | 0.857 |
| Recall | 0.809 |

Train trên Google Colab (GPU T4), 50 epochs, fine-tune từ YOLOv8s pretrained (COCO).

📊 Phân tích chi tiết các chỉ số và hạn chế của model: xem [`TRAINING_REPORT.md`](TRAINING_REPORT.md)

## Pipeline huấn luyện model

```
Dataset Roboflow (OnlyTusik, 4370 ảnh)
        ↓
Fine-tune YOLOv8s (50 epochs, Colab T4)
        ↓
Đánh giá (mAP@50, Precision, Recall)
        ↓
Export weights (.pt) → tích hợp vào FastAPI
```

Notebook training đầy đủ (EDA, augmentation, training curves, evaluation) nằm tại [`notebooks/helmet_detection_train.ipynb`](notebooks/helmet_detection_train.ipynb).

## Classes

- `with helmet` — người đội mũ bảo hiểm
- `without helmet` — người không đội mũ bảo hiểm
- `motorcyclist` — người đi xe máy
