"""
Service xử lý logic detect mũ bảo hiểm bằng YOLOv8.
Dùng Singleton pattern — model chỉ load 1 lần khi server khởi động.
"""

import time
import cv2
from pathlib import Path
from ultralytics import YOLO

from app.models.schemas import Detection, PredictResponse

# Màu cho từng class (BGR vì dùng OpenCV)
CLASS_COLORS = {
    "with helmet": (46, 204, 113),      # xanh lá
    "without helmet": (60, 76, 231),    # đỏ
    "motorcyclist": (15, 196, 241),     # vàng cam
}
DEFAULT_COLOR = (128, 128, 128)


class HelmetService:
    """
    Singleton service load model YOLOv8 fine-tuned 1 lần,
    dùng lại cho mọi request để tránh cold-start.
    """

    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._model is None:
            weights_path = Path(__file__).resolve().parent.parent.parent / "weights" / "helmet_best.pt"
            if not weights_path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy model tại: {weights_path}\n"
                    f"Hãy copy file helmet_best.pt vào thư mục weights/"
                )
            self._model = YOLO(str(weights_path))
            print(f"✅ Model đã load: {weights_path}")

    def predict(self, image_path: str, conf: float = 0.25, iou: float = 0.45) -> PredictResponse:
        """
        Chạy detect trên 1 ảnh, trả về kết quả có cấu trúc.

        Args:
            image_path: đường dẫn ảnh cần predict
            conf: confidence threshold
            iou: IoU threshold cho NMS

        Returns:
            PredictResponse với danh sách detections
        """
        t_start = time.time()

        result = self._model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            verbose=False
        )[0]

        names = result.names
        detections = []
        helmet_count = 0
        no_helmet_count = 0

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                class_name = names[cls_id]
                confidence = float(box.conf[0])
                bbox = [round(x, 1) for x in box.xyxy[0].tolist()]

                detections.append(Detection(
                    class_name=class_name,
                    confidence=round(confidence, 4),
                    bbox=bbox
                ))

                if "no" in class_name.lower() or "without" in class_name.lower():
                    no_helmet_count += 1
                elif "helmet" in class_name.lower():
                    helmet_count += 1

        elapsed = round((time.time() - t_start) * 1000)

        return PredictResponse(
            success=True,
            filename=Path(image_path).name,
            total_detections=len(detections),
            helmet_count=helmet_count,
            no_helmet_count=no_helmet_count,
            processing_time_ms=elapsed,
            detections=detections
        )

    def predict_and_draw(self, image_path: str, output_path: str,
                          conf: float = 0.25, iou: float = 0.45) -> PredictResponse:
        """
        Chạy detect và vẽ bounding box trực tiếp lên ảnh, lưu ra output_path.
        Dùng cho endpoint trả về ảnh thay vì chỉ JSON.

        Args:
            image_path: đường dẫn ảnh input
            output_path: đường dẫn để lưu ảnh đã vẽ box
            conf: confidence threshold
            iou: IoU threshold

        Returns:
            PredictResponse — vẫn trả kết quả JSON kèm theo, để Nhật dùng cả 2
        """
        response = self.predict(image_path, conf=conf, iou=iou)

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Không đọc được ảnh: {image_path}")

        for det in response.detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            color = CLASS_COLORS.get(det.class_name.lower(), DEFAULT_COLOR)

            # Vẽ khung
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Vẽ nhãn + confidence trên nền màu
            label = f"{det.class_name} {det.confidence:.0%}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - text_h - 8), (x1 + text_w + 4, y1), color, -1)
            cv2.putText(img, label, (x1 + 2, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(output_path, img)
        return response


# Khởi tạo 1 lần duy nhất, dùng chung cho toàn bộ app
helmet_service = HelmetService()
