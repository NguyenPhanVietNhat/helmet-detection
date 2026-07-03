"""
Pydantic models cho request/response của API.
"""

from pydantic import BaseModel


class Detection(BaseModel):
    """Một đối tượng được phát hiện trong ảnh."""
    class_name: str          # "helmet" hoặc "no_helmet" hoặc "motorcyclist"
    confidence: float        # 0.0 - 1.0
    bbox: list[float]        # [x1, y1, x2, y2]


class PredictResponse(BaseModel):
    """Kết quả trả về từ endpoint /predict."""
    success: bool
    filename: str
    total_detections: int
    helmet_count: int
    no_helmet_count: int
    processing_time_ms: int
    detections: list[Detection]
