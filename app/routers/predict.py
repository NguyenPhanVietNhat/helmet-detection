"""
Router xử lý endpoint /predict — nhận ảnh, trả về kết quả detect mũ bảo hiểm.
"""

import shutil
import tempfile
import os
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse

from app.services.helmet_service import helmet_service
from app.models.schemas import PredictResponse

router = APIRouter(prefix="/api/v1", tags=["Helmet Detection"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@router.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.0, le=1.0, description="IoU threshold cho NMS")
):
    """
    Upload ảnh xe máy → nhận về danh sách người đội/không đội mũ bảo hiểm.

    - **file**: ảnh JPG/PNG/WEBP
    - **conf**: ngưỡng confidence (0.0-1.0), mặc định 0.25
    - **iou**: ngưỡng IoU cho non-max suppression, mặc định 0.45
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không hỗ trợ. Chỉ chấp nhận: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = helmet_service.predict(tmp_path, conf=conf, iou=iou)
        result.filename = file.filename  # Trả lại tên file gốc
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")
    finally:
        os.unlink(tmp_path)


@router.post("/predict/visualize")
async def predict_visualize(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.0, le=1.0, description="IoU threshold cho NMS")
):
    """
    Upload ảnh xe máy → nhận về **ảnh đã vẽ bounding box** (không phải JSON).

    Khung xanh = có đội mũ, khung đỏ = không đội mũ, khung vàng = người đi xe máy.
    Dùng endpoint này khi cần demo trực quan, ví dụ test thử trên Swagger UI.
    """
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng không hỗ trợ. Chỉ chấp nhận: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        shutil.copyfileobj(file.file, tmp_in)
        input_path = tmp_in.name

    output_path = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name

    try:
        helmet_service.predict_and_draw(input_path, output_path, conf=conf, iou=iou)
        return FileResponse(output_path, media_type="image/jpeg",
                             filename=f"detected_{file.filename}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")
    finally:
        os.unlink(input_path)
        # output_path được FileResponse tự xóa sau khi gửi xong, không unlink ở đây


@router.post("/predict/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0)
):
    """
    Upload nhiều ảnh cùng lúc → nhận về danh sách kết quả.
    Tối đa 10 ảnh mỗi lần gọi.
    """
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Tối đa 10 ảnh mỗi lần")

    results = []
    for file in files:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            results.append({"filename": file.filename, "success": False, "error": "Định dạng không hỗ trợ"})
            continue

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        try:
            result = helmet_service.predict(tmp_path, conf=conf)
            result.filename = file.filename
            results.append(result.model_dump())
        except Exception as e:
            results.append({"filename": file.filename, "success": False, "error": str(e)})
        finally:
            os.unlink(tmp_path)

    return {"results": results, "total": len(results)}
