"""
Helmet Detection API
FastAPI server để serve model YOLOv8 fine-tuned phát hiện mũ bảo hiểm.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import predict

app = FastAPI(
    title="Helmet Detection API",
    description="Phát hiện người đội/không đội mũ bảo hiểm từ ảnh xe máy",
    version="1.0.0"
)

# Cho phép gọi API từ frontend khác domain (nếu cần)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router)


@app.get("/")
def root():
    return {
        "message": "Helmet Detection API đang chạy",
        "docs": "/docs",
        "model": "YOLOv8s fine-tuned"
    }
