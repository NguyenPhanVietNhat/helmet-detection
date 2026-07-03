"""
Helmet Detection — Streamlit App
Giao diện trực quan để demo model YOLOv8 phát hiện mũ bảo hiểm.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from ultralytics import YOLO
import time
import tempfile
import os

# ─────────────────────────────────────────
# CẤU HÌNH TRANG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="Helmet Detection",
    page_icon="🪖",
    layout="wide"
)

st.title("🪖 Helmet Detection")
st.caption("Phát hiện người đội/không đội mũ bảo hiểm bằng YOLOv8 fine-tuned")

# ─────────────────────────────────────────
# LOAD MODEL (cache để không load lại mỗi lần)
# ─────────────────────────────────────────

@st.cache_resource
def load_model():
    weights_path = Path(__file__).parent / "weights" / "helmet_best.pt"
    if not weights_path.exists():
        st.error(f"❌ Không tìm thấy model tại: {weights_path}")
        st.stop()
    return YOLO(str(weights_path))

model = load_model()
st.success("✅ Model đã sẵn sàng")

# ─────────────────────────────────────────
# SIDEBAR — CẤU HÌNH
# ─────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Cấu hình")

    conf_threshold = st.slider(
        "Confidence threshold",
        min_value=0.0, max_value=1.0,
        value=0.25, step=0.05,
        help="Ngưỡng tin cậy — thấp hơn = detect nhiều hơn nhưng có thể nhầm"
    )

    iou_threshold = st.slider(
        "IoU threshold (NMS)",
        min_value=0.0, max_value=1.0,
        value=0.45, step=0.05,
        help="Ngưỡng IoU cho Non-Maximum Suppression — loại bỏ box trùng lặp"
    )

    st.divider()
    st.markdown("**Màu bounding box:**")
    st.markdown("🟢 Xanh lá = có mũ bảo hiểm")
    st.markdown("🔴 Đỏ = không đội mũ")

# ─────────────────────────────────────────
# HÀM VẼ BOUNDING BOX
# ─────────────────────────────────────────

CLASS_COLORS = {
    "with helmet":    (46, 204, 113),   # xanh lá
    "without helmet": (231, 76, 60),    # đỏ
}
DEFAULT_COLOR = (128, 128, 128)


def draw_boxes(image_np: np.ndarray, results) -> np.ndarray:
    """Vẽ bounding box + label lên ảnh numpy array (RGB)."""
    img = image_np.copy()
    names = results[0].names

    if results[0].boxes is None:
        return img

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = names[cls_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Tìm màu — so khớp tên class linh hoạt
        color = DEFAULT_COLOR
        for key, val in CLASS_COLORS.items():
            if key in class_name.lower():
                color = val
                break

        # Vẽ khung
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Vẽ nhãn trên nền màu
        label = f"{class_name} {confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return img


# ─────────────────────────────────────────
# GIAO DIỆN CHÍNH
# ─────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Upload ảnh xe máy",
    type=["jpg", "jpeg", "png", "webp"],
    help="Hỗ trợ JPG, PNG, WEBP"
)

if uploaded_file:
    # Đọc ảnh
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Ảnh gốc")
        st.image(image, use_container_width=True)

    # Chạy detect
    with st.spinner("🔍 Đang phân tích..."):
        t_start = time.time()

        # Lưu ảnh tạm để YOLO đọc
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            image.save(tmp.name)
            tmp_path = tmp.name

        results = model.predict(
            source=tmp_path,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )
        os.unlink(tmp_path)

        elapsed = round((time.time() - t_start) * 1000)

    # Vẽ box lên ảnh
    annotated = draw_boxes(image_np, results)

    with col2:
        st.subheader("🎯 Kết quả phát hiện")
        st.image(annotated, use_container_width=True)

    # ─── Thống kê ───
    st.divider()

    names = results[0].names
    helmet_count = 0
    no_helmet_count = 0
    detections = []

    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            class_name = names[cls_id]
            conf = float(box.conf[0])
            detections.append({"class": class_name, "confidence": f"{conf:.1%}"})
            if "without" in class_name.lower() or "no" in class_name.lower():
                no_helmet_count += 1
            else:
                helmet_count += 1

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("⏱ Thời gian xử lý", f"{elapsed} ms")
    m2.metric("🔍 Tổng phát hiện", len(detections))
    m3.metric("✅ Có mũ", helmet_count)
    m4.metric("⚠️ Không mũ", no_helmet_count)

    # Cảnh báo nếu có người không đội mũ
    if no_helmet_count > 0:
        st.warning(f"⚠️ Phát hiện **{no_helmet_count}** người không đội mũ bảo hiểm!")
    elif helmet_count > 0:
        st.success(f"✅ Tất cả {helmet_count} người đều đội mũ bảo hiểm.")
    else:
        st.info("ℹ️ Không phát hiện đối tượng nào trong ảnh.")

    # Bảng chi tiết
    if detections:
        st.subheader("📋 Chi tiết từng detection")
        st.table(detections)

    # Download ảnh kết quả
    st.divider()
    result_img = Image.fromarray(annotated)
    import io
    buf = io.BytesIO()
    result_img.save(buf, format="JPEG")
    st.download_button(
        label="⬇️ Tải ảnh kết quả",
        data=buf.getvalue(),
        file_name=f"detected_{uploaded_file.name}",
        mime="image/jpeg"
    )
