# Training Report — Helmet Detection (YOLOv8s)

## 1. Tổng quan

| | |
|---|---|
| Model | YOLOv8s (fine-tuned từ pretrained COCO) |
| Dataset | OnlyTusik — Helmet Detection (4370 ảnh) |
| Classes | `with helmet`, `without helmet` |
| Epochs | 50 (early stopping patience=10) |
| Hardware | Google Colab — GPU T4 (16GB VRAM) |
| Image size | 640×640 |

## 2. Kết quả cuối cùng

| Metric | Giá trị | Ý nghĩa |
|---|---|---|
| **mAP@50** | 0.875 | 87.5% — model detect đúng vị trí + đúng lớp ở ngưỡng IoU 0.5 |
| **mAP@50-95** | 0.523 | Khắt khe hơn — đánh giá độ chính xác bounding box ở nhiều ngưỡng IoU |
| **Precision** | 0.857 | Trong số phát hiện model đưa ra, 85.7% là đúng |
| **Recall** | 0.809 | Trong số đối tượng thật có trong ảnh, model tìm được 80.9% |

## 3. Nhận xét

**mAP@50 = 0.875** là mức tốt cho bài toán object detection với dataset cỡ vừa (4370 ảnh). So với lần train đầu tiên dùng dataset NCKH 2023 chỉ 761 ảnh (mAP@50 ≈ 0.78), việc tăng số lượng ảnh training đã cải thiện rõ rệt khả năng tổng quát hóa của model — đặc biệt khi test trên ảnh thực tế ngoài dataset (ảnh đường phố Việt Nam), model đầu tiên không detect được gì trong khi model thứ hai detect chính xác cả 5 đối tượng.

**Khoảng cách giữa mAP@50 (0.875) và mAP@50-95 (0.523)** khá lớn. Điều này cho thấy model giỏi nhận diện *có đối tượng ở đâu* nhưng bounding box chưa thật sự khít — đây là hạn chế thường gặp khi:
- Dataset có nhiều ảnh chụp xa, đối tượng nhỏ, khó vẽ box chính xác
- Augmentation (resize, rotate) làm méo tỷ lệ box gốc

**Precision (0.857) cao hơn Recall (0.809)** nghĩa là model có xu hướng **thận trọng** — thà bỏ sót một số trường hợp còn hơn báo nhầm. Với bài toán an toàn giao thông, đây là đánh đổi cần cân nhắc: nếu mục tiêu là cảnh báo vi phạm, có thể nên hạ confidence threshold (từ 0.25 xuống 0.15-0.2) để tăng recall, chấp nhận có thêm một số false positive.

## 4. Hạn chế và hướng cải thiện

- **Hạn chế chính:** Dataset OnlyTusik là tổng hợp từ nhiều nguồn, không chuyên biệt cho giao thông Việt Nam — một số ảnh có thể không phản ánh đúng điều kiện ánh sáng, góc camera giám sát giao thông thực tế ở Việt Nam.
- **Hướng cải thiện 1:** Kết hợp thêm dataset NCKH 2023 (ảnh Việt Nam) vào training set để tăng tính phù hợp với use case thực tế.
- **Hướng cải thiện 2:** Tăng epochs hoặc thử YOLOv8m (medium) nếu có GPU mạnh hơn, đổi lại thời gian train lâu hơn.
- **Hướng cải thiện 3:** Thêm augmentation đặc thù như mưa, ban đêm, ngược sáng — các điều kiện camera giao thông Việt Nam hay gặp.

## 5. Kết luận

Model đạt mức hiệu năng đủ tốt để làm proof-of-concept cho ứng dụng phát hiện vi phạm không đội mũ bảo hiểm. Để đưa vào sản phẩm thực tế cần thêm bước thu thập dữ liệu đặc thù Việt Nam và đánh giá trên tập test độc lập với điều kiện camera giám sát giao thông thật.
