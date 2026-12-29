# Phân loại hoa với ResNet-18

## 1. Project overview

Bài thực hành học chuyển giao với ResNet-18 pretrained trên ImageNet và bộ dữ liệu Oxford Flowers 102. Notebook trình bày phần chuẩn bị dữ liệu, trực quan hóa, huấn luyện, thử siêu tham số và đánh giá.

## 2. Problem statement

Cho một ảnh hoa RGB, dự đoán một trong 102 lớp. Dùng tập Train để huấn luyện, Validation để chọn cấu hình và Test để đánh giá cấu hình đã chọn.

Dữ liệu gồm 8.189 ảnh với cách chia gốc gồm 1.020 ảnh Train, 1.020 ảnh Validation và 6.149 ảnh Test. [Oxford 102 Category Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

- [Ảnh gốc](https://thor.robots.ox.ac.uk/flowers/102/102flowers.tgz)
- [Nhãn ảnh](https://thor.robots.ox.ac.uk/flowers/102/imagelabels.mat)
- [Tệp chia tập](https://thor.robots.ox.ac.uk/flowers/102/setid.mat)

## 3. Main features

- Đọc dữ liệu qua torchvision, kiểm tra tệp ảnh và hiển thị bốn hình bằng Python.
- Thay lớp phân loại thành 102 đầu ra và đóng băng phần trích xuất đặc trưng.
- Thử learning rate ở batch size 32, sau đó so sánh batch size 16, 32 và 64 tại learning rate đã chọn. Dùng lại kết quả batch 32 để tổng cộng chỉ huấn luyện 5 lượt.
- Ghi loss và accuracy theo epoch bằng TensorBoard, lưu checkpoint và xuất bảng kết quả.

## 4. System architecture

```mermaid
flowchart LR
    A["Ảnh RGB"] --> B["Tiền xử lý 224 × 224"]
    B --> C["ResNet-18 pretrained đóng băng"]
    C --> D["AvgPool · 512 đặc trưng"]
    D --> E["Lớp fc · 102 điểm"]
    E --> F["Chỉ số lớp có điểm cao nhất"]
```

Trong lúc huấn luyện, CrossEntropyLoss so sánh điểm dự đoán với nhãn thật. Adam cập nhật lớp `fc`. Notebook chọn checkpoint theo Validation Accuracy, ưu tiên Validation Loss thấp hơn khi bằng điểm.

## 5. Folder structure

```text
.
├── README.md
├── AI_USAGE.md
└── Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb
```

Notebook tạo `data/` khi cần tải dữ liệu và `runs/` để lưu log, checkpoint và bảng kết quả.

## 6. Installation / Run / Test

1. Mở file `.ipynb` bằng Colab, Jupyter hoặc VS Code và chọn kernel Python 3.
2. Chạy ô cài thư viện rồi chạy các ô theo thứ tự. Lần chạy đầu cần Internet để tải dữ liệu và trọng số.
3. Đặt `CHAY_THU = True` để kiểm tra luồng với 64 ảnh mỗi tập và một epoch mỗi cấu hình. Đặt `False` để chạy với dữ liệu đầy đủ và 5 epoch mỗi cấu hình.
4. Sau khi chạy, kiểm tra bảng Validation, bảng Test và ô mở TensorBoard. Chế độ chạy thử dùng để kiểm tra quy trình.

## 7. Example input-output

- **Đầu vào:** một ảnh JPEG RGB. Sau chuẩn hóa, tensor của một ảnh có kích thước `(3, 224, 224)`.
- **Đầu ra:** 102 điểm phân loại cho ảnh. Ví dụ minh họa, nếu điểm lớn nhất nằm ở chỉ số 12, nhãn dự đoán là `12` theo cách đánh chỉ số từ 0 của notebook.

## 8. Results

Số liệu dưới đây đến từ log **Grid Search đã chạy trước khi notebook chuyển sang quy trình hai đợt**. Ở learning rate `0.003`, ba batch size cho kết quả Validation như sau.

| Batch size | Validation Accuracy tốt nhất |
|---:|---:|
| 16 | 77,75% |
| 32 | 77,35% |
| 64 | 78,14% |

Checkpoint `learning rate = 0.003`, `batch size = 64` ở epoch 5 đạt **75,72% Test Accuracy** và Test Loss **1,2744**. Quy trình hai đợt hiện có trong notebook cần được chạy đầy đủ để báo cáo kết quả riêng của quy trình đó.

## 9. Limitations

Thí nghiệm dùng một kiến trúc, một seed và một số mức siêu tham số đã chọn. Quy trình hai đợt đánh giá learning rate tại batch size 32 trước, nên có thể bỏ qua tổ hợp tốt ở batch size khác. Accuracy tổng hợp cũng có thể che khuất các lớp có kết quả thấp.

## 10. Future improvements

Thử mở đóng băng khối cuối của ResNet-18 và so sánh với cách chỉ huấn luyện lớp `fc`. Chạy nhiều seed và bổ sung chỉ số theo lớp để đánh giá độ ổn định.
