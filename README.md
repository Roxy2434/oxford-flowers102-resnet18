# Thực hành 2 · Phân loại hoa với ResNet-18

## 1. Project overview

Bài thực hành học chuyển giao với **ResNet-18 pretrained trên ImageNet** và bộ dữ liệu **Oxford Flowers 102**. Dự án được triển khai bằng PyTorch và trình bày trong notebook có kết quả chạy đầy đủ.

- [Notebook thực hành](Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb)
- [Tài liệu thí nghiệm và phân tích TensorBoard](docs/thi-nghiem.md)
- [Khai báo sử dụng AI](AI_USAGE.md)

## 2. Problem statement

Cho một ảnh hoa RGB, dự đoán một trong **102 lớp hoa**. Bộ dữ liệu gồm 8.189 ảnh và dùng bộ chia chính thức của Oxford. [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 1.020 | Cập nhật trọng số |
| Validation | 1.020 | Chọn chiến lược, siêu tham số và checkpoint |
| Test | 6.149 | Đánh giá checkpoint đã chọn |

## 3. Main features

- Kiểm tra ảnh lỗi và ảnh trùng, vẽ biểu đồ số ảnh theo lớp và kích thước ảnh gốc bằng Python, tăng cường ảnh Train và chuẩn hóa theo ImageNet.
- So sánh ba chiến lược với cùng thiết lập ban đầu gồm chỉ huấn luyện `fc`, mở `layer4 + fc` và mở `layer3 + layer4 + fc`.
- Trên chiến lược thắng, thử Adam và SGD có momentum với cùng dải learning rate `0.0001`, `0.001`, `0.01`. Sau đó so batch `16`, `32`, `64` và theo dõi đường học tới 20 epoch.
- Ghi loss và accuracy vào TensorBoard, lưu checkpoint và xuất bảng kết quả CSV.

## 4. System architecture

```mermaid
flowchart LR
    A["Ảnh RGB"] --> B["Tiền xử lý 224 × 224"]
    B --> C["Các khối tích chập của ResNet-18"]
    C --> D["AvgPool · 512 đặc trưng"]
    D --> E["Lớp fc · 102 điểm"]
    E --> F["Nhãn có điểm cao nhất"]
```

Trong lúc Train, `CrossEntropyLoss` so điểm dự đoán với nhãn thật. Optimizer cập nhật các lớp được phép học. Sau mỗi epoch, notebook đo Validation Accuracy và Validation Loss. Accuracy cao hơn được ưu tiên khi chọn cấu hình và checkpoint. Nếu bằng accuracy, chọn loss thấp hơn. [PyTorch Transfer Learning Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## 5. Folder structure

```text
.
├── README.md
├── AI_USAGE.md
├── Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb
└── docs/
    ├── thi-nghiem.md
    └── images/
```

Khi chạy, notebook dùng `data/` cho bộ ảnh tải về và `runs/` cho log TensorBoard, bảng CSV và checkpoint.

## 6. Installation / Run / Test

1. Cài thư viện trong môi trường Python dùng làm kernel. Nếu đã cài PyTorch, dùng cặp `torch` và `torchvision` tương thích với môi trường.

   ```bash
   python -m pip install torch torchvision pandas scipy pillow matplotlib tensorboard ipykernel
   ```

2. Mở notebook bằng VS Code, Jupyter hoặc Colab, chọn kernel và chạy các ô theo thứ tự. Lần đầu cần Internet để tải dữ liệu và trọng số. Nếu đã có dữ liệu, có thể đặt `FLOWERS102_DATA` trỏ đến thư mục chứa `flowers-102/`.
3. Đặt `CHAY_THU = True` để kiểm tra luồng với 64 ảnh mỗi tập, 1 epoch cho các lượt so sánh và 2 epoch cho lượt cuối. Đặt `CHAY_THU = False` để chạy toàn bộ dữ liệu và đánh giá trên Test. PyTorch dùng CUDA khi kernel nhận được GPU.
4. Kiểm tra bảng Validation, kết quả Test cuối và ô TensorBoard. Tổng thời gian được in sau khi đánh giá.

## 7. Example input-output

![Sáu ảnh hoa thuộc sáu lớp của tập Train](docs/images/anh-mau.png)

- **Đầu vào.** Một ảnh JPEG RGB. Sau tiền xử lý, tensor của một ảnh có kích thước `(3, 224, 224)`.
- **Đầu ra.** Mô hình trả 102 điểm phân loại. Ví dụ, nếu điểm cao nhất nằm ở vị trí 12 thì nhãn dự đoán là `12` theo cách đánh chỉ số từ 0.

## 8. Results

Trong lượt so optimizer, SGD `0.01` đạt **88,73%** Validation Accuracy, còn Adam `0.001` đạt **88,53%**. Chênh lệch **0,20 điểm phần trăm** tương ứng 2 ảnh Validation. [Biểu đồ và phân tích theo từng bước chọn](docs/thi-nghiem.md#6-phan-tich-tensorboard)

![Train và Validation Loss và Accuracy qua 20 epoch](docs/images/tensorboard-cau-hinh-cuoi.png)

Validation Accuracy đạt đỉnh ở epoch 11. Đến epoch 20, Validation Loss giảm tiếp nhưng accuracy còn 90,59%, nên tiêu chí ưu tiên accuracy chọn epoch 11.

| Chỉ số | Kết quả |
|---|---|
| Cấu hình cuối | `layer4 + fc`, SGD có momentum `0.9`, LR `0.01`, batch `32` |
| Checkpoint | Epoch `11` |
| Validation Accuracy | **90,98%** |
| Test Accuracy | **88,42%** · 5.437/6.149 ảnh đúng |
| Test Loss | **0,4778** |
| Tổng thời gian | **57,59 phút** · CPU, PyTorch `2.16.0+cpu` |

## 9. Limitations

- Kết quả dựa trên một lần chạy với seed 42, một kiến trúc và các mức siêu tham số đã thử.
- Các giai đoạn chọn lần lượt chiến lược, cặp optimizer–learning rate và batch size. Kết quả phụ thuộc vào thiết lập được giữ cố định ở từng giai đoạn.
- Bộ chia chính thức có hai nhóm ảnh trùng byte xuất hiện ở nhiều tập. Accuracy tổng hợp có thể che khuất sai khác giữa các lớp.

## 10. Future improvements

- Lặp thí nghiệm với nhiều seed và báo cáo trung bình, độ lệch chuẩn, nhất là khi Adam và SGD chỉ chênh hai ảnh Validation.
- Sau vòng khảo sát ban đầu, thử thêm learning rate quanh vùng tốt nhất của từng optimizer. Mức SGD thắng đang ở biên trên của dải đã thử.
- Bổ sung ma trận nhầm lẫn và chỉ số theo lớp. Đánh giá ảnh hưởng của các nhóm ảnh trùng giữa các tập.
