# Thực hành 2 · Phân loại hoa với ResNet-18

Bài thực hành học chuyển giao với **ResNet-18 pretrained trên ImageNet** và **Oxford Flowers 102**. Mỗi ảnh đầu vào được phân thành một trong 102 lớp hoa.

- [Notebook thực hành có kết quả chạy](Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb)
- [Tài liệu thí nghiệm và bảng kết quả chi tiết](docs/thi-nghiem.md)
- [Khai báo sử dụng AI](AI_USAGE.md)

## Quy trình

1. **Chuẩn bị dữ liệu.** Đọc 8.189 ảnh theo bộ chia chính thức, kiểm tra ảnh lỗi và ảnh trùng, trực quan hóa bằng Python, tăng cường ảnh Train và chuẩn hóa theo ImageNet.
2. **Phân tích mô hình.** In kiến trúc ResNet-18 và thay `fc` bằng lớp phân loại 102 đầu ra.
3. **Chọn chiến lược.** So sánh chỉ train `fc`, mở `layer4` cùng `fc`, và mở `layer3` cùng `layer4` và `fc`. Ba lượt dùng cùng điều kiện huấn luyện.
4. **Đặt dải thử và chọn optimizer.** Một ô tạo dải learning rate `0.0001`, `0.001`, `0.01`, batch size `16`, `32`, `64` và các mốc epoch `5`, `10`, `20`. Cả Adam và SGD có momentum đều thử đủ dải learning rate trên chiến lược thắng.
5. **Chọn batch size và checkpoint.** So batch size, chạy cấu hình thắng đến 20 epoch, rồi chọn checkpoint theo Validation Accuracy. Nếu hòa, ưu tiên Validation Loss thấp hơn. Đánh giá checkpoint đã chọn trên Test.

## Hình minh họa

![Sáu ảnh hoa thuộc sáu lớp của tập Train](docs/images/anh-mau.png)

*Sáu ảnh mẫu từ Oxford Flowers 102. Tài liệu thí nghiệm có thêm hình phân bố lớp, chia tập và tiền xử lý.*

## Kết quả chạy đầy đủ

| Quyết định | Kết quả |
|---|---|
| Chiến lược | `layer4 + fc` |
| Optimizer và learning rate | SGD có momentum `0.9`, learning rate `0.01` |
| Batch size | `32` |
| Checkpoint | Epoch `11` |
| Validation Accuracy tại checkpoint | **90,98%** |
| Test Accuracy | **88,42%** · 5.437/6.149 ảnh đúng |
| Thời gian của lần chạy | **57,59 phút** · CPU, PyTorch `2.16.0+cpu` |

Ở bước so optimizer trên cùng chiến lược, SGD đạt **88,73%** Validation Accuracy và Adam đạt **88,53%** ở learning rate tốt nhất của mỗi bên. Chênh lệch **0,20 điểm phần trăm** tương ứng với 2 ảnh trên tập Validation. Kết quả mô tả lần chạy với seed 42 và dải thử trong notebook.

![Biểu đồ TensorBoard của lượt cuối, gồm Train và Validation Loss và Accuracy](docs/images/tensorboard-cau-hinh-cuoi.png)

*Biểu đồ dựng từ các scalar trong log TensorBoard. Validation Accuracy đạt đỉnh ở epoch 11. Đến epoch 20, Validation Loss giảm tiếp nhưng accuracy còn 90,59%, nên tiêu chí ưu tiên accuracy chọn epoch 11.* [Biểu đồ và phân tích theo từng bước chọn](docs/thi-nghiem.md#6-phan-tich-tensorboard)

## Chạy notebook

1. Trong môi trường Python dùng làm kernel, cài các thư viện cần thiết. Nếu đã cài PyTorch, giữ cặp `torch` và `torchvision` tương thích với môi trường của bạn.

   ```bash
   python -m pip install torch torchvision pandas scipy pillow tensorboard ipykernel
   ```

2. Mở notebook bằng VS Code, Jupyter hoặc Colab và chọn kernel Python tương ứng. Lần đầu cần Internet để tải dữ liệu và trọng số. Nếu đã có dữ liệu, có thể đặt `FLOWERS102_DATA` trỏ đến thư mục chứa `flowers-102/`.
3. Chọn `CHAY_THU = True` để kiểm tra quy trình với 64 ảnh mỗi tập, 1 epoch cho các lượt so sánh và 2 epoch cho lượt cuối. Giữ `CHAY_THU = False` để chạy đầy đủ. PyTorch dùng CUDA khi kernel nhận được GPU.
4. Chạy các ô theo thứ tự. Notebook in bảng so sánh, kết quả Test và thời gian. Thư mục `runs/` chứa log TensorBoard, lịch sử từng epoch, bảng CSV và checkpoint.

Nguồn dữ liệu và phương pháp học chuyển giao. [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) · [PyTorch Transfer Learning Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
