# Thiết kế và kết quả thí nghiệm

Số liệu trong tài liệu lấy từ các bảng và kết quả của lần chạy đầy đủ được lưu trong [notebook](../Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb).

## 1. Dữ liệu và tiền xử lý

| Tập | Số ảnh | Vai trò |
|---|---:|---|
| Train | 1.020 | Cập nhật trọng số, 10 ảnh mỗi lớp |
| Validation | 1.020 | Chọn chiến lược, siêu tham số và checkpoint, 10 ảnh mỗi lớp |
| Test | 6.149 | Đánh giá checkpoint cuối |

Đọc được cả 8.189 ảnh. Kiểm tra nội dung tệp phát hiện 4 bản sao giống hệt theo byte và 2 nhóm trùng có ảnh ở nhiều tập. Lần chạy giữ cách chia chính thức của Oxford. Khi đọc điểm Validation và Test, cần tính đến các nhóm trùng giữa các tập.

Ảnh Train được cắt và lật ngang ngẫu nhiên. Ảnh Validation và Test được đổi cạnh ngắn về 256 rồi cắt giữa. Cả ba tập dùng ảnh đầu vào `224 × 224` và chuẩn hóa theo ImageNet. Nhãn số dùng trực tiếp cho `CrossEntropyLoss`. [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

## 2. A · Chọn chiến lược fine-tune

ResNet-18 dùng `avgpool` để đưa mỗi ảnh về 512 đặc trưng. Lớp `fc` mới dự đoán 102 lớp. Các nhóm được mở có thể cập nhật trọng số và thống kê BatchNorm trong lúc Train. Mỗi lượt dùng cùng trọng số ImageNet, seed 42, Adam, learning rate tạm `0.001`, batch `32` và 5 epoch. Các giá trị tạm giúp so phạm vi mở lớp trong cùng điều kiện.

| Phần được huấn luyện | Epoch tốt nhất | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|
| `fc` | 5 | 74,51% | 1,7769 |
| `layer4 + fc` | **4** | **88,53%** | **0,5233** |
| `layer3 + layer4 + fc` | 4 | 83,24% | 0,7051 |

`layer4 + fc` đạt điểm cao nhất trong ba cách đã thử, hơn mức chỉ train `fc` **14,02 điểm phần trăm**. Giai đoạn B tiếp tục với chiến lược này.

## 3. B · Chọn optimizer và learning rate

Một ô khai báo ba dải của thí nghiệm. Learning rate lấy các lũy thừa `10^-4`, `10^-3`, `10^-2` để khảo sát ba độ lớn theo thang log. Batch size lấy một nửa, mốc `32` và gấp đôi. Các mốc epoch là `5`, `10`, `20`. Cả Adam và SGD có momentum `0.9` chạy cùng dải learning rate, chiến lược `layer4 + fc`, batch `32` và ngân sách 5 epoch. Ô chạy dùng lại kết quả Adam `0.001` của giai đoạn A vì cấu hình trùng nhau.

| Learning rate | Adam · Validation Accuracy | SGD · Validation Accuracy |
|---:|---:|---:|
| `0.0001` | 86,37% | 3,14% |
| `0.001` | **88,53%** | 67,45% |
| `0.01` | 47,55% | **88,73%** |

Chọn SGD `0.01` vì cao hơn cặp Adam `0.001` khoảng **0,20 điểm phần trăm**. Learning rate tốt nhất của SGD nằm ở đầu trên của dải đã thử. Kết quả cho thấy optimizer tốt hơn trong lần chạy này với các mức trên và một seed.

## 4. C · Chọn batch size và checkpoint

Giữ `layer4 + fc`, SGD và learning rate `0.01`. So mỗi batch trong ngân sách 5 epoch.

| Batch size | Validation Accuracy tốt nhất | Validation Loss tại checkpoint tương ứng |
|---:|---:|---:|
| 16 | 88,33% | 0,4536 |
| **32** | **88,73%** | 0,5094 |
| 64 | 88,24% | 0,7042 |

Batch `32` được chọn theo accuracy. Notebook huấn luyện lại cấu hình đó đến 20 epoch và chọn checkpoint tốt nhất trên toàn bộ đường học. Các mốc 5, 10 và 20 dùng để đọc xu hướng.

| Epoch | Validation Accuracy | Validation Loss |
|---:|---:|---:|
| 5 | 88,73% | 0,5094 |
| 10 | 90,39% | 0,4169 |
| **11 · checkpoint được chọn** | **90,98%** | 0,4066 |
| 20 | 90,59% | 0,3843 |

## 5. Đánh giá cuối

Checkpoint epoch 11 đạt **88,42% Test Accuracy** với 5.437/6.149 ảnh đúng và Test Loss **0,4778**. Notebook ghi **57,59 phút** trên CPU cho 11 lượt huấn luyện, gồm cả lượt huấn luyện cuối, và các bước từ thiết lập đến đánh giá Test. Thời gian phụ thuộc vào thiết bị và dữ liệu đã tải sẵn.
