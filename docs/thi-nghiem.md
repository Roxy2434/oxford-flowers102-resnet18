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

![Biểu đồ số ảnh của 102 lớp](images/phan-bo-lop.png)

*Hình 1. Tổng số ảnh mỗi lớp dao động từ 40 đến 258. Train và Validation có đúng 10 ảnh mỗi lớp nên chênh lệch số lượng nằm ở Test.*

Notebook còn có biểu đồ chiều rộng và chiều cao ảnh gốc. Khoảng 75% ảnh là ảnh ngang và kích thước phổ biến nhất là 667 × 500 px với 1.486 ảnh. Kích thước gốc khác nhau nên quy trình đưa ảnh về đầu vào chung 224 × 224.

<a id="6-phan-tich-tensorboard"></a>

## 2. A · Chọn chiến lược fine-tune

ResNet-18 cho vector 512 đặc trưng sau AvgPool. Lớp `fc` mới dự đoán 102 lớp. So ba phạm vi mở lớp trong 5 epoch với cùng Adam, learning rate `0.001`, batch `32` và seed 42. Trong các ảnh TensorBoard bên dưới, cột **Value** là giá trị gốc và **Step** là epoch.

![TensorBoard bước A, Accuracy Validation của ba chiến lược](images/tb-a.jpg)

| Chiến lược | Epoch đạt đỉnh | Validation Accuracy |
|---|---:|---:|
| Chỉ `fc` | 5 | 74,51% |
| **`layer4 + fc`** | **4** | **88,63%** |
| `layer3 + layer4 + fc` | 4 | 83,53% |

Trên đường `Accuracy/Validation`, `layer4 + fc` có đỉnh cao nhất trong ba chiến lược, nên được dùng ở bước B.

## 3. B · Chọn optimizer và learning rate

Giữ `layer4 + fc`, batch `32` và 5 epoch. Adam và SGD với momentum `0.9` thử ba mức learning rate theo thang log. Cả sáu cặp có lượt và log riêng.

![TensorBoard bước B, Accuracy Validation của đủ sáu cặp optimizer và learning rate](images/tb-b.jpg)

| Learning rate | Adam · Validation Accuracy cao nhất | SGD · Validation Accuracy cao nhất |
|---:|---:|---:|
| `0.0001` | 86,37% | 3,14% |
| `0.001` | **88,63%** | 67,45% |
| `0.01` | 48,73% | **88,73%** |

So đỉnh của hai đường tốt nhất. Adam `0.001` đạt 88,63% tại epoch 4 và SGD `0.01` đạt 88,73% tại epoch 5. SGD đúng hơn **một ảnh trên 1.020 ảnh Validation**, nên dùng SGD `0.01` cho bước C. Kết quả phụ thuộc dải đã thử và seed 42.

## 4. C.1 · Chọn batch size

Giữ `layer4 + fc`, SGD và learning rate `0.01`. Chạy riêng ba batch size trong cùng ngân sách 5 epoch.

![TensorBoard C.1, Accuracy Validation của batch 16, 32 và 64](images/tb-batch.jpg)

| Batch size | Validation Accuracy cao nhất | Validation Loss tại checkpoint tương ứng |
|---:|---:|---:|
| 16 | 88,33% | 0,4565 |
| **32** | **88,73%** | 0,5094 |
| 64 | 88,24% | 0,7042 |

Đường batch `32` đạt Accuracy cao nhất, nên chọn batch `32`. Loss thấp hơn của batch `16` chỉ được dùng để phân định nếu hai batch bằng Accuracy.

## 5. C.2 · Huấn luyện 20 epoch và chọn checkpoint

Khởi tạo lại cấu hình đã chọn và huấn luyện 20 epoch trong run riêng `C_epoch_cuoi`. Đọc cả `Accuracy/Validation` và `Loss/Validation` theo từng bước.

![TensorBoard C.2, Validation Accuracy và Validation Loss của 20 epoch](images/tb-epoch.jpg)

| Epoch | Validation Accuracy | Validation Loss |
|---:|---:|---:|
| 5 | 88,73% | 0,5094 |
| 10 | 90,39% | 0,4168 |
| **11 · checkpoint được chọn** | **90,98%** | **0,4065** |
| 12 | **90,98%** | 0,4091 |
| 20 | 90,59% | 0,3842 |

Đỉnh Accuracy xuất hiện ở **cả epoch 11 và 12**. Khi bằng Accuracy, chọn Loss thấp hơn tại epoch đó, vì vậy chọn **checkpoint epoch 11**. Mốc epoch 20 có Loss thấp hơn và Accuracy là 90,59%.

## 6. Đánh giá cuối trên Test

Checkpoint đã chọn đạt **88,45% Test Accuracy**, tương ứng **5.439/6.149 ảnh đúng**, với Test Loss **0,4779**. Lần chạy đầy đủ trên CPU mất **51 phút 39 giây**. Hai lượt kiểm tra riêng cho Adam `0.001` và batch `32` lần lượt mất khoảng **174,4 giây** và **185,5 giây**. TensorBoard dùng 13 run, gồm hai lượt kiểm tra riêng này.

## Mở TensorBoard

Sau khi chạy notebook hoặc khi đã có log, mở TensorBoard từ thư mục lab.

```bash
python -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
```

Mở `http://127.0.0.1:6006` trên máy đang giữ log. Trong từng bước, bật các run tương ứng rồi chọn `Accuracy/Validation`. Khi cần đối chiếu checkpoint bằng Accuracy, mở thêm `Loss/Validation`.
