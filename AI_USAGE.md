# Khai báo sử dụng AI

**Công cụ.** OpenAI Codex hỗ trợ viết, chỉnh sửa và rà soát notebook, giải thích quy trình thực nghiệm, tổng hợp số liệu và cập nhật tài liệu repo.

**Quyết định của sinh viên.** Sinh viên chọn Oxford Flowers 102, dùng một kiến trúc ResNet-18, yêu cầu giữ mục chuẩn bị dữ liệu và vẽ hình bằng Python. Sinh viên định hướng so sánh ba cách đóng băng/mở lớp trước, so optimizer sau khi chốt chiến lược, rồi gom dải learning rate, batch size và epoch trong một ô. Sinh viên yêu cầu bản notebook để tự chạy.

**Phần Codex hỗ trợ thực hiện.** Codex viết và chỉnh mã tải dữ liệu, kiểm tra ảnh, trực quan hóa, thiết lập freeze/unfreeze, vòng lặp PyTorch, so sánh Adam và SGD, ghi TensorBoard, lưu checkpoint và đánh giá Test. Codex soạn README và tài liệu thí nghiệm từ notebook và các bảng CSV của lần chạy đầy đủ.

**Kiểm chứng.** Đối chiếu các kết quả trong notebook với bảng chiến lược, optimizer, batch size, lịch sử epoch và kết quả Test của lần chạy trên CPU. Chọn checkpoint bằng Validation Accuracy, dùng Validation Loss khi bằng điểm. Số liệu trong tài liệu mô tả một lần chạy với seed 42.

**Tham khảo triển khai.** Codex dùng hướng dẫn chính thức của PyTorch để tham khảo cách tổ chức học chuyển giao và vòng lặp train/đánh giá. [Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) · [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
