# AI Usage

## Tools used

OpenAI Codex được dùng để trao đổi về bài thực hành, soạn và chỉnh notebook, kiểm tra dữ liệu và kết quả, rồi cập nhật tài liệu trên GitHub.

## Main purposes

Giải thích học chuyển giao, tổ chức thí nghiệm PyTorch, trình bày lý do chọn cấu hình theo Validation, trực quan hóa dữ liệu và phân tích đường học từ log TensorBoard.

## Student contributions

Sinh viên chọn Oxford Flowers 102, giới hạn bài ở một kiến trúc ResNet-18, yêu cầu giữ phần Data Preparation và vẽ hình bằng Python. Sinh viên đề ra thứ tự so ba chiến lược fine-tune trước, sau đó so optimizer, learning rate, batch size và epoch.

## Important AI-generated components

Codex hỗ trợ viết mã tải và kiểm tra dữ liệu, vẽ hình, đóng băng và mở lớp, huấn luyện và đánh giá bằng PyTorch, ghi TensorBoard, xuất CSV và lưu checkpoint. Codex cũng soạn nội dung README và tài liệu thí nghiệm dựa trên notebook và log chạy.

## Prompt purpose

Các yêu cầu hướng tới một notebook môn Học sâu dễ trình bày từng bước. Notebook cần giải thích cách tạo dải thử, dùng Validation để chọn optimizer và cấu hình, rồi dùng Test để báo cáo kết quả cuối.

## Student modifications

Sinh viên yêu cầu gom dải learning rate, batch size và epoch trong một ô, dùng chung hàm đánh giá Validation, và đưa biểu đồ TensorBoard vào đúng bước chọn cấu hình. Codex thực hiện các chỉnh sửa đó theo phản hồi của sinh viên.

## Validation method

- Đối chiếu bảng CSV của lần chạy đủ dữ liệu với kết quả in trong notebook, gồm các bước chọn chiến lược, optimizer, batch size, epoch và đánh giá Test.
- Trích các chỉ số theo epoch từ tệp sự kiện TensorBoard của 11 lượt huấn luyện để dựng biểu đồ.
- Kiểm tra tiêu chí chọn checkpoint bằng Validation Accuracy, dùng Validation Loss khi accuracy bằng nhau. Kết quả được báo cáo cho seed 42.
