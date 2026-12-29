# AI usage

## Tools used

OpenAI Codex được dùng để trao đổi về bài lab, soạn và chỉnh notebook, chạy kiểm tra trong workspace và cập nhật tài liệu trên GitHub.

## Main purposes

Làm rõ học chuyển giao, xây dựng notebook thực hành, giải thích cách chọn siêu tham số theo Validation, trực quan hóa dữ liệu và ghi lại cách tái lập kết quả.

## Student contributions

Sinh viên chọn Oxford Flowers 102, quyết định dùng một kiến trúc ResNet-18, cung cấp bố cục báo cáo, yêu cầu vẽ trực tiếp bằng code trong notebook và chọn phương pháp thử từng siêu tham số qua hai đợt. Sinh viên chạy notebook trong VS Code và phản hồi về thời gian chạy và cách mở TensorBoard.

## Important AI-generated components

AI tạo và chỉnh sửa phần lớn mã notebook, gồm tải dữ liệu, tiền xử lý, sơ đồ và biểu đồ Python, lớp phân loại, vòng lặp huấn luyện, ghi TensorBoard, thử siêu tham số và đánh giá. AI cũng soạn README và tài liệu khai báo này.

## Prompt purpose

Các yêu cầu tập trung vào việc áp dụng một mô hình pretrained cho 102 lớp hoa, trình bày mục chuẩn bị dữ liệu theo tám phần, vẽ hình trong notebook, chạy được trên VS Code và giải thích vì sao chọn learning rate hoặc batch size.

## Student modifications

Các thay đổi do sinh viên yêu cầu gồm chuyển phần chuẩn bị dữ liệu vào notebook chính, dùng code Python để vẽ và giảm số lần huấn luyện từ Grid Search sang hai đợt. Codex thực hiện các thay đổi mã trên repo. Các chỉnh sửa mã do sinh viên tự thực hiện chưa được xác nhận.

## Validation method

- Đã chạy huấn luyện trên dữ liệu Oxford Flowers 102 và đọc lại log CSV của lần Grid Search để kiểm tra kết quả ghi trong README.
- Đã kiểm tra chế độ chạy nhanh bằng kernel Jupyter và chạy lại bốn ô vẽ trên dữ liệu thật.
- Đã kiểm tra riêng logic phiên bản hai đợt bằng hàm mô phỏng, xác nhận đúng 5 lượt gọi và dùng lại kết quả batch 32. Kết quả từ lần Grid Search được ghi rõ nguồn. Lần huấn luyện đầy đủ theo hai đợt chưa được xác nhận.
- Đã kiểm tra TensorBoard khởi động và trả HTTP 200 trên máy chạy kiểm tra. Khả năng nhúng phụ thuộc vào VS Code.

## Những hành vi không được phép

- Nộp trực tiếp dự án do AI tạo toàn bộ.
- Xóa bài kiểm thử để pipeline báo thành công.
- Đưa API key, mật khẩu hoặc thông tin cá nhân nhạy cảm vào prompt.
- Khẳng định chức năng hoạt động khi bằng chứng kiểm chứng còn thiếu.
- Dùng mã khi chưa chạy thử hoặc chưa hiểu.
- Chỉnh kết quả đánh giá theo kỳ vọng.
- Commit `.env`, token hoặc bí mật.
- Bỏ qua việc khai báo sử dụng AI.
