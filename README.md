# ResNet-18 trên Oxford Flowers 102

Bài thực hành Deep Learning về transfer learning. Notebook dùng trọng số ImageNet, đóng băng phần trích xuất đặc trưng và huấn luyện lớp phân loại với 102 đầu ra.

## Notebook

[Thực hành 2 · ResNet-18 trên Oxford Flowers 102](Thuc_hanh_2_ResNet18_Oxford_Flowers102.ipynb)

Mở notebook trong Google Colab, Jupyter hoặc VS Code với kernel Python 3. Chạy các ô từ trên xuống. Lần đầu cần Internet để tải thư viện, dữ liệu và trọng số. Đặt `CHAY_THU = True` để kiểm tra nhanh. Để lấy kết quả đầy đủ, đặt `CHAY_THU = False`.

Notebook thử learning rate ở batch size 32, sau đó giữ learning rate được chọn để so sánh batch size 16, 32 và 64. Mỗi cấu hình ghi chỉ số theo epoch cho TensorBoard. Tập Validation dùng để chọn cấu hình và tập Test dùng để đánh giá cuối cùng.

## Nguồn dữ liệu

[Oxford 102 Category Flower Dataset · Visual Geometry Group, University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)

Bộ dữ liệu gồm 8.189 ảnh của 102 lớp. Notebook dùng `torchvision.datasets.Flowers102` để tải dữ liệu và giữ cách chia gốc gồm 1.020 ảnh Train, 1.020 ảnh Validation và 6.149 ảnh Test.

- [Ảnh gốc](https://thor.robots.ox.ac.uk/flowers/102/102flowers.tgz)
- [Nhãn ảnh](https://thor.robots.ox.ac.uk/flowers/102/imagelabels.mat)
- [Tệp chia tập](https://thor.robots.ox.ac.uk/flowers/102/setid.mat)
