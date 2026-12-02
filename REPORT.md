# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603088
Link fork GitHub: https://github.com/ductrinh318-hue/K5-L2-DAY18-NgoDucTrinh-2A202603088-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU Tesla T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa | Sau khi rà |
|---|---:|---:|---:|---:|---|
| test_real (24 ảnh) | 113 | 1 | 6 | 29 | 95 car, 25 person |
| real_train (30 ảnh) | 143 | 2 | 6 | 32 | 137 car, 14 person |

Nhãn YOLO26x gán sẵn có nhiều box thừa hơn box thiếu, nên số box xóa (29 ở tập test, 32 ở tập train) lớn hơn nhiều so với số box thêm. Lỗi rõ nhất là box `car` nằm trên nắp capo và taplo của chính xe quay ở đáy ảnh r019 và r030, đây không phải xe khác nên tôi xóa. Model cũng hay gán `person` cho người đang đi xe đạp (r026, r031, r033, r034); theo quy tắc lab tôi bỏ các trường hợp này. Box thêm chủ yếu là xe đậu nhỏ ở xa hoặc bị che một phần, tôi vẽ box sát phần nhìn thấy, không nội suy phần bị che.

Trường hợp khó quyết định là r016: phía xa bên trái có vài xe đậu chỉ khoảng 18×11 pixel trên ảnh gốc, sát ngưỡng 12×12 của quy tắc. Tôi chỉ giữ xe nhìn rõ hình dạng và đủ cỡ, áp dụng cùng một cách cho mọi ảnh. Ảnh r012 cũng khó vì thiếu sáng và ngược sáng, phải phóng to mới phân biệt được xe đậu trong bãi với nền tối; người đi xe đạp giữa đường trong ảnh này tôi để trống.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.8 | 67.4 | 32.2 | 91.5 |
| synth_only | 30.2 | 40.4 | 20.1 | 95.5 |

Model chỉ học ảnh mô phỏng đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ còn 30.2 trên ảnh thật, gap 65.3 điểm. Lỗi chủ yếu là bỏ sót chứ không phải đoán sai: recall của synth_only chỉ 26.7 (tìm được 32 trên 120 vật) trong khi precision là 76.2, còn cao hơn real_only. Nghĩa là khi đã dự đoán thì thường đúng, nhưng phần lớn vật thật model không nhận ra.

Trong `synth_only_misses.jpg`, ảnh r028 gần như toàn khung đỏ: hàng xe đậu sát nhau bên trái, người đứng ở xa và chiếc xe trắng ở rất gần bị cắt ở mép phải đều bị bỏ sót. Ở r021 (ảnh tối, ngược sáng), cả hàng xe đậu chồng lên nhau bị sót; chiếc xe phía trước có dự đoán vàng nhưng box lệch nên IoU dưới 0,5 và vẫn bị tính là bỏ sót. Model chỉ bắt được xe cỡ vừa, nhìn rõ toàn thân ở giữa đường. Khác biệt giữa hai miền là ảnh CARLA render sạch, vật thể thường đứng riêng và thấy trọn, còn ảnh thật có xe đậu dày che nhau, vật bị cắt ở mép, ngược sáng, phản chiếu kính chắn gió và taplo ở đáy ảnh, màu và độ tương phản khác hẳn.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt giữ `iterations` 400, `imgsz` 480, `freeze` 10 và seed 0. Ảnh mô phỏng được chọn ngẫu nhiên theo seed, không lọc theo ngày/đêm, mưa hay sương; mỗi lượt chỉ đổi một yếu tố so với lượt trước.

| Lượt | Thay đổi | AP50 thật | car | person | So với real_only |
|---|---|---:|---:|---:|---:|
| thu1 | 30 thật + 200 synth | 52.4 | 72.0 | 32.7 | +2.6 |
| thu2 | 30 thật + 100 synth | 53.6 | 68.1 | 39.1 | +3.8 |
| thu3 | thu2 + `fliplr` 0.5 | 52.1 | 71.2 | 33.0 | +2.3 |
| thu4 | thu3 + `style: fda` cho synth | 48.4 | 68.3 | 28.5 | −1.4 |
| thu5 | thu2 + ảnh thật lặp 3 lần | 52.1 | 68.8 | 35.5 | +2.3 |
| thu6 | thu2 + dán người vào ảnh thật | 50.9 | 66.8 | 35.0 | +1.1 |

thu1: giả thuyết là thêm 200 ảnh mô phỏng sẽ cho model thêm nhiều ví dụ vật thể. AP50 thật tăng lên 52.4, chủ yếu nhờ car (72.0), còn person gần như không đổi. Vì ảnh mô phỏng chiếm tới 200 trên 230 ảnh, tôi nghi model bị kéo về miền mô phỏng nên giảm xuống 100 ở lượt sau.

thu2: với 100 ảnh mô phỏng, AP50 thật đạt 53.6, cao nhất, và person tăng lên 39.1. Tỉ lệ ảnh thật lớn hơn giúp hai lớp cân bằng hơn, nên tôi giữ thu2 làm gốc cho các lượt sau.

thu3 (augmentation đơn giản): thêm lật ngang vì cảnh đường gần như đối xứng trái phải. Trong `thu3_batch.jpg`, ảnh train-s-01-0056 và train-s-01-0065 có chữ "CARLA" trên xe buýt bị ngược, chứng tỏ ảnh đã được lật, và box person vẫn ôm đúng người. Kết quả car tăng lên 71.2 nhưng person giảm còn 33.0, tổng giảm 1.5 điểm so với thu2. Batch này cũng cho thấy nhiều ảnh mô phỏng có xe buýt lớn không gán nhãn che phần lớn khung hình, đúng quy tắc bỏ xe buýt.

thu4 (augmentation nâng cao): giả thuyết là FDA mượn màu của ảnh train thật sẽ làm ảnh mô phỏng giống ảnh thật hơn và thu hẹp gap. Kết quả ngược lại, AP50 thật giảm còn 48.4, thấp hơn cả real_only. Trong `thu4_augmented.jpg`, bản FDA có các mảng màu tím, xanh loang lổ và vùng chói sáng giả trên mặt đường và bầu trời, đặc biệt ở ảnh đêm, không giống ảnh thật. Box vẫn đúng vị trí vì FDA không đổi hình học, nhưng ngoại hình vật bị nhiễu làm model học sai. Tôi không giữ FDA.

thu5: lặp 30 ảnh thật 3 lần để tăng trọng số miền thật. AP50 thật 52.1, thấp hơn thu2; recall tăng lên 60.0 nhưng precision giảm còn 69.2 (32 dự đoán sai). Lặp lại cùng một ảnh không thêm thông tin mới mà có thể làm model học thuộc tập train.

thu6 (augmentation nâng cao): person là lớp yếu nhất vì tập train thật chỉ có 14 người, nên tôi dán tối đa 3 người cắt từ simulator vào bản sao 30 ảnh thật. Trong `thu6_augmented.jpg`, có ảnh được dán một người đang băng qua đường với cỡ hợp lý, nhưng có ảnh người dán rất nhỏ ở xa hoặc không được dán người nào, và người CARLA trông khác người thật về màu và ánh sáng. Person không tăng mà giảm còn 35.0, AP50 thật 50.9. Giả thuyết bị bác bỏ, nên tôi dừng thử nghiệm và chọn thu2.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.8 | 67.4 | 32.2 | 61.7 | 68.5 | 91.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.2 | 40.4 | 20.1 | 26.7 | 76.2 | 95.5 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.6 | 68.1 | 39.1 | 56.7 | 74.7 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.4 | 72.0 | 32.7 | 55.0 | 77.6 | 99.6 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 52.1 | 71.2 | 33.0 | 59.2 | 74.0 | 99.8 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 52.1 | 68.8 | 35.5 | 60.0 | 69.2 | 100.0 |
| thu6 | 30+100+30 | 400 | 480 | 10 | 50.9 | 66.8 | 35.0 | 60.0 | 69.2 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 48.4 | 68.3 | 28.5 | 55.0 | 73.3 | 99.8 |

Cấu hình đã chọn: thu2

Tôi chọn thu2 (30 ảnh thật + 100 ảnh mô phỏng, không augmentation), AP50 trên 24 ảnh thật là 53.6, cao hơn real_only 3.8 điểm; person tăng từ 32.2 lên 39.1, car từ 67.4 lên 68.1. Trộn một lượng vừa phải ảnh mô phỏng có ích, còn 200 ảnh, lật ngang, FDA, lặp ảnh thật và dán người đều không cải thiện thêm. FDA là thay đổi gây hại nhất (−5.2 điểm so với thu2) vì tạo ra mảng màu giả.

Giới hạn lớn nhất là tôi dùng cùng 24 ảnh thật (120 vật, trong đó chỉ 25 person) để so và chọn cả 6 cấu hình. Các lượt chỉ chênh nhau 1–3 điểm, tương đương vài vật được tìm thấy hay bỏ sót, nên thứ hạng có thể do nhiễu. Chọn cấu hình tốt nhất trên chính tập này cũng làm số 53.6 bị lạc quan hơn so với tập chấm riêng. Mỗi cấu hình chỉ chạy một seed, mà đổi seed còn đổi cả nhóm ảnh mô phỏng được chọn. Muốn kết luận chắc hơn cần chạy thu2 và real_only với vài seed và đánh giá trên một tập ảnh thật lớn hơn chưa dùng để chọn.
