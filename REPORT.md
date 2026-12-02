# Báo cáo Day 18

Mã số: 2A202603197
Link fork GitHub: https://github.com/ngmanhdunggg/K5-L2-DAY18-NguyenManhDung-2A202603197-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA Tesla T4, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Bài sử dụng 30 ảnh thật để train, 24 ảnh thật để so cấu hình, 448 ảnh synthetic để chọn train và 24 ảnh synthetic để đo gap. Hai lớp là person và car. Sau lần sửa nhãn cuối, cả hai baseline và bốn thử nghiệm đều được chạy lại trên cùng bộ nhãn có mã kiểm tra 73cfb9a9cac4.

| Tập | Car | Person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 107 | 24 | 124 | 4 | 3 | 15 |
| real_train (30 ảnh) | 141 | 15 | 140 | 3 | 13 | 34 |

Các số trên lấy từ lệnh labels sau bước lọc box của công cụ. Một lỗi trong nhãn ban đầu là box car ở sát đáy ảnh: r019.jpg có box (0, 274, 182, 300), r045.jpg có box (171, 268, 427, 300). Hai box này đã được xóa trong lần sửa cuối. Có thể đối chiếu trong results/test_labels.jpg và results/train_labels.jpg.

Hai trường hợp phân vân nhất khi rà là vật quá nhỏ và xe bị che. Theo GUIDE.md, bỏ vật nhỏ hơn khoảng 12×12 pixel và vẽ box sát phần nhìn thấy. Công cụ xuất dữ liệu dùng ngưỡng diện tích 144 pixel², vì vậy không phải cứ một cạnh dưới 12 pixel là tự động bị bỏ. Với xe bị che, phần khó là xác định ranh giới còn nhìn thấy để không vẽ thêm phần khuất.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 58.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.2 | 63.2 | 41.3 | 89.0 |
| synth_only | 41.9 | 51.1 | 32.7 | 100.0 |

Domain gap được tính từ hàng synth_only: 100.0 − 41.9 = 58.1 điểm AP50. Model chỉ train synthetic đạt điểm cao trên ảnh mô phỏng nhưng giảm mạnh trên ảnh thật. AP50 person thấp hơn car ở cả hai baseline trên tập ảnh thật.

Trong results/synth_only_misses.jpg, r028.jpg có nhiều vật ở xa bị bỏ sót. Đối chiếu dự đoán với nhãn ở confidence 0.25 và IoU 0.5 cho thấy 15 box bị bỏ sót trong ảnh này. Nhiều box đỏ nằm trên xe và người nhỏ phía xa, trong khi xe lớn gần máy ảnh vẫn có box xanh. Ảnh thật có bóng cây, vùng tối, vật nhỏ và che khuất. Ảnh synthetic trong batch có bề mặt và hình dáng đồng đều hơn, dù có cảnh đêm và mặt đường ướt. Đây là khác biệt quan sát được, chưa chứng minh riêng yếu tố nào gây ra toàn bộ domain gap.

## 3. Quá trình thử nghiệm

Tất cả các lượt dùng seed 0, iterations 400, imgsz 480 và freeze 10. Không dùng test_real để train hay lấy màu tham chiếu. Mỗi thử nghiệm trộn dùng 30 ảnh thật một lần. Synthetic được lấy mẫu theo cơ chế của lab với seed 0, không lọc riêng ngày/đêm, mưa, sương hoặc dùng danh sách exclude. Hai số lượng đã thử là 200 và 100 ảnh. Không tạo bản sao offline và không sửa scripts/augment.py.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Quyết định tiếp theo |
|---|---|---:|---|
| thu1 | Thêm 200 ảnh synthetic vào 30 ảnh thật có thể cải thiện phát hiện; chưa bật augmentation. | 57.0 | Tăng 4.8 điểm so với real_only; thử giảm synthetic. |
| thu2 | Giảm synthetic từ 200 xuống 100, giữ các cấu hình khác như thu1. | 57.2 | Chênh 0.2 điểm còn nhỏ; dùng cấu hình này để thử riêng lật ngang. |
| thu3 | Từ thu2, chỉ thêm fliplr=0.5 để tăng sự đa dạng hướng ảnh. | 58.7 | Tăng 1.5 điểm so với thu2; giữ lật ngang và thử thêm mosaic. |
| thu4 | Từ thu3, chỉ thêm mosaic=0.5 để kiểm tra tác động ghép ảnh tới phát hiện vật nhỏ. | 58.0 | Giảm 0.7 điểm so với thu3; chưa chọn mosaic cho cấu hình cuối. |

Trong results/thu3_batch.jpg, vật thể vẫn nhận ra được và box nằm trên người, xe sau biến đổi. r046.jpg có box quanh xe lớn phía trước và các xe nhỏ hai bên; r059.jpg có nhiều xe nhỏ ở xa. Nhận xét này chỉ dựa trên ảnh batch được lưu, không xác nhận mọi batch đều hoàn hảo.

Trong results/thu4_batch.jpg, các mảnh cảnh được ghép lại và một số vật thể, box bị cắt tại mép ghép. Người và xe trong nhiều mảnh vẫn nhận ra được nhưng bố cục kém liên tục hơn ảnh gốc. Mosaic có thể thay đổi ngữ cảnh và mức độ cắt vật thể; đây là giả thuyết giải thích kết quả giảm, chưa khẳng định nguyên nhân. Cột Aug bằng 0 do không có bản sao offline; fliplr và mosaic được áp dụng lúc train.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.2 | 63.2 | 41.3 | 55.0 | 76.6 | 89.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.9 | 51.1 | 32.7 | 35.9 | 85.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 58.7 | 68.8 | 48.6 | 61.8 | 73.0 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 58.0 | 68.3 | 47.6 | 59.5 | 72.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.2 | 68.3 | 46.1 | 61.1 | 75.5 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.0 | 68.1 | 46.0 | 58.0 | 73.1 | 100.0 |

Cấu hình được chọn: thu3 (experiments/thu3.json). Cấu hình dùng 30 ảnh thật, 100 ảnh synthetic và lật ngang xác suất 0.5, đạt 58.7 AP50 trên 24 ảnh thật. So với real_only đạt 52.2, mức tăng là 6.5 điểm AP50. AP50 car tăng từ 63.2 lên 68.8, person tăng từ 41.3 lên 48.6. Recall tăng từ 55.0 lên 61.8 nhưng precision giảm từ 76.6 xuống 73.0, cho thấy có đánh đổi tại ngưỡng confidence 0.25.

Trong các lượt đã chạy, trộn synthetic và lật ngang cho kết quả tốt hơn baseline, còn thêm mosaic chưa cải thiện thêm. Tuy nhiên, chỉ có 24 ảnh thật để so nhiều cấu hình và mỗi cấu hình mới chạy một seed. Chênh lệch nhỏ có thể phụ thuộc mẫu ảnh và quá trình huấn luyện; chọn cấu hình trên cùng tập này có nguy cơ thiên lệch. Kết quả 58.7 chưa phải điểm trên tập chấm riêng của Coach và chưa chứng minh mức cải thiện tương tự khi triển khai. Nếu có thêm thời gian, cần chạy nhiều seed và đánh giá trên tập ảnh thật độc lập.
