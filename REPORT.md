# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính.

Mã số: 2A202603054
Link fork GitHub: https://github.com/gloryTran04/K5-L23-DAY18-TranQuangVinh-2A202603054-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · T4 GPU (device 0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `python scripts/lab.py labels` sau khi rà soát toàn bộ 54 ảnh thật như sau:
- **Tập `test_real` (24 ảnh):** tổng cộng **98 `car`, 25 `person`** (123 vật thể) — so với nhãn gán sẵn: **giữ nguyên 87, chỉnh 29, thêm 7, xóa 27**.
- **Tập `real_train` (30 ảnh):** tổng cộng **140 `car`, 17 `person`** (157 vật thể) — so với nhãn gán sẵn: **giữ nguyên 132, chỉnh 11, thêm 14, xóa 34**.

Qua kiểm tra trực quan từng khung hình, nhãn sơ bộ từ YOLO26x xuất hiện bốn nhóm lỗi hệ thống chính:
- **Nhận nhầm mũi xe/taplo gắn camera hành trình thành `car`:** Xuất hiện ở dải đáy ảnh `y = 266–300` (28 box trong `real_train` và 2 box trong `test_real` ở `r019.jpg`, `r030.jpg`); nhiều ảnh như `r047.jpg`, `r050.jpg`, `r058.jpg` thậm chí bị gán chồng 2 box trùng lên cùng một taplo.
- **Gán nhầm người đi xe hai bánh và vật thể nền:** Người đang đạp xe trên làn xe đạp ở `r011.jpg`, `r012.jpg`, `r018.jpg`, `r025.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg` bị gán nhầm thành `person`; biển hiệu công viên màu xanh bên phải ở `r031.jpg` và bụi cây tối ở `r077.jpg` bị gán nhầm là `car`; người đi xe tay ga ở `r030.jpg` cũng bị nhận nhầm là `car`.
- **Box chồng đúp hoặc kéo tràn qua vùng che khuất:** Ví dụ `r015.jpg` có box xe trắng bên phải kéo tràn xuống tận taplo (`ybr = 299`), hoặc `r028.jpg`, `r032.jpg` có hai box trùng nhau trên cùng một xe.
- **Bỏ sót vật thể nhỏ/trong bóng râm:** Ở `r058.jpg`, nhóm 4 người đi bộ sang đường bên phải chỉ được bắt 1 nửa box chân; `r068.jpg`, `r069.jpg` và `r027.jpg` bỏ sót người đi bộ dưới bóng cây. Đáng chú ý, sau khi làm sạch nhãn, `real_train` chỉ có 17 mẫu `person` (chiều cao trung vị ~27 px) so với 140 mẫu `car`, cho thấy sự mất cân bằng lớp rất lớn.

**Trường hợp khó quyết định:** Trong ảnh `r029.jpg` (`x = 321–347, y = 135–185`), một người dừng sát mép vỉa hè nhưng vẫn ngồi trên yên xe đạp, hai tay giữ ghi-đông và bánh xe kẹp giữa hai chân. Khác với người đi bộ dắt bộ hoàn toàn, đối tượng này vẫn đang ngồi điều khiển xe đạp nên mình quyết định **xóa box** để nhất quán tuyệt đối với quy tắc loại bỏ người đang đi xe đạp hoặc xe máy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.5 | 70.7 | 28.4 | 96.5 |
| synth_only | 31.2 | 42.3 | 20.1 | 95.5 |

Mô hình `synth_only` đạt **95.5 AP50** trên tập `test_synth` nhưng sụt mạnh xuống chỉ còn **31.2 AP50** trên `test_real` (chỉ bắt đúng 33/123 vật thể, Recall 26.8%), tạo ra mức domain gap rất lớn là **64.3 điểm AP50**. Ngay cả `real_only` dù chỉ học trên 30 ảnh thật vẫn đạt **49.5 AP50** trên ảnh thật (cao hơn `synth_only` 18.3 điểm), song lớp `person` của `real_only` rất yếu (**28.4 AP50**) do tập train thật chỉ có 17 người đi bộ.

Quan sát trực tiếp tệp [synth_only_misses.jpg](results/synth_only_misses.jpg), ở ảnh `r028.jpg` (ô trên trái), `synth_only` **bỏ sót toàn bộ 15/15 vật thể** (cả chiếc SUV trắng cỡ lớn ngay tiền cảnh bên phải lẫn 4 người đi bộ sang đường); tương tự ở `r011.jpg` (ô giữa trái), model chỉ nhận ra đúng 1 xe con màu trắng chính diện nhưng bỏ sót hoàn toàn chiếc xe tải trắng Penske cùng 3 người đi bộ và dãy xe ở ngã tư, hay ở `r015.jpg` bỏ sót xe bán tải giữa làn và cả nhóm 4 người đi bộ trên vỉa hè trái.

Nguyên nhân xuất phát từ ba khác biệt miền rõ rệt giữa ảnh thật và ảnh mô phỏng CARLA:
1. **Nhiễu cấu trúc & nhãn ngầm trong tập `synth`:** Có tới 248/448 ảnh `synth` bị ghép một chiếc xe buýt trắng chữ `"CARLA"` chắn ngang màn hình làm nền không gán nhãn (khiến `synth_only` học xu hướng kìm hãm dự đoán trên các thân xe trắng hình hộp lớn như xe tải Penske ở `r011.jpg` và SUV trắng ở `r028.jpg`), kèm các box khe hẹp suy biến dưới gầm xe buýt.
2. **Khác biệt chiếu sáng, thời tiết và kết cấu bề mặt:** 50% tập `synth` là cảnh đêm mưa/sương mù tối (`night = 1`), bề mặt đồ họa 3D nhẵn đều; trong khi `test_real` là ảnh ban ngày qua kính chắn gió thật có bóng cây loang lổ gắt (`r028.jpg`, `r032.jpg`), lóa sáng và nhiễu nén cảm biến.
3. **Lệch phân phối tỷ lệ kích thước và che khuất:** Người đi bộ trong `synth` đứng độc lập, kích thước lớn (trung vị cao ~70 px), ít bị che khuất; trái lại trên đường thật (`r015.jpg`, `r011.jpg`, `r026.jpg`), người đi bộ ở xa chỉ cao 20–35 px và xe đỗ nối đuôi che khuất nhau dày đặc.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

**Chiến lược lọc dữ liệu mô phỏng và cải tiến `scripts/augment.py`:**
- **Lọc `synth` (`experiments/synth_exclude.txt`):** Rà toàn bộ 448 ảnh `synth` và loại bỏ **260 ảnh nhiễu** gồm: 248 ảnh bị ghép xe buýt CARLA chắn ngang khung hình, 3 ảnh góc nhìn thứ ba chứa mui/nóc xe ego ở đáy ảnh được gán nhãn `car` (`mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001`), và 9 ảnh có box suy biến cực mảnh (`cao < 10 px` hoặc `diện tích < 144 px²`). Trong 188 ảnh sạch còn lại có **91 ảnh ban ngày (`night = 0`)** (90/91 ảnh có đủ cả `car` lẫn `person`). Hai mức số lượng synthetic được thử nghiệm khi trộn là **200 ảnh** và **90 ảnh**.
- **Chỉnh sửa hợp lệ trong `scripts/augment.py`:** (1) Giảm `beta` của FDA xuống `0.004` kèm pha trộn mượt biên độ để chuyển tông màu và độ sáng tổng thể từ `real_train` mà không sinh quầng màu loang ở góc ảnh; (2) lọc bỏ các patch vật thể cắt từ cảnh đêm quá tối (`luminance < 34`) và thêm hàm `harmonize_patch` cân bằng nhẹ độ sáng patch theo vùng nền xung quanh khi dán; (3) sửa điều kiện chồng lấn trong `paste_objects` thành hai chiều `overlap > 0.25 * min(area_new, area_old)` kèm giới hạn đáy `y <= 262` để vật dán nhỏ không bao giờ đè lên giữa thân xe lớn hoặc rơi vào vùng taplo camera, đồng thời chuẩn hóa chiều cao `person` dán về `24–60 px`.

**Diễn tiến 6 lượt thử nghiệm có đối chứng (đổi từng yếu tố rồi tổ hợp):**

- **Lượt 1 — `exp1_mix200` (Trộn thô lượng lớn synthetic):**
  - *Giả thuyết:* Thêm 200 ảnh `synth` vào 30 ảnh thật (`30+200+0`) giúp tăng lượng mẫu huấn luyện, nhưng tỷ lệ mô phỏng áp đảo (87%) và còn lẫn ảnh đêm/xe buýt chắn hình sẽ kìm hãm mức tăng trên lớp `person`.
  - *Thay đổi:* Từ `real_only`, đặt `synth: {"count": 200}`, giữ nguyên `400` bước, `imgsz = 480`, `freeze = 10`, không bật augmentation.
  - *Kết quả:* AP50 thật tăng nhẹ từ **49.5 → 52.4** (`+2.9`); `car` tăng lên **75.6** nhưng `person` gần như dẫm chân tại chỗ (**29.2** so với 28.4).
  - *Quyết định tiếp theo:* Lọc sạch ảnh đêm và ảnh lỗi qua `synth_exclude.txt`, giảm `synth.count` xuống `90` và lặp ảnh thật `real = 3` để cân bằng tỷ lệ thật–mô phỏng 1:1.

- **Lượt 2 — `exp2_mix90_clean` (Lọc sạch miền ban ngày & cân bằng tỷ lệ 90:90):**
  - *Giả thuyết:* Loại bỏ 260 ảnh lỗi cùng ảnh đêm (`night = 0`) và cân bằng `90 lượt ảnh thật + 90 ảnh synth sạch` sẽ cải thiện rõ rệt khả năng phát hiện `person` dù dùng chưa tới một nửa lượng ảnh synthetic so với `exp1`.
  - *Thay đổi:* Đặt `real = 3`, `synth = {"count": 90, "night": 0, "exclude": "experiments/synth_exclude.txt"}`, chưa bật augmentation.
  - *Kết quả:* AP50 thật đạt **52.5**, đặc biệt **AP50 `person` vọt từ 29.2 lên 34.2** (`+5.8` so với `real_only`), chứng minh lọc sạch nhiễu CARLA giúp học đúng đặc trưng người đi bộ. Tuy nhiên do lặp `real = 3` không có biến đổi ảnh nên `car` giữ ở mức **70.8** (dấu hiệu bắt đầu học thuộc lòng 30 khung hình thật).
  - *Quyết định tiếp theo:* Giữ nguyên tập trộn sạch `90+90` của `exp2` và bật riêng nhóm **augmentation đơn giản** để chống học vẹt và thu hẹp lệch màu/tỷ lệ.

- **Lượt 3 — `exp3_simple_aug` (Chỉ dùng Augmentation đơn giản lúc train):**
  - *Giả thuyết:* Biến đổi lật ngang (`fliplr = 0.5`), màu sắc (`hsv_h = 0.015, hsv_s = 0.45, hsv_v = 0.3`), dịch chuyển (`translate = 0.1`) và co giãn tỷ lệ (`scale = 0.4`) sẽ đa dạng hóa kích thước vật thể và làm mờ ranh giới màu giữa CARLA với camera thật.
  - *Thay đổi:* Từ `exp2`, chỉ bật các mục đơn giản trong `augment` (tắt hoàn toàn `mosaic/mixup/cutmix` và `offline`), giữ nguyên `400` bước, `imgsz = 480`.
  - *Kết quả:* AP50 thật tăng vọt **+8.5 điểm** so với `exp2` lên **61.0** (`+11.5` so với `real_only`): `car` đạt **78.2**, `person` đạt **43.9**, Recall tăng từ `54.5% → 64.2%`. Kiểm tra [exp3_simple_aug_batch.jpg](results/exp3_simple_aug_batch.jpg) (ví dụ các ô `r060.jpg`, `r069.jpg`, `train-s-04-0031.jpg`) xác nhận vật thể sau co giãn và đổi sáng vẫn rõ nét, các khung `0` (`person`) và `1` (`car`) bám khít vật thể.
  - *Quyết định tiếp theo:* Thử nghiệm tách riêng hai nhánh augmentation nâng cao — ghép ảnh `mosaic` online (`exp4`) và đổi phong cách `fda` + dán vật thể offline (`exp5`) — để đánh giá tác động độc lập ở độ phân giải `480`.

- **Lượt 4 — `exp4_adv_mosaic` (Augmentation nâng cao Online — `mosaic` ở `imgsz = 480`):**
  - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic = 0.8` trộn trực tiếp nền đường thật và nền CARLA trong cùng một ảnh huấn luyện.
  - *Thay đổi:* Từ `exp3`, bật thêm `mosaic = 0.8` và tăng `iterations = 600` bù cho giai đoạn `close_mosaic` cuối.
  - *Kết quả:* AP50 synth tăng lên **99.2**, nhưng AP50 thật đạt **57.1** (`car` 75.2, `person` 39.0 — vẫn cao hơn `exp2` +4.6 điểm nhưng thấp hơn `exp3` 3.9 điểm). Soát [exp4_adv_mosaic_batch.jpg](results/exp4_adv_mosaic_batch.jpg) (ô `train-s-03-0008.jpg`, `r069.jpg`) cho thấy box vẫn chuẩn xác tuyệt đối, nhưng khi ghép 4 ảnh vào khung `480×480`, mỗi ảnh con bị thu nhỏ một nửa (~240×150 px) làm các người đi bộ nhỏ (vốn chỉ cao ~25 px) co lại còn ~12 px nên khó học chi tiết ở `imgsz = 480`.
  - *Quyết định tiếp theo:* Kiểm tra nhánh nâng cao offline (`fda` + dán `paste_car`, `paste_person`) trước khi nâng độ phân giải `imgsz` lên `640` để giải bài toán vật thể nhỏ.

- **Lượt 5 — `exp5_adv_fda_paste` (Augmentation nâng cao Offline — FDA + dán vật thể ở `imgsz = 480`):**
  - *Giả thuyết:* Đổi phong cách màu FDA từ `real_train` và dán thêm `1–2 car`, `1–2 person` cỡ nhỏ lên 90 bản sao `synth` giúp lấp khoảng trống thiếu mẫu vật nhỏ.
  - *Thay đổi:* Từ nền `exp3` (không `mosaic`), bật `offline: {"copies": 1, "apply_to": "synth", "style": "fda", "paste_car": 2, "paste_person": 2, "blur": 0.4, "jpeg": 15}`, `iterations = 600`, `imgsz = 480`.
  - *Kết quả:* AP50 synth đạt tuyệt đối **100.0**, AP50 thật đạt **54.7** (`car` 76.5, `person` 32.9). Soát [exp5_adv_fda_paste_augmented.jpg](results/exp5_adv_fda_paste_augmented.jpg) xác nhận thuật toán `fda` và `paste_objects` cải tiến hoạt động rất sạch: bầu trời xám mù của CARLA chuyển sang sắc xanh dịu giống ảnh thật, không hề có quầng màu, các xe và người dán thêm nằm đúng phối cảnh mặt đường và không đè lên vật thể gốc. Tuy nhiên ở `imgsz = 480` kết hợp thêm `blur = 0.4` + `scale` co nhỏ, các patch `person` dán cỡ nhỏ bị mờ chi tiết dẫn đến tăng nhẹ dự đoán nhầm (FP = 31).
  - *Quyết định tiếp theo:* Bỏ `blur`, tăng tỷ trọng ảnh thật lên `real = 4` (120 lượt ảnh thật cân đối với 90 synth gốc + 90 bản sao FDA+paste), kết hợp `mosaic = 0.75` + simple aug và **nâng `imgsz` lên `640`** (`iterations = 800`) để bảo toàn độ phân giải cho cả `mosaic` lẫn vật thể dán cỡ nhỏ.

- **Lượt 6 — `exp6_best_640` (Tổ hợp toàn diện ở độ phân giải `imgsz = 640`):**
  - *Giả thuyết:* Ở `imgsz = 640` (phóng lớn ~1.33 lần chiều rộng/cao trên lưới đặc trưng P3 stride-8), các vật thể nhỏ từ `mosaic` và `paste_person`/`paste_car` giữ nguyên được hình thái sắc nét, phát huy cộng hưởng toàn bộ lợi thế của lọc dữ liệu, FDA, dán vật thể và biến đổi online.
  - *Thay đổi:* `real = 4` (120), `synth = 90` (lọc sạch ban ngày), `offline` (`copies = 1` trên `synth`, `style = "fda"`, `paste_car = 2`, `paste_person = 2`, `jpeg = 12`, bỏ `blur`), `augment` (`fliplr = 0.5`, `HSV`, `translate = 0.1`, `scale = 0.45`, `mosaic = 0.75`), `imgsz = 640`, `iterations = 800`, `freeze = 10`.
  - *Kết quả:* Đạt đỉnh toàn diện **66.4 AP50 trên ảnh thật** (`+16.9` điểm so với `real_only` và `+5.4` điểm so với `exp3`), trong đó **`car` đạt 83.9** (`+13.2`), **`person` đạt 48.9** (`+20.5`), Recall tăng vọt lên **74.0%** (bắt đúng 91/123 vật thể) và Precision đạt **76.5%** (FP chỉ 28, thấp hơn cả `real_only`), đồng thời AP50 synth đạt **99.6**. Kiểm tra [exp6_best_640_batch.jpg](results/exp6_best_640_batch.jpg) (các ô `m003_c1.jpg`, `r068.jpg`, `train-s-03-0008_c1.jpg`) thấy rõ cả vật thể gốc lẫn vật thể dán thêm trong khung ghép mosaic đều sắc nét và khớp chuẩn xác từng bounding box.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.5 | 70.7 | 28.4 | 55.3 | 70.1 | 96.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.2 | 42.3 | 20.1 | 26.8 | 78.6 | 95.5 |
| exp6_best_640 | 120+90+90 | 800 | 640 | 10 | 66.4 | 83.9 | 48.9 | 74.0 | 76.5 | 99.6 |
| exp3_simple_aug | 90+90+0 | 400 | 480 | 10 | 61.0 | 78.2 | 43.9 | 64.2 | 74.5 | 98.1 |
| exp4_adv_mosaic | 90+90+0 | 600 | 480 | 10 | 57.1 | 75.2 | 39.0 | 61.0 | 70.8 | 99.2 |
| exp5_adv_fda_paste | 90+90+90 | 600 | 480 | 10 | 54.7 | 76.5 | 32.9 | 62.6 | 71.3 | 100.0 |
| exp2_mix90_clean | 90+90+0 | 400 | 480 | 10 | 52.5 | 70.8 | 34.2 | 54.5 | 74.4 | 95.1 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 52.4 | 75.6 | 29.2 | 57.7 | 75.5 | 99.8 |

**Cấu hình được chọn:** **`exp6_best_640`** ([exp6_best_640.json](experiments/exp6_best_640.json)).
- **Chênh lệch so với `real_only`:** Cải thiện **+16.9 điểm AP50** trên tập ảnh thật (`66.4` so với `49.5`), trong đó lớp `car` tăng **+13.2 điểm** (`70.7 → 83.9`) và lớp thiểu số `person` tăng **+20.5 điểm** (`28.4 → 48.9`); Recall tăng mạnh **+18.7 điểm phần trăm** (`55.3% → 74.0%`) đồng thời Precision cũng tăng **+6.4 điểm phần trăm** (`70.1% → 76.5%`). Đối chiếu [exp6_best_640_misses.jpg](results/exp6_best_640_misses.jpg) cho thấy phần lớn xe và người đi bộ bị bỏ sót ở baseline (như xe tải Penske ở `r011.jpg`, xe bán tải ở `r015.jpg`, hàng xe ở `r028.jpg`) đều đã được phát hiện chính xác; các ca còn sót chủ yếu là người ở rất xa hoặc bị che khuất nặng dưới bóng râm (`r015.jpg`, `r028.jpg`).
- **Bài học cốt lõi:** Dữ liệu synthetic thô không tự động giúp mô hình tốt lên mạnh mẽ nếu trộn mù quáng (`exp1` chỉ +2.9 điểm); chìa khóa thu hẹp domain gap nằm ở sự kết hợp đồng bộ ba tầng: **(1) chọn lọc dữ liệu sạch đúng miền** (loại bỏ ảnh ghép xe buýt nhiễu, mui xe ego và ảnh đêm), **(2) hài hòa màu sắc/chiếu sáng cùng biến đổi tỷ lệ** (`HSV`, `scale`, `FDA`, dán bổ sung lớp thiểu số `person`), và **(3) độ phân giải đầu vào tương thích** (`imgsz = 640`) để các phép ghép `mosaic` và dán vật thể nhỏ không bị mất chi tiết.

**Giới hạn của bằng chứng khi chọn cấu hình trên cùng 24 ảnh `test_real`:**
1. **Thiên lệch chọn lọc (Selection bias / Adaptive overfitting):** Khi dùng chung một tập `test_real` vừa để quan sát kết quả trung gian vừa để ra quyết định chọn cấu hình cuối cùng qua nhiều lượt thử, tập test thực chất đã đóng vai trò như tập validation, nên mức tăng +16.9 điểm có thể hơi lạc quan hơn hiệu năng thực tế trên tập chấm ẩn hoàn toàn mới.
2. **Phương sai mẫu lớn trên tập đánh giá nhỏ:** Tập `test_real` chỉ gồm 24 khung hình với vỏn vẹn **25 vật thể `person`**; mỗi một người đi bộ bắt thêm hoặc bỏ sót ở ngưỡng biên IoU 0.5 có thể làm dao động vài điểm AP50 của lớp `person`.
3. **Phạm vi bối cảnh hẹp:** Cả 24 ảnh đều trích từ một góc gắn camera hành trình vào ban ngày nắng ráo tại ngoại ô Mỹ (Udacity), do đó kết quả này chưa chứng minh được khả năng tổng quát hóa sang điều kiện ban đêm, trời mưa lóa đèn hay giao thông đô thị mật độ xe máy cao nếu chưa có tập kiểm thử độc lập đa điều kiện.
