# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603054
Link fork GitHub: https://github.com/gloryTran04/K5-L23-DAY18-TranQuangVinh-2A202603054-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · NVIDIA Tesla T4 GPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `python scripts/lab.py labels` trên hai tập ảnh thật đã rà soát như sau:
- Tập `test_real` (24 ảnh): tổng cộng **98 `car`, 25 `person`** — so với nhãn gán sẵn: **giữ nguyên 87, chỉnh 29, thêm 7, xóa 27**.
- Tập `real_train` (30 ảnh): tổng cộng **140 `car`, 17 `person`** — so với nhãn gán sẵn: **giữ nguyên 132, chỉnh 11, thêm 14, xóa 34**.

Qua rà soát từng ảnh một, mô hình gán sẵn YOLO26x bộc lộ bốn nhóm lỗi hệ thống điển hình:
1. **Nhận nhầm mũi xe/taplo gắn camera hành trình thành `car`:** Xuất hiện dày đặc ở dải đáy ảnh `y ≈ 266–300` (28 box trong `real_train` và 2 box trong `test_real`), thậm chí nhiều ảnh như `r047.jpg`, `r050.jpg`, `r058.jpg` bị chồng đúp 2 box lên cùng một taplo.
2. **Gán nhầm người đi xe hai bánh và biển báo:** Ở `r011.jpg`, `r025.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`, người đang đạp xe trên làn xe đạp bị gán thành `person`; ở `r031.jpg` biển hiệu công viên màu xanh bên phải bị gán nhầm là `car`, còn ở `r030.jpg` người đi xe tay ga trên lề phải cũng bị gán nhầm thành `car`.
3. **Box chồng đúp và vượt biên vật che khuất:** Ví dụ `r015.jpg` có box ô tô bên phải kéo tràn xuống vùng taplo (`ybr = 299`), hoặc `r028.jpg`, `r032.jpg` có hai box trùng lặp trên cùng một thân xe.
4. **Bỏ sót người đi bộ và xe ở xa/bị che một phần:** Đặc biệt ở `r058.jpg`, nhóm 4 người đi bộ sang đường bên phải chỉ được gán 1 nửa box chân; `r068.jpg` và `r069.jpg` bỏ sót người đi bộ trong bóng râm. Sau khi rà xong, tập `real_train` vẫn chỉ có 17 mẫu `person` so với 140 mẫu `car`, cho thấy sự khan hiếm mẫu `person` trên ảnh thật.

**Trường hợp khó quyết định:** Ở ảnh `r029.jpg` (`x = 321..347, y = 135..185`), một người dừng sát mép vỉa hè trong tư thế ngồi trên yên xe đạp, hai tay nắm ghi-đông và bánh xe kẹp giữa hai chân (khác với người đang đạp xe giữa đường ở `r031.jpg`). Vì đối tượng vẫn đang ngồi điều khiển trên xe đạp chứ không phải người đi bộ độc lập, mình quyết định **xóa box** để tuân thủ nhất quán quy tắc loại bỏ người đang đi xe đạp/xe máy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): …

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | … | … | … | … |
| synth_only | … | … | … | … |

…

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

…

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

…
