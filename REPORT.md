# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603853`   **Seed (in từ set_student):** `746459047`

## 0. Kết quả
Accuracy val của bản nộp **91.60%** (`train 100.0%`, `macro-F1 88.98%`, biển STOP lớp 14 đạt precision `0.97` / recall `0.99`) · Số lần chạy trong `runs.csv`: **39** · Đã sinh `submission/model.pt`, `submission/config.json` và `submission/predictions.csv` (`12 630` dự đoán).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **`check_step0(CONFIG_A)`:** `loss bước 0 = 3.77`, khớp với `ln 43 = 3.76` → loại trừ lỗi khởi tạo trọng số, hàm loss cross-entropy và nhãn 43 lớp.
- **`overfit_one_batch` (16 ảnh, 200 bước):** Cấu hình A (`normalize=False`) chỉ giảm loss từ `3.7497` xuống `1.5804` (chưa học thuộc được); khi bật `normalize=True`, loss tụt từ `3.7693` xuống `0.0163` → loại trừ lỗi code huấn luyện, chứng tỏ nguyên nhân nằm ở **thang đo đầu vào**.
- **`feature_stats(data)`:** `HOG (1764 cột)` có trung bình `0.019…0.318`, độ lệch chuẩn `0.047…0.205`; `màu (48 cột)` có trung bình `0.267…0.390`, độ lệch chuẩn `0.186…0.275` — các đặc trưng đều lệch dương và độ lệch chuẩn chênh nhau gần 6 lần.
- **Trước / sau:** Khi bật chuẩn hoá (`B`), accuracy val nhảy vọt từ **45.87%** (`A`) lên **89.22%** (`B`).

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| A | Khởi điểm | — | 60.0 | 45.87 | underfit | Chưa chuẩn hoá đầu vào, thang đo lệch làm SGD học rất chậm |
| B | A | `normalize=True` | 80.0 | 89.22 | ổn | Đưa 1812 đặc trưng về mean 0, std 1 giúp tối ưu nhanh hơn |
| C | B | `momentum=0.9` | 90.0 | 91.01 | ổn | Giữ đà gradient, giảm dao động, hội tụ sâu hơn |
| D | C | `lr=1e-4 / 1e-3 / 0.1 / 0.5` | 90 / 90 / 92 / 45 | 50.36 / 89.07 / 83.90 / 25.25 | underfit → dao động → phân kỳ | `lr` nhỏ học chưa kịp; `0.1` dao động (`val_loss` lên 5.51); `0.5` nổ gradient |
| E | C | `adam / adamw / rmsprop` (`lr=0.01`) | 70 / 85 / 85 | 86.49 / 86.49 / 86.80 | dao động / kém hơn C | `lr=0.01` chọn cho SGD là quá lớn với các optimizer thích nghi |
| F | C | `batch_size=16 / 1024` | 75 / 70 | 90.59 / 89.56 | ồn / underfit nhẹ | Batch 16 chạy lâu (40.3s); batch 1024 ít bước cập nhật mỗi epoch |
| F-lr | F (`BS=1024`) | `lr=0.03 / 0.1` | — | 90.83 / 90.96 | cải thiện | Tăng `lr` giúp bù số bước cập nhật ít của batch lớn |
| G | C | `hidden=(64,) / (512,256) / (1024,512,256)` | — | 90.85 / 91.42 / 91.01 | ổn / bắt đầu thừa dung lượng | `(512, 256)` tăng nhẹ val; mạng quá to dễ học vẹt nếu chưa regularize |
| H | G (`1024,512,256`) | `epochs=40` | — | 90.85 | overfit | `train` đạt 100%, `val` không tăng thêm so với 10 epoch |
| M | C | `hidden=(256,)*6`, `relu / tanh / sigmoid` | 85 / 80 / 50 | 76.38 / 85.37 / 5.43 | overfit (`relu/tanh`), biến mất (`sigmoid`) | `sigmoid` có đạo hàm $\le 0.25$ nhân dồn 6 lớp → tỉ số gradient `6.05e-05` |
| I | C | `dropout=0.2 / 0.4 / 0.5` | 92 / 90 / 90 | 91.73 / 92.07 / 91.89 | ổn, giảm overfit | Tắt ngẫu nhiên nơ-ron chống học vẹt; `0.4` đạt val cao nhất (`92.07%`) |
| J | C | `weight_decay=1e-4 / 5e-4 / 1e-3` | — | 91.01 / 91.06 / 91.19 | ổn | Phạt trọng số lớn giúp tổng quát hoá nhích nhẹ |
| K | C | `scheduler=cosine / onecycle` | — | 90.96 / 90.96 | ổn | Hạ `lr` về cuối trên mạng `(128,)` giữ val quanh mức C |
| L | C | `input_noise=0.05 / 0.1` | — | 91.03 / 90.93 | ổn | Nhiễu nhẹ `0.05` giữ ổn định, `0.1` hơi làm mờ đặc trưng |
| final | I (`dropout=0.4`) | `hidden=(512, 256)` | 92.0 | 91.60 | ổn | Kết hợp mạng rộng hơn với `dropout=0.4` |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit — Thí nghiệm `A` (`L.viz.curves(rA)`):** Đường loss train và val cùng cao và vẫn đang dốc xuống tới epoch 10 (`val 45.9%`), vì đầu vào chưa chuẩn hoá khiến SGD học quá chậm; sửa bằng bật `normalize=True` (thí nghiệm B tăng lên `89.2%`).
2. **Phân kỳ / Gradient nổ — Thí nghiệm `D` (`lr=0.5`):** `val` tụt xuống `25.25%`, `val_loss = Infinity`, chuẩn gradient vọt lên `~3.2e16`, vì bước nhảy `0.5` kèm `momentum=0.9` vượt quá đáy loss; sửa bằng giảm `lr` về `0.01`.
3. **Gradient biến mất — Thí nghiệm `M` (`sigmoid` 6 lớp, `L.viz.gradients`):** `val` chỉ đạt `5.43%` (bằng lớp đông nhất), tỉ số gradient `lớp đầu / lớp cuối = 6.05e-05`, vì đạo hàm sigmoid $\le 0.25$ nhân dồn qua 6 lớp; sửa bằng dùng `ReLU`, khởi tạo He/Xavier, BatchNorm hoặc skip connection.

## 3. Cấu hình cuối
- **Cấu hình `final`:** `hidden=(512, 256)`, `activation="relu"`, `optimizer="sgd"`, `lr=0.01`, `momentum=0.9`, `batch_size=128`, `epochs=10`, `dropout=0.4`, `normalize=True` → `val = 91.60%`, `train = 100.0%`, `macro-F1 = 88.98%`.
- **3 lần chạy tốt nhất (`runs.csv`):** `#29 [I] dropout=0.4` (**92.07%**), `#30 [I] dropout=0.5` (**91.89%**), `#28 [I] dropout=0.2` (**91.73%**).
- **3 lần chạy tệ nhất (`runs.csv`):** `#27 [M] sigmoid 6 lớp` (**5.43%**), `#9 [D] lr=0.5` (**25.25%**), `#1 [A] khởi điểm` (**45.87%**).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Mức chênh giữa `I (dropout=0.4)` (`92.07%`) và `final` (`91.60%`) là `0.47` điểm — gần với biên độ dao động tự nhiên của seed (`0.2–0.5` điểm), nên chưa chắc tuyệt đối cấu hình nào hơn trên tập test ẩn.
- **Giới hạn của `val` & mất cân bằng lớp:** Tập `val` chỉ có `3 870` ảnh và mất cân bằng lớp mạnh (`macro-F1 = 88.98%` thấp hơn accuracy `91.60%`); các lớp hiếm như lớp 40 (`Roundabout mandatory`, recall `0.10`) và lớp 37 (`Go straight or left`, recall `0.13`) vẫn yếu.
- **Điều chưa thử:** Chưa thử `AdamW` ở `lr = 1e-3`, chưa tăng `epochs` lên `20` khi dùng `dropout=0.4`, và chưa kết hợp `scheduler="cosine"` cùng `final`.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
Tôi sẽ lấy cấu hình `final` làm mốc, lần lượt thử từng bước: (1) tăng `epochs` lên `20` để bù tốc độ học chậm lại do `dropout=0.4`, và (2) thêm `scheduler="cosine"` (hoặc thử `AdamW` với `lr=1e-3`). Dự đoán `val` có thể tăng lên khoảng **92.2%–93.0%** và cải thiện `macro-F1` ở các lớp hiếm.
