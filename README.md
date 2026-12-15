# F1 2027 Championship Predictor

Ứng dụng dự đoán kết quả Giải vô địch F1 2027 bằng Machine Learning kết hợp mô phỏng Monte Carlo. Dữ liệu lịch sử (2024–2026) và lịch thi đấu được lấy từ [Jolpica API](https://api.jolpi.ca/ergast/f1/).

## Tính năng

- Hiển thị xác suất vô địch và xác suất kết thúc ở các vị trí đầu bảng.
- Ước lượng điểm cuối mùa và phân bố điểm của từng tay đua.
- Xem lịch sử vị trí, phong độ ước lượng và tỷ lệ DNF.
- Tự nhận diện các chặng còn lại và chặng Sprint từ lịch thi đấu.
- Điều chỉnh số lần mô phỏng, hệ số suy giảm phong độ, độ ngẫu nhiên và random seed.

## Yêu cầu

- Python 3.9 trở lên
- Kết nối Internet để lấy dữ liệu từ Jolpica API

## Cài đặt

Tạo môi trường ảo và cài các thư viện cần thiết:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Cài dependencies:

```bash
python -m pip install requests numpy pandas streamlit plotly scikit-learn
```

## Chạy ứng dụng web

Từ thư mục dự án, chạy:

```bash
streamlit run app.py
```

Streamlit sẽ hiển thị địa chỉ để mở ứng dụng trong trình duyệt. Dữ liệu mùa giải được cache trong 30 phút; dùng nút tải lại ở thanh bên để làm mới dữ liệu.

## Dự đoán mùa 2027 bằng Machine Learning (`predict_f1_ml.py`)

```bash
python predict_f1_ml.py
```

Script thu thập dữ liệu lịch sử từ các mùa `2024–2026`, thực hiện Feature Engineering (phong độ tay đua, sức mạnh đội đua, tỷ lệ DNF, thành tích theo trường đua) và so sánh 6 mô hình ML (`LinearRegression`, `Ridge`, `RandomForest`, `GradientBoosting`, `HistGradientBoosting`, `MLPRegressor`) theo tập Train (`2024–2025`) / Test (`2026`). Sau đó:
- Phân tích mức độ quan trọng của từng đặc trưng (**Permutation Importance**).
- Kết hợp mô hình tốt nhất với sai số `RMSE` để mô phỏng Monte Carlo xác suất vô địch `P(WDC)`, `P(Top3)` và bảng xếp hạng **Tay đua (WDC)** lẫn **Đội đua (WCC)** Pre-season 2027.

## Cách mô phỏng

Phong độ mỗi tay đua được ước lượng từ vị trí về đích ở các chặng đã diễn ra, trong đó kết quả gần đây có trọng số cao hơn. Tỷ lệ DNF được tính từ lịch sử kết quả. Với mỗi chặng còn lại, chương trình lấy mẫu hiệu suất ngẫu nhiên, mô phỏng DNF ở chặng đua chính, cộng điểm theo hệ thống điểm F1 và cập nhật số lần về nhất, nhì, ba để xử lý trường hợp bằng điểm.

Tay đua không xuất hiện ở chặng đã có kết quả gần nhất được loại khỏi các lượt mô phỏng. Kết quả là ước lượng dựa trên dữ liệu và giả định hiện có, không phải dự đoán chắc chắn.
