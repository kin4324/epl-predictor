# EPL Match Outcome Predictor

Dự án machine learning dự đoán kết quả trận đấu English Premier League (EPL): thắng sân nhà, hòa hoặc thắng sân khách.

> **Lưu ý về phương pháp:** Dữ liệu lịch sử chứa nhiều thống kê chỉ được biết sau khi trận đấu kết thúc (shots, possession, cards...). Các trường này không được dùng làm đầu vào dự đoán trước trận để tránh target leakage. Mô hình hiện dùng đội nhà/đội khách, mùa giải, vòng đấu và phong độ được tính từ những trận đã diễn ra trước fixture hiện tại.

## Tính năng

- Chuẩn hóa dữ liệu và kiểm tra các cột bắt buộc.
- Tạo phong độ rolling từ tối đa 5 trận trước đó của mỗi đội.
- Pipeline scikit-learn gồm One-Hot Encoding và Random Forest.
- Đánh giá bằng chronological holdout (20% trận mới nhất), không chia ngẫu nhiên.
- CLI để huấn luyện, đánh giá và dự đoán.
- Unit tests cho dữ liệu và logic tạo đặc trưng.

## Cấu trúc thư mục

```text
.
├── data/
│   ├── raw/                 # CSV nguồn theo mùa
│   └── processed/           # Dataset thống nhất dùng để huấn luyện
├── models/                  # Model sinh ra khi train (không commit)
├── notebooks/legacy/        # Notebook nghiên cứu ban đầu, giữ để tham khảo
├── scripts/                 # Các script tiện ích bổ sung
├── src/epl_predictor/       # Python package
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   └── cli.py
├── tests/
├── pyproject.toml
└── README.md
```

## Cài đặt

Khuyến nghị Python 3.10+.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Huấn luyện và đánh giá

```bash
 epl-predictor train
```

Hoặc không cài entry point:

```bash
python -m epl_predictor.cli train
```

Lệnh train sẽ:
1. Đọc `data/processed/matches.csv`.
2. Tạo đặc trưng pre-match theo thứ tự thời gian.
3. Đánh giá trên 20% trận mới nhất.
4. Huấn luyện lại trên toàn bộ dữ liệu và lưu model vào `models/epl_random_forest.joblib`.

Có thể chỉ định đường dẫn riêng:

```bash
epl-predictor train --data data/processed/matches.csv --model models/custom_model.joblib
```

## Dự đoán một trận

```bash
epl-predictor predict --home Arsenal --away Chelsea --season 2024 --game-week 1
```

Kết quả là xác suất cho `home_win`, `draw`, `away_win`. Lệnh CLI hiện khởi tạo phong độ bằng 0 nếu chưa truyền dữ liệu phong độ của các trận gần nhất; vì vậy đây là baseline để kiểm tra pipeline, chưa phải dịch vụ dự đoán production cho fixture tương lai. Muốn dự đoán production cần cập nhật lịch sử mới nhất và tính form của hai đội từ lịch sử đó.

## Chạy test

```bash
pytest
```

## Dữ liệu

- `data/raw/`: dữ liệu CSV theo mùa được giữ từ repository ban đầu.
- `data/processed/matches.csv`: bảng hợp nhất lịch sử, gồm 2.925 trận theo dữ liệu đầu vào được cung cấp.
- Dữ liệu được cung cấp cùng repository; hãy kiểm tra điều khoản/nguồn cấp dữ liệu trước khi public nếu bạn không sở hữu quyền phân phối.

## Giới hạn và hướng phát triển

- Dataset hiện tại chỉ bao phủ các mùa có trong file nguồn; cần cập nhật thường xuyên.
- Tên đội thay đổi theo mùa cần được chuẩn hóa nhất quán.
- Chưa có API/web app, tracking thí nghiệm, calibration xác suất hoặc monitoring drift.
- Cần benchmark với baseline đơn giản và kiểm tra theo từng mùa trước khi sử dụng thực tế.
- Xác suất mô hình không phải lời khuyên cá cược hay bảo đảm kết quả.

## GitHub

```bash
git init
git add .
git commit -m "Restructure EPL match prediction project"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPOSITORY>.git
git push -u origin main
```
