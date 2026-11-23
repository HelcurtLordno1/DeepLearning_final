# Công cụ ngoài notebook

Khi đã có kernel **Final Project (Windows .venv)**, dữ liệu và kết quả trong `run/`, mở [Task 2](../task2/task2.ipynb) hoặc [Task 3](../task3/task3.ipynb) rồi chọn **Run All** để đọc kết quả đã lưu. Task 2 mặc định dùng `TRAIN=False`.

| File | Dùng khi nào? |
| --- | --- |
| `check_environment.py` | Kiểm tra môi trường Python Windows sau khi cài theo [README chính](../README.md#windows-powershell). |
| `prepare_data.py` | Chuẩn bị dữ liệu từ archive khi cần khôi phục bộ dữ liệu. |
| `summarize_results.py` | Tạo lại bảng kết quả đã khóa trong `run/summary/` mà notebook Task 2 đọc. |
| `run_experiments.ps1` | Kiểm tra tài nguyên và chạy phiên có giám sát khi yêu cầu train hoặc đánh giá. |
| `evaluate_task3.py` | Được `run_experiments.ps1` gọi khi đánh giá checkpoint đã khóa. |
| `bootstrap.py` | Giúp các script Python tìm thư mục dự án và `src/`. |

`run_experiments.ps1` là launcher PowerShell được lưu trên GitHub. Các script cài đặt, mở phiên nền và kiểm tra cũ được giữ trên máy, cùng các bản sao lưu trong `run/cleanup_backup/`.
