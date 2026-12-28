[← Tổng quan](../README.md) · [Bảng 4 run mới](runs.csv) · [Tất cả cấu hình](../data/all_runs.csv)

# 02 · WinoGrande — λ act = 1,5 dẫn đầu nhóm LoRA-AR

**AR-150 đúng 1.003/1.267 câu**, hơn 15 câu so với AR-100 và 61 câu so với LoRA. Kết quả còn kém Norm Direct λ spec = 1 đúng 30 câu và PoLAR 36 câu.

Nguồn `lora-ar-winogrande-150-300-metrics.zip`. Bốn run mới dùng 1.600 bước, seed 0, rank và α đều bằng 32. Tổng thời gian train 4 giờ 28 phút, đỉnh bộ nhớ 41,22 GiB. AR-250 bỏ qua cập nhật ở bước 1.167.

## Đọc đúng điểm validation

Mỗi câu có hai tiền tố. Mô hình so log xác suất của cùng phần đuôi câu sau từng tiền tố. Chỉ số chính là **validation/acc**. Đường đứt đánh dấu mức 77,98% của AR-100. Hàng nền xám là kết quả trước đây.

![AR-150 dẫn đầu nhóm LoRA-AR, còn khoảng cách với PoLAR và ND](scores.png)

| Run | λ act | Đúng | acc | Δ so với AR-100 | acc_norm phụ |
|---|---:|---:|---:|---:|---:|
| PoLAR cũ | — | 1.039 | **82,00%** | +4,03 | 81,22% |
| ND λ spec = 1 | — | 1.033 | 81,53% | +3,55 | 80,51% |
| LoRA cũ | 0 | 942 | 74,35% | −3,63 | 73,40% |
| AR-001 | 0,01 | 962 | 75,93% | −2,05 | 76,48% |
| AR-010 | 0,1 | 955 | 75,37% | −2,60 | 74,98% |
| AR-100 | 1 | 988 | 77,98% | 0,00 | 77,82% |
| AR-150 | 1,5 | 1.003 | **79,16%** | +1,18 | 77,98% |
| AR-200 | 2 | 992 | 78,30% | +0,32 | 77,98% |
| AR-250 | 2,5 | 990 | 78,14% | +0,16 | 76,95% |
| AR-300 | 3 | 997 | 78,69% | +0,71 | **78,14%** |

Chỉ số phụ chia điểm cho độ dài tiền tố theo ký tự nên thứ hạng có thể thay đổi. `selection.json` chọn đúng AR-150 theo acc. Run cũ AR-A64 đạt 73,72% với α = 64, được lưu riêng trong bảng tổng vì thay đổi cả scaling.

## Độ lớn nhánh LoRA và khả năng học

Biểu đồ trái đo độ lớn đầu ra LoRA trên token hợp lệ, biểu đồ phải đo CE trên chuỗi train. Mỗi điểm gộp 10 bước. Nét đứt là run cũ λ = 1. Mức λ cao hơn làm activation nhỏ đi, còn thứ hạng validation dao động.

![Activation và cross-entropy trong 1.600 bước](learning.png)

| λ act | Input norm | Gain | λ × activation | CE | Tỷ trọng Down ở bước cuối |
|---:|---:|---:|---:|---:|---:|
| 1 | 17,273 | 0,03666 | 0,1806 | 1,026 | 59,3% |
| 1,5 | 17,127 | 0,02945 | 0,1794 | 1,172 | 71,1% |
| 2 | 17,110 | 0,02465 | 0,1787 | 1,290 | 76,6% |
| 2,5 | 17,159 | 0,02115 | 0,1777 | 1,391 | 78,8% |
| 3 | 17,261 | 0,01846 | 0,1764 | 1,477 | 79,6% |

Bốn cột giữa lấy trung bình 20 bước cuối, kể cả run cũ. Norm đầu ra trung bình của Down ở bước cuối giảm từ 0,536 xuống 0,234 khi λ tăng từ 1 lên 3. Tỷ trọng tăng vì các nhánh khác giảm mạnh hơn. Chưa thể suy ra Down quyết định độ chính xác.

## Hướng thử tiếp

AR-150 chỉ hơn AR-300 **6 câu**. Khi chuyển từ AR-150 sang AR-300, 69 câu được sửa đúng và 75 câu bị mất. Nên lặp lại λ = 1 và 1,5 với cùng các seed trước khi thu hẹp khoảng tìm kiếm. Nếu còn ngân sách, thêm λ = 3 để kiểm tra độ ổn định của thứ hạng. Đây là kết quả validation đã dùng chọn cấu hình.
