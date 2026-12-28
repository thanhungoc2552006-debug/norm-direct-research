[← Tổng quan](../README.md) · [Bảng 5 run mới](runs.csv) · [Đối chiếu từng cặp](../data/pairs.csv)

# 03 · OBQA — Phạt drift ở block cuối

**Cả 5 cấu hình đều thấp hơn LoRA-AR λ act = 1 từ 11,8 đến 14,2 điểm phần trăm.** Ngay ở mức phạt nhỏ nhất đã thử, mô hình đúng ít hơn 59 câu. Run này không bỏ qua cập nhật nào.

Nguồn `lora-ar-obqa-drift-metrics.zip`. Giữ λ act = 1 và cộng λ drift × khoảng cách L2 giữa biểu diễn có LoRA và backbone gốc sau block 32, ngay trước RMSNorm cuối. Không có spectral penalty. Tổng thời gian train 59,6 phút, đỉnh bộ nhớ 43,21 GiB.

## Chi phí về độ chính xác

Mỗi chấm là test/acc_norm trên 500 câu. Đường đứt đánh dấu cấu hình cùng λ act, không phạt drift. Mỗi đoạn ngang cho thấy khoảng cách tới mốc đó.

![Các mức drift từ 0,01 đến 5 đều thấp hơn mốc 57,6%](scores.png)

| Run | λ drift | Đúng | acc_norm | Δ so với không phạt drift | acc thô | Bước bỏ qua |
|---|---:|---:|---:|---:|---:|---:|
| OB-AR-1 cũ | 0 | 288 | **57,6%** | 0,0 | 49,0% | — |
| D-001 | 0,01 | 229 | 45,8% | −11,8 | 35,8% | 0 |
| D-010 | 0,1 | 217 | 43,4% | −14,2 | 30,8% | 0 |
| D-100 | 1 | 220 | 44,0% | −13,6 | 31,6% | 4 |
| D-200 | 2 | 220 | 44,0% | −13,6 | 31,4% | 4 |
| D-500 | 5 | 220 | 44,0% | −13,6 | 31,4% | 8 |

## Vì sao ba run đều được 44%?

D-100 và D-200 chọn **cùng đáp án ở cả 500 câu** khi chấm theo ký tự. D-500 chỉ khác D-100 hai câu, đúng thêm một và sai thêm một. Đáng chú ý, [D-100 của nhóm spectral](../04-obqa-spectral/README.md) cũng trùng 500/500 lựa chọn với D-100 ở đây. Các log xác suất vẫn có thể khác.

Giả thuyết cần kiểm tra là drift mạnh khiến mô hình ít thay đổi lựa chọn so với backbone gốc. Bốn ZIP chưa có dự đoán của backbone khi tắt adapter, nên mức 44% chưa thể được gán cho backbone.

## Diễn biến khi train

Biểu đồ trái đo khoảng cách L2 trên thang log. Bên phải là CE, càng cao thì mô hình càng ít khớp chuỗi mục tiêu. Mỗi điểm gộp 10 bước, nhóm cuối 5 bước. Nét đứt bên phải là OB-AR-1. Run cũ thiếu số đo drift nên biểu đồ trái chỉ có năm đường.

![Drift nhỏ dần nhưng CE ở mức cao với các hệ số lớn](learning.png)

| λ drift | Drift L2 | Drift tương đối | λ drift × drift | λ act × act | CE |
|---:|---:|---:|---:|---:|---:|
| 0 | — | — | 0 | 0,132 | 2,221 |
| 0,01 | 25,675 | 13,45% | 0,257 | 0,157 | 2,635 |
| 0,1 | 4,177 | 2,19% | 0,418 | 0,075 | 3,377 |
| 1 | 2,094 | 1,10% | 2,094 | 0,077 | 3,887 |
| 2 | 2,114 | 1,11% | 4,229 | 0,090 | 3,901 |
| 5 | 2,589 | 1,36% | 12,946 | 0,094 | 3,910 |

Trung bình 20 bước cuối. Drift tương đối chia khoảng cách cho norm biểu diễn gốc trên từng token trước khi lấy trung bình. Từ λ = 1 lên 5, drift không giảm thêm. Tại λ = 0,01, phần phạt drift lớn gấp 1,64 lần phần phạt activation về giá trị. Muốn biết thành phần nào chi phối cập nhật phải đo gradient riêng.

## Hướng thử tiếp

Giữ λ act = 1, thử λ drift bằng $10^{-5}$, $10^{-4}$ và $10^{-3}$ theo notebook đã chuẩn bị. Đây là kế hoạch, cả ba mức đều chưa có kết quả trong bốn ZIP. Thêm một lượt **chỉ đánh giá** backbone tắt adapter trên cùng tập để đo tỷ lệ trùng đáp án. Ưu tiên so với λ drift = 0 trước khi so các mức nhỏ với nhau.
