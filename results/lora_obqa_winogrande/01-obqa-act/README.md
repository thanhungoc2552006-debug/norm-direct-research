[← Tổng quan](../README.md) · [Bảng 4 run mới](runs.csv) · [Tất cả cấu hình](../data/all_runs.csv)

# 01 · OBQA — Tăng hệ số activation có giúp ích?

**Không có mức nào từ 1,5 đến 3 vượt được λ act = 1.** Điểm cao nhất trong file mới là 56,2%, thấp hơn 7 câu so với LoRA-AR λ = 1 và 9 câu so với LoRA.

Nguồn `lora-ar-obqa-150-300-metrics.zip`. Bốn run mới dùng 195 bước, seed 0, rank và α đều bằng 32. Tổng thời gian train 33,1 phút, đỉnh bộ nhớ 43,19 GiB. Không ghi nhận bước cập nhật bị bỏ qua.

## Điểm trên 500 câu test

Mỗi chấm là tỷ lệ đúng sau khi chuẩn hóa log xác suất theo số ký tự của đáp án. Hai hàng nền xám là run cũ. Đường đứt đánh dấu 57,6% của OB-AR-1. Mỗi câu tương ứng 0,2 điểm phần trăm.

![Điểm OBQA giảm ở cả bốn mức λ mới](scores.png)

| Run | λ act | Đúng | acc_norm | Δ so với λ = 1 | acc thô |
|---|---:|---:|---:|---:|---:|
| LoRA cũ | 0 | 290 | **58,0%** | +0,4 | 47,8% |
| OB-AR-0.01 | 0,01 | 286 | 57,2% | −0,4 | 49,4% |
| OB-AR-0.1 | 0,1 | 284 | 56,8% | −0,8 | 50,4% |
| OB-AR-1 | 1 | 288 | **57,6%** | 0,0 | 49,0% |
| AR-150 | 1,5 | 281 | 56,2% | −1,4 | 46,0% |
| AR-200 | 2 | 274 | 54,8% | −2,8 | 45,8% |
| AR-250 | 2,5 | 271 | 54,2% | −3,4 | 45,0% |
| AR-300 | 3 | 269 | 53,8% | −3,8 | 44,0% |

Từ AR-150 sang AR-300, mô hình đổi đáp án ở 27 câu. Có 4 câu từ sai thành đúng, 16 câu từ đúng thành sai và 7 câu chuyển giữa hai đáp án sai. Tổng cộng mất 12 câu.

## Phần nào của activation thay đổi?

Bên trái là độ lớn đầu ra nhánh LoRA. Bên phải là cross-entropy (CE) trên chuỗi train, càng thấp thì mô hình càng gán xác suất cao cho các token mục tiêu. Điểm trên đường là trung bình từng nhóm 10 bước, nhóm cuối có 5 bước. Nét đứt là run cũ λ = 1.

![Đầu ra adapter nhỏ dần trong khi CE cao hơn](learning.png)

| λ act | Norm đầu vào | Gain | Activation L2 | λ × activation | CE |
|---:|---:|---:|---:|---:|---:|
| 1 | 19,562 | 0,01425 | 0,1323 | 0,1323 | 2,221 |
| 1,5 | 19,362 | 0,01089 | 0,0865 | 0,1298 | 2,280 |
| 2 | 19,303 | 0,00879 | 0,0631 | 0,1262 | 2,347 |
| 2,5 | 19,326 | 0,00741 | 0,0493 | 0,1232 | 2,393 |
| 3 | 19,390 | 0,00641 | 0,0401 | 0,1204 | 2,429 |

Các số trên lấy trung bình 20 bước cuối. Từ λ = 1,5 lên 3, norm đầu vào gần như giữ nguyên. Gain đo độ khuếch đại trên các hướng dữ liệu thực tế giảm khoảng 41%. Activation giảm hơn một nửa, khiến phần phạt đã nhân λ chỉ đổi từ 0,130 xuống 0,120. CE lại tăng đều.

Ở bước 195, tỷ trọng V tăng từ 27,8% lên 41,9% dù norm đầu ra trung bình của V giảm từ 0,121 xuống 0,085. Các nhánh còn lại cộng lại giảm nhanh hơn. Xem [số đo từng nhánh](../data/branches.csv).

## Hướng thử tiếp

Tạm dừng mở rộng λ trên 1 cho OBQA. Nếu mục tiêu là kiểm tra lợi ích của activation, ưu tiên chạy lại LoRA và LoRA-AR λ = 1 trên cùng các seed. Hai cách hiện chỉ cách nhau 2 câu. Nếu muốn tìm λ mới, chọn trên validation trước.
