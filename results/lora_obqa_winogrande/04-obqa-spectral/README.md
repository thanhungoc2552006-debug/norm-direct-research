[← Tổng quan](../README.md) · [Bảng 9 run mới](runs.csv) · [Đối chiếu từng cặp](../data/pairs.csv)

# 04 · OBQA — Spectral gốc, cận trên và drift

**A-100 đạt 55,2%**, kém LoRA-AR λ act = 1 đúng 12 câu và kém LoRA 14 câu. A-100 chỉ hơn B-010 một câu. Ba run bổ sung drift đều thấp hơn A-100 từ 8,2 đến 12,0 điểm phần trăm.

Nguồn `obqa-raw-spectral-9runs-metrics.zip`. Tổng thời gian train 108,1 phút, đỉnh bộ nhớ 44,12 GiB. Cả chín run đều đo activation, λ act = 0.

## Cách đọc hai loss

Với mỗi adapter $m$, đặt $\sigma_m=\|\Delta W_m\|_2$ và $x_m$ là norm L2 trung bình của đầu vào thực tế sau dropout. Dùng spectral norm gốc, không bình phương hay chuẩn hóa Frobenius.

- **A** cộng vào CE phần phạt $\lambda_{\mathrm{spec}}\,\mathrm{mean}_m(\sigma_m)$.
- **B** cộng vào CE phần phạt $\lambda_{\mathrm{spec}}\,\mathrm{mean}_m(\sigma_m x_m)$. Nhân theo từng adapter, gradient đi qua cả hai thừa số.

B chặn trên activation L2 vì $\|\Delta W_m h\|_2\leq \sigma_m\|h\|_2$. A chỉ đo mức khuếch đại lớn nhất. Cùng một λ có thể cho độ lớn phần phạt khác nhau giữa hai loss.

## Hai giai đoạn trên 500 câu test

Đường đứt là mốc LoRA-AR 57,6%. Các chấm xanh lục, xanh lam và cam lần lượt là A, B và A cộng drift. Trong bảng, Δ dùng **A-100** làm mốc để tách riêng tác động của drift.

![So sánh sáu run spectral và ba run thêm drift](scores.png)

| Run | Loss | λ spec | λ drift | Đúng | acc_norm | Δ so với A-100 | acc thô | Bước bỏ qua |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A-001 | A | 0,01 | 0 | 275 | 55,0% | −0,2 | 49,0% | 0 |
| A-010 | A | 0,1 | 0 | 275 | 55,0% | −0,2 | 48,2% | 0 |
| A-100 | A | 1 | 0 | 276 | **55,2%** | 0,0 | 49,0% | 0 |
| B-001 | B | 0,01 | 0 | 273 | 54,6% | −0,6 | 46,6% | 0 |
| B-010 | B | 0,1 | 0 | 275 | 55,0% | −0,2 | 48,8% | 0 |
| B-100 | B | 1 | 0 | 252 | 50,4% | −4,8 | 39,2% | 0 |
| D-001 | A | 1 | 0,01 | 235 | 47,0% | −8,2 | 37,2% | 0 |
| D-010 | A | 1 | 0,1 | 216 | 43,2% | −12,0 | 31,4% | 1 |
| D-100 | A | 1 | 1 | 220 | 44,0% | −11,2 | 31,4% | 4 |

`selection.json` chọn A-100 từ sáu run đầu theo test/acc_norm. Ba run sau khởi tạo lại từ backbone gốc. Việc dùng chính test để chọn rồi báo điểm khiến so sánh này mang tính thăm dò.

**Khoảng cách một câu che khuất nhiều thay đổi.** Từ A-100 sang B-010 có 54 câu đổi đáp án, 20 câu sửa đúng và 21 câu bị mất. Từ A-100 sang D-001, số câu tương ứng là 126, 24 và 65.

## Cận trên sát đến đâu?

Mỗi dòng là trung bình 20 bước cuối. Cột ρ lấy tỷ số giữa activation thực tế và cận B ở mỗi bước rồi mới lấy trung bình. Ví dụ ρ = 40,7% nghĩa là activation đạt khoảng 41% cận trên. Cột phạt là giá trị đã nhân λ theo đúng loại loss.

| Run | σ trung bình | Cận B | Activation | ρ | Phạt spectral | CE |
|---|---:|---:|---:|---:|---:|---:|
| A-001 | 2,271 | 47,249 | 6,264 | 13,3% | 0,023 | 1,328 |
| A-010 | 0,966 | 20,117 | 4,837 | 24,0% | 0,097 | 1,393 |
| A-100 | 0,182 | 3,560 | 1,448 | 40,7% | 0,182 | 1,802 |
| B-001 | 0,784 | 12,233 | 3,542 | 29,0% | 0,122 | 1,435 |
| B-010 | 0,158 | 1,593 | 0,691 | 43,4% | 0,159 | 1,996 |
| B-100 | 0,033 | 0,154 | 0,075 | 49,1% | 0,154 | 2,573 |

B-010 và B-100 có phần phạt cuối gần nhau, nhưng B-100 có CE cao hơn và ít hơn 23 câu đúng. Chỉ nhìn giá trị loss cuối không đủ để suy ra độ mạnh của gradient trong quá trình train.

## Thêm drift vào A-100

Nét đứt là A-100, có đo drift trong lúc train nhưng hệ số bằng 0. Trái là drift L2 theo thang log, phải là CE. Các điểm gộp từng 10 bước, nhóm cuối 5 bước.

![So sánh drift và CE khi thêm phạt vào A-100](learning.png)

Khi λ drift tăng từ 0 lên 0,01, drift trung bình 20 bước cuối giảm từ 157,73 xuống 33,74 trong khi CE tăng từ 1,802 lên 2,350. Đến λ drift = 1, drift chỉ còn 2,00 và mô hình chọn trùng cả 500 đáp án chuẩn hóa với [LoRA-AR cùng mức drift](../03-obqa-drift/README.md).

## Hướng thử tiếp

Chưa nên ghép thêm drift vào B chỉ vì B là cận trên. Nếu cần phân biệt A và B, lặp A-100 và B-010 với nhiều seed, ghi norm gradient từng phần trên cùng microbatch. Ưu tiên so với LoRA và LoRA-AR trên split chưa dùng để chọn λ.
