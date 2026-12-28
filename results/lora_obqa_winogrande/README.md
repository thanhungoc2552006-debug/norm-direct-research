# Llama-2-7B · LoRA trên OBQA và WinoGrande

**22 run Kaggle mới · 33 run lịch sử · seed 0**

Trên WinoGrande, LoRA-AR λ act = 1,5 đạt **79,16%**, tăng 15 câu so với λ = 1. Trên OBQA, cả 18 run mới đều dưới mốc LoRA 58,0% và LoRA-AR 57,6%. Phạt drift từ 0,01 trở lên làm giảm điểm ở cả hai nhóm thử nghiệm OBQA có đo tác động của drift.

[Bảng 55 run](data/all_runs.csv) · [Hướng thực nghiệm tiếp theo](BRAINSTORM.md) · [Cách đo và kiểm tra](METHODS.md)

## Bốn file, bốn phép so sánh

Mỗi liên kết dẫn tới bảng đầy đủ của file, biểu đồ và phân tích. Cột Δ so với LoRA-AR λ act = 1 trên cùng task, tính bằng điểm phần trăm. Tất cả chênh lệch đều tính từ số câu đúng trước khi làm tròn.

| Báo cáo | Run mới | Cấu hình cao nhất trong file | Đúng | Điểm | Δ | So với LoRA |
|---|---:|---|---:|---:|---:|---:|
| [01 · OBQA, activation](01-obqa-act/README.md) | 4 | Act 1,5 | 281/500 | 56,20% | −1,40 | −1,80 |
| [02 · WinoGrande, activation](02-winogrande-act/README.md) | 4 | Act 1,5 | 1.003/1.267 | 79,16% | +1,18 | +4,81 |
| [03 · OBQA, activation và drift](03-obqa-drift/README.md) | 5 | Act 1 + drift 0,01 | 229/500 | 45,80% | −11,80 | −12,20 |
| [04 · OBQA, spectral và drift](04-obqa-spectral/README.md) | 9 | Spectral A 1, drift 0 | 276/500 | 55,20% | −2,40 | −2,80 |
| **Tổng** | **22** | | | | | |

**Hai task dùng hai thước đo khác nhau.** OBQA dùng `test/acc_norm` theo ký tự. WinoGrande dùng `validation/acc`. Không gộp hai task thành một điểm trung bình. Cấu hình spectral được chọn trên test OBQA, và λ act cũng từng được so trên chính tập này. Các kết quả đó mang tính thăm dò. Chưa có độ biến thiên giữa các seed.

## Các mốc lịch sử

Bảng giữ cấu hình cao nhất đã quan sát trong mỗi nhóm lịch sử. Dấu — nghĩa là không có run tương ứng trong nguồn cũ. ND là Norm Direct. Các cấu hình ND có cơ chế chuẩn hóa riêng, nên không đồng nhất với spectral gốc trong báo cáo 04.

| Phương pháp | OBQA · test acc_norm | WinoGrande · validation acc |
|---|---:|---:|
| LoRA | **58,00%** | 74,35% |
| DoRA | 57,60% | 74,27% |
| PoLAR | 55,60% | **82,00%** |
| ND | 55,00% (λ spec 0,1) | 81,53% (λ spec 1) |
| ND Raw | 56,40% (λ act 2) | — |
| ND Norm | 56,00% (λ act 0,3) | — |
| LoRA-AR | 57,60% (λ act 1) | 77,98% (λ act 1) |

## Ba kết quả đáng kiểm tra tiếp

1. **Activation nhỏ hơn chưa đảm bảo điểm cao hơn.** Trên OBQA, tăng λ act từ 1,5 lên 3 làm activation trung bình giảm từ 0,0865 xuống 0,0401, đồng thời mất 12 câu đúng. Trên WinoGrande, λ = 1,5 chỉ hơn λ = 3 sáu câu dù hai cấu hình trả lời khác nhau tới 144 câu.
2. **Cùng điểm có thể đi kèm cùng lựa chọn.** Với λ drift = 1, hai mô hình dùng activation và spectral A đều đúng 220/500 câu, chọn trùng cả 500 đáp án sau chuẩn hóa. Cần so thêm với dự đoán của backbone gốc để biết mức độ thay đổi.
3. **Tối ưu cận trên chưa vượt activation trực tiếp.** A-100 đạt 55,2% và B-010 đạt 55,0%. Hai cấu hình chênh một câu nhưng đổi tới 54 lựa chọn. Chưa đủ cơ sở ưu tiên A chỉ từ khoảng cách này.

## Phạm vi dữ liệu

Đã tính lại ba chỉ số chấm điểm từ 14.068 lượt dự đoán của 22 run mới, đối chiếu 9.910 bước được ghi và kiểm tra quy tắc chọn cấu hình. Tổng thời gian train ghi trong log khoảng 7 giờ 48 phút, chưa tính thời gian chấm và khởi tạo phiên. Có 22 lượt cập nhật bị bỏ qua ở 6 run. [Nhật ký kiểm tra](data/checks.csv) liệt kê từng bước.

Bốn file chưa có kết quả OBQA drift dưới 0,01 hoặc WinoGrande có drift. Bảng tổng dùng `uid` để phân biệt những mã trùng giữa các file như AR-150 và D-001. Các bảng tổng hợp và biểu đồ có thể xem trực tiếp trên GitHub.
