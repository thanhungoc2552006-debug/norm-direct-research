[← Tổng quan](README.md)

# Ưu tiên thực nghiệm tiếp theo

Mục tiêu là tìm cấu hình cải thiện 2–3 điểm phần trăm so với mốc đã chọn trước. Trên OBQA cần thêm 10–15 câu đúng trong 500 câu. Trên WinoGrande cần khoảng 26–38 câu trong 1.267 câu. Đây là mục tiêu để đánh giá, chưa phải mức tăng quan sát được.

## 1 · Kiểm tra mô hình khi tắt LoRA

**Vì sao ưu tiên bước này?** Hai họ loss có drift mạnh cho cùng 500 lựa chọn sau chuẩn hóa. Một lượt đánh giá không cần fine-tune có thể kiểm tra mức độ giống backbone gốc.

- Dùng cùng tokenizer, prompt, thứ tự đáp án và cách chuẩn hóa của OBQA. Chấm backbone khi tắt adapter và lưu dự đoán theo ID.
- So với D-100 của báo cáo 03 và 04. Đếm số lựa chọn trùng, số câu được sửa đúng, số câu bị mất và độ thay đổi khoảng cách điểm giữa hai đáp án đứng đầu.
- Nếu gần như trùng với backbone, kiểm tra giả thuyết phạt drift làm hạn chế thích nghi. Nếu khác nhiều, xem các câu thay đổi phân bố thế nào. Điểm 44% chưa cho biết backbone gốc đạt bao nhiêu.

## 2 · Đọc kết quả drift nhỏ trên OBQA

Giữ λ act = 1 và mọi cài đặt khác. Đợt tiếp theo đã có notebook với λ drift bằng 0,00001, 0,0001 và 0,001. Lấy λ drift = 0 làm đối chứng. Nên đo lại drift của đối chứng cùng cách nếu cần so trực tiếp khoảng cách L2.

| Nếu quan sát được | Cách xử lý |
|---|---|
| Drift nhỏ hơn, điểm phục hồi về mốc cũ | Đã giảm tác hại. Chưa có bằng chứng cải thiện điểm. |
| Drift nhỏ hơn, điểm cao hơn đối chứng | Lặp lại với seed khác và chọn hệ số trên validation. |
| Cả ba mức vẫn kém đối chứng | Tạm dừng mở rộng lưới. Kiểm tra gradient và vị trí đo. |

Để kiểm tra giả thuyết hai phần phạt cản trở việc học, đo norm gradient của CE, λ act × activation và λ drift × drift trên cùng tập tham số LoRA. Ghi thêm cosine giữa gradient CE và gradient từng phần phạt. Cosine âm biểu thị hai hướng cập nhật có thành phần ngược nhau trên batch đó. Giá trị loss lớn tự nó chưa chứng minh gradient lớn.

## 3 · Xác nhận kết quả WinoGrande

λ act = 1,5 tăng 15 câu so với λ = 1 và 6 câu so với λ = 3. Ưu tiên so cặp λ = 1 và 1,5 ở seed 1 và 2, kết hợp seed 0 sẵn có. Mỗi cặp dùng cùng thứ tự dữ liệu và cấu hình. Báo chênh lệch từng seed, trung bình và độ lệch chuẩn. Nếu ngân sách cho phép, thêm λ = 3.

Chỉ sau khi biết độ ổn định của λ = 1,5 mới cân nhắc tìm quanh 1,25 và 1,75. Nếu mục tiêu là vượt PoLAR 82,00%, AR-150 vẫn cần thêm 37 câu đúng để vượt 1.039 câu.

## 4 · Tách riêng giá trị của cận trên spectral

A-100 và B-010 chênh một câu. Trước khi kết hợp thêm loss mới, so hai cấu hình này với LoRA-AR và LoRA cùng seed. Đo độ lớn gradient khi mới train, giữa kỳ và cuối kỳ. Với B, theo dõi riêng σ, norm đầu vào và tỷ số activation/cận trên để biết thành phần nào thay đổi.

Nếu ngân sách hạn chế, ưu tiên các bước 1–3. Chưa có cấu hình spectral nào trong lưới vừa thử vượt LoRA-AR trên OBQA.

## Nguyên tắc báo cáo

Chốt trước metric và đối chứng của từng thử nghiệm. Nên chọn cấu hình mới trên validation hoặc tập tách từ train. Test OBQA đã được xem nhiều lần, nên đánh dấu kết quả hiện tại là thăm dò. Khi báo cải thiện, kèm số câu đúng, số seed và chi phí train. Không dùng nhóm thử nhiều λ hơn làm bằng chứng tự động rằng phương pháp đó tốt hơn.
