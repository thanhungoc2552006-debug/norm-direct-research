[← Tổng quan](README.md)

# Cách đo và kiểm tra kết quả

## Dữ liệu và cấu hình

Bốn file Kaggle dùng cùng Llama-2-7B HF, một RTX PRO 6000, seed 0, LoRA rank 32, α = 32 và dropout 0,05. Mỗi block có adapter Q, K, V, Up, Down, tổng cộng 160 adapter trên 32 block. Backbone đóng băng. AdamW với LR 0,0004, cosine, warmup LR 3%, weight decay 0, clip 1. Hai phần phạt có hệ số khác 0 được áp dụng từ đầu ở run tương ứng. Batch 6 × 21, tối đa 512 token, eval batch 2. Các bảng từng nhóm ghi hệ số loss của mỗi run.

| Nguồn | Train | Đánh giá | Bước/run | Run |
|---|---:|---|---:|---:|
| `lora-ar-obqa-150-300-metrics.zip` | 4.957 | 500 test | 195 | 4 |
| `lora-ar-winogrande-150-300-metrics.zip` | 40.398 | 1.267 validation | 1.600 | 4 |
| `lora-ar-obqa-drift-metrics.zip` | 4.957 | 500 test | 195 | 5 |
| `obqa-raw-spectral-9runs-metrics.zip` | 4.957 | 500 test | 195 | 9 |

Nguồn cũ gồm `results/activation_review/runs.csv` và `results/activation_review/measurements.zip`. Hai file chứa cùng 33 dòng điểm, đã đối chiếu và chỉ tính một lần. Có 23 run OBQA và 10 run WinoGrande cũ. Đối chiếu theo cùng task, split và chỉ số chính. So sánh giữa các phương pháp lịch sử chỉ mang tính tham khảo vì giao thức từng đợt có thể khác nhau. Run AR-A64 dùng α = 64.

## Ý nghĩa các chỉ số

- **acc** chọn đáp án có tổng log xác suất cao nhất. WinoGrande so cùng một phần đuôi sau hai tiền tố.
- **acc_norm** chia điểm từng lựa chọn cho số ký tự trước khi chọn. OBQA dùng độ dài đáp án. WinoGrande dùng độ dài tiền tố cho chỉ số phụ. **acc_norm_bytes** thay số ký tự bằng số byte UTF-8.
- **CE** là cross-entropy của chuỗi train. **Activation L2** là norm đầu ra adapter $\|\Delta W_m h_m\|_2$, với $h_m$ là đầu vào sau dropout. Tính trung bình token hợp lệ trong mỗi câu, rồi trên câu và adapter. **Input norm** đo $\|h_m\|_2$. **Gain** lấy trung bình tỷ số norm đầu ra trên norm đầu vào cho token có đầu vào khác 0.
- **Drift** đo $\|H_{32}^{\rm LoRA}-H_{32}^{\rm gốc}\|_2$ trên từng token trước final RMSNorm. Cùng microbatch, nhánh gốc tắt adapter và không nhận gradient. Drift tương đối chia cho norm của biểu diễn gốc trước khi lấy trung bình. Trong nhóm 04, sáu run đầu vẫn đo drift dù λ drift = 0.
- **Spectral** là giá trị kỳ dị lớn nhất của $\Delta W_m$. **Frobenius** là căn tổng bình phương các phần tử. **Stable rank** bằng $\|\Delta W_m\|_F^2/\|\Delta W_m\|_2^2$ khi mẫu khác 0. Mỗi đại lượng được tính theo adapter rồi mới lấy trung bình. Stable rank cao hơn chưa đảm bảo điểm cao hơn.
- **Tỷ trọng nhánh** là tổng norm đầu ra của 32 adapter cùng loại chia tổng của cả 160 adapter. Đây là tỷ trọng về độ lớn. Muốn đo đóng góp vào đáp án cần thử tắt từng nhánh.
- **Bước bỏ qua** là lần optimizer báo không cập nhật. Số bước ghi nhận vẫn tính cả lần đó. Log không đủ để kết luận nguyên nhân.

## Tệp để kiểm tra

| Tệp | Nội dung |
|---|---|
| [all_runs.csv](data/all_runs.csv) | 55 dòng. Điểm tính bằng %, cột vs_lora_pp và vs_ar1_pp là chênh lệch điểm phần trăm trong cùng task. Mốc AR dùng λ act = 1, α = 32. |
| [branches.csv](data/branches.csv) | Trung bình từng nhánh ở bước cuối. Activation đo trong forward trước cập nhật, norm trọng số đo sau cập nhật. |
| [pairs.csv](data/pairs.csv) | 153 cặp OBQA và 6 cặp WinoGrande giữa các run mới. Gained là câu sai chuyển đúng từ reference sang candidate, lost là chiều ngược lại. Different_predictions tính cả chuyển giữa hai đáp án sai. |
| [checks.csv](data/checks.csv) | Số dòng đã kiểm tra và bước bị bỏ qua theo run mới. |

Các cột `last20_` là trung bình của **20 bước ghi nhận cuối** mỗi run, không lấy trung bình các điểm đã gộp trên biểu đồ. Với LoRA-AR cũ, chỉ số này được tính lại từ log từng bước. Báo cáo lịch sử WinoGrande từng lấy 160 bước cuối. Ô trống là thiếu dữ liệu hoặc chỉ số không áp dụng. Đặc biệt, ba run LoRA-AR OBQA cũ thiếu activation từng nhánh và số bước bỏ qua.

## Kiểm tra số liệu

Đã kiểm tra tính toàn vẹn của bốn ZIP, tính lại dự đoán từ log xác suất và độ dài, rồi đối chiếu nhãn và ID giữa các run mới cùng task. Điểm ở từng run khớp với bảng tổng kết. Các bước kiểm tra cũng bao gồm số bước train, công thức tổng loss, số adapter và quy tắc chọn cấu hình.

Các run cũ chỉ có bảng tổng và một phần log. Vì vậy, bảng so sánh từng cặp chỉ gồm các run mới. Các biểu đồ huấn luyện gộp 10 bước liên tiếp, nhóm cuối của OBQA gồm 5 bước.
