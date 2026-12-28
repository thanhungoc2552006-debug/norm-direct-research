# Activation loss và feature drift cho LoRA

Chép riêng thư mục `lora_losses/` vào dự án hoặc chạy từ thư mục gốc của repo. Hai hàm tính loss chỉ cần PyTorch. Hàm `peft_loss` tích hợp cả hai vào một bước huấn luyện PEFT LoRA. Không cần dữ liệu OBQA, Kaggle hay W&B.

## 1. Có sẵn model LoRA và batch có nhãn

Dùng với model PEFT LoRA thông thường trên một thiết bị, chẳng hạn `LlamaForCausalLM`. Batch gồm `input_ids`, `attention_mask` và `labels`. Đưa các tensor lên cùng thiết bị với model. Đặt nhãn padding bằng -100, tắt gradient checkpointing và giữ backbone đóng băng.

```python
from lora_losses import peft_loss

model.train()
model.config.use_cache = False
optimizer.zero_grad(set_to_none=True)

terms = peft_loss(model, batch, lambda_act=1.0, lambda_drift=1e-4)
terms.loss.backward()
optimizer.step()

print({name: value.detach().item() for name, value in terms._asdict().items()})
```

`terms.loss` là loss tổng. `terms.task` là loss do model trả về, `terms.act` và `terms.drift` là hai giá trị trước khi nhân hệ số. Thành phần tắt được trả về bằng 0, không dùng giá trị đó làm số đo. Các hệ số dưới đây dùng để chạy đối chứng. Chọn lại trên validation của task mới.

| Thí nghiệm | `lambda_act` | `lambda_drift` | Số lượt forward |
|---|---:|---:|---:|
| LoRA | 0 | 0 | 1 |
| LoRA-AR | 1 | 0 | 1 |
| Chỉ phạt drift | 0 | 0,0001 | 2 |
| LoRA-AR và drift | 1 | 0,0001 | 2 |

Mặc định, hàm tính activation trên tất cả các phép chiếu LoRA tuyến tính đang bật. Có thể giới hạn phần phạt bằng `targets=["q_proj", "v_proj"]`. Các nhánh khác vẫn tham gia forward và có thể nhận gradient từ task hoặc drift.

## 2. Ví dụ chạy thử không tải model

Ví dụ này tạo một Llama nhỏ với trọng số ngẫu nhiên và chạy hai bước trên CPU. Cài PyTorch, Transformers và PEFT. Đã kiểm tra với PyTorch 2.6, Transformers 4.50.3 và bản PEFT 0.14.1.dev0 đi kèm thí nghiệm.

```python
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM
from lora_losses import peft_loss

torch.manual_seed(0)
base = LlamaForCausalLM(LlamaConfig(
    vocab_size=64, hidden_size=32, intermediate_size=48,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
    use_cache=False,
))
config = LoraConfig(
    task_type="CAUSAL_LM", r=4, lora_alpha=4, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
)
model = get_peft_model(base, config).train()
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                              lr=4e-4, weight_decay=0.0)
ids = torch.tensor([[2, 5, 12, 7], [2, 9, 6, 0]])
mask = ids.ne(0)
batch = dict(input_ids=ids, attention_mask=mask.long(), labels=ids.masked_fill(~mask, -100))

for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    terms = peft_loss(model, batch, lambda_act=1.0, lambda_drift=1e-4)
    terms.loss.backward()
    optimizer.step()
    print(step, {k: v.item() for k, v in terms._asdict().items()})
```

Khi ma trận B khởi tạo bằng 0, cả hai phần phạt có thể bằng 0 ở bước đầu. Hàm áp dụng hệ số từ đầu. Lịch learning rate, warmup LR, gradient clipping và optimizer do vòng lặp training quản lý.

## 3. Dùng trực tiếp với tensor hoặc kiến trúc khác

Dùng hai hàm dưới khi tự tính task loss, dùng decoder khác cấu trúc Llama, hoặc cần lấy hidden state ở vị trí khác.

```python
from lora_losses import activation_loss, drift_loss

# branch_outputs chứa các đầu ra LoRA đã nhân scaling trong forward của student.
act = activation_loss(branch_outputs, attention_mask)
drift = drift_loss(student_hidden, reference_hidden, attention_mask)
loss = task_loss + lambda_act * act + lambda_drift * drift
```

- `activation_loss` nhận một tensor `[B,T,D]`, một stack `[K,B,T,D]` hoặc danh sách các tensor `[B,T,D_k]`. Dùng danh sách nếu các phép chiếu khác kích thước. Đưa vào đúng phần đóng góp LoRA sau dropout và scaling, trước khi cộng nhánh backbone. Không nhân scaling hai lần hoặc gọi dropout lần nữa.
- `drift_loss` nhận hai tensor có cùng kích thước `[B,T,H]`. Hàm ngắt gradient qua reference. Nên tính reference trong `torch.no_grad()` để tiết kiệm bộ nhớ.
- `attention_mask` có kích thước `[B,T]`, 1 cho token hợp lệ và 0 cho padding. Mỗi câu phải có ít nhất một token hợp lệ. Trong thí nghiệm gốc, cả prompt và đáp án đều tham gia phần phạt. Mask có thể khác `labels != -100` khi chỉ chấm đáp án.
- L2 và phép trừ hidden state dùng FP32 với input FP16 hoặc BF16. Input FP64 được giữ nguyên để kiểm tra số học. Không bình phương L2, không chia theo chiều ẩn, không chuẩn hóa Frobenius.

## 4. Công thức và cách lấy tensor

Với $V_i$ là tập token hợp lệ của câu $i$, gọi $R(z)$ là trung bình L2 theo token trong từng câu rồi theo câu. Cách lấy trung bình này cho mỗi câu cùng trọng số.

$$
R(z)=\frac{1}{B}\sum_{i=1}^{B}\frac{1}{|V_i|}\sum_{t\in V_i}\|z_{it}\|_2
$$

$$
\mathcal L_{\mathrm{act}}=\frac{1}{K}\sum_{m=1}^{K}R\left(s_m B_m A_m h_m\right),\qquad
\mathcal L_{\mathrm{drift}}=R\left(H_{\mathrm{LoRA}}-\mathrm{stopgrad}(H_{\mathrm{base}})\right)
$$

$$
\mathcal L=\mathcal L_{\mathrm{task}}+\lambda_{\mathrm{act}}\mathcal L_{\mathrm{act}}+\lambda_{\mathrm{drift}}\mathcal L_{\mathrm{drift}}
$$

$K$ là số phép chiếu LoRA, $h_m$ là đầu vào thực tế sau dropout, $s_m$ là scaling do PEFT cung cấp, bằng $\alpha/r$ với LoRA chuẩn. Hàm tích hợp lấy đầu ra của `lora_B` trong chính forward của student. Gradient đi qua A, B và đầu vào. Không cần tạo ma trận cập nhật đầy đủ.

Với drift, hàm chạy decoder trên cùng batch trong chế độ eval, tắt adapter và gradient. Sau đó hàm khôi phục chế độ ban đầu và chạy forward của student. Hai lượt đều lấy **đầu vào final RMSNorm**, tức đầu ra block cuối sau residual. Với Llama-2-7B đây là block 32. `hidden_states[-1]` của Llama đã qua norm cuối. Gradient drift có thể truyền về các block trước.

## 5. Giới hạn và tích lũy gradient

Hàm `peft_loss` dùng một adapter tuyến tính đang bật, chưa merge, không DoRA. Mỗi phép chiếu được gọi đúng một lần với tensor 3 chiều. Drift yêu cầu `model.get_base_model().model.norm` và backbone cố định. Chỉ dùng batch đầy đủ, không cache từ bước trước. Chưa kiểm tra mô hình phân tán, MoE, nhiều adapter đồng thời hay gradient checkpointing. Với batch hoặc kiến trúc tùy biến, dùng hai hàm tensor.

Khi tích lũy gradient qua các microbatch không đều, nhân mỗi phần phạt với số câu trong microbatch chia tổng số câu thực của bước optimizer. Giữ cách tính task loss của framework. Tránh chia thêm lần nữa nếu framework đã tự chia. Dùng `terms.act` và `terms.drift` riêng để điều chỉnh trọng số khi cần.
