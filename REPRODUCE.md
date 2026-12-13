# Hướng dẫn chạy lại thực nghiệm

Tài liệu này mô tả cách chạy lại pipeline chính của bài báo
*Language of Thought Shapes Output Diversity in Large Language Models* (arXiv:2601.11227)
trên NoveltyBench, gồm Multilingual Repeated Sampling, Distinct Score và Similarity Score,
với phần cứng nhỏ hơn của nhóm. Kết quả không nhất thiết trùng con số trong bài báo;
mục tiêu là kiểm tra xu hướng chính: suy nghĩ bằng ngôn ngữ khác tiếng Anh, và nhất là
trộn nhiều ngôn ngữ (Mixed-Language Sampling), làm output tiếng Anh đa dạng hơn.

## Nguồn và trích dẫn

Toàn bộ phương pháp, code gốc, prompt, dữ liệu và kết quả gốc thuộc về tác giả bài báo,
lấy từ repo chính thức [iNLP-Lab/Multilingual-LoT-Diversity](https://github.com/iNLP-Lab/Multilingual-LoT-Diversity).
Repo này chỉ dùng cho mục đích học tập: chạy lại thực nghiệm và báo cáo kết quả.

```bibtex
@article{xu2026language,
  title={Language of Thought Shapes Output Diversity in Large Language Models},
  author={Xu, Shaoyang and Zhang, Wenxuan},
  journal={arXiv preprint arXiv:2601.11227},
  year={2026}
}
```

Pipeline còn dùng các tài nguyên sau, cũng thuộc về tác giả tương ứng:
benchmark và classifier DeBERTa của **NoveltyBench**
([yimingzhang/deberta-v3-large-generation-similarity](https://huggingface.co/yimingzhang/deberta-v3-large-generation-similarity)),
model **Qwen3** và **Qwen3-Embedding** của Qwen Team, các bộ dữ liệu **BLEnD** và **World Values Survey**
(thí nghiệm cultural pluralism).

## 1. Pipeline gồm những gì

| Bước | Script | Model | Đầu ra |
|---|---|---|---|
| 1. Sinh mẫu: ép ngôn ngữ suy nghĩ (Thinking Language Control), sau đó sinh lại câu trả lời tiếng Anh (Output Language Control) | `multilingual_repeated_sampling.py` | Qwen3 (vLLM) | `<GEN_DIR>/`, `<GEN_DIR>_english_answer/` |
| 2. Distinct Score: số cụm câu trả lời khác nhau về nghĩa / số mẫu | `evaluate_distinct.py` | DeBERTa-v3 classifier của NoveltyBench | `<RES_DIR>/*_distinct.jsonl` |
| 3. Similarity Score: cosine trung bình giữa embedding các câu trả lời | `evaluate_similarity.py` | Qwen3-Embedding | `<RES_DIR>/*_similarity.jsonl` |
| 4. In bảng kết quả | `show_distinct.py`, `show_similarity.py` | – | stdout |

Bảng kết quả xét 15 ngôn ngữ suy nghĩ (`en it ms zh ru de iw bg da no sv es tl oc fr`) và cột `mix`.
Cột `mix` lấy mẫu đầu tiên của mỗi ngôn ngữ, tổng cộng 15 mẫu.
Distinct càng **cao** thì càng đa dạng; Similarity càng **thấp** thì càng đa dạng.

`run_pipeline.sh` chạy cả 4 bước liên tiếp.

## 2. Yêu cầu hệ thống

- Linux, hoặc Windows dùng **WSL2** (vLLM 0.8.5 không chạy trên Windows gốc), GPU NVIDIA có CUDA.
- Python 3.12. Thư viện xem `requirements.txt`; danh sách đầy đủ của tác giả xem `pip_packages.txt`.
- Cấu hình gốc của bài báo (Qwen3-8B bf16 và Qwen3-Embedding-8B) cần GPU ≥ 24 GB VRAM.
- Dung lượng ổ đĩa: khoảng 10 GB cho môi trường, 4–16 GB cho mỗi model.

## 3. Cài đặt

```bash
# Trong Ubuntu/WSL2. Nên đặt venv trong thư mục Linux (~), không đặt trên /mnt/c hay /mnt/d,
# vì ở đó chậm và tốn dung lượng ổ Windows.
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
uv venv -p 3.12 ~/cssl-venv && source ~/cssl-venv/bin/activate
uv pip install -r requirements.txt
python -c "import torch, vllm; print(vllm.__version__, torch.cuda.is_available())"   # 0.8.5 True

# Tải trước model, để log không đứng yên lâu ở dòng "Starting to load model" lần chạy đầu
hf download Qwen/Qwen3-1.7B
hf download Qwen/Qwen3-Embedding-0.6B          # chỉ máy chạy chấm điểm cần

# Classifier dùng cho Distinct Score (evaluate_distinct.py đọc thư mục ./deberta-v3).
# Repo này không có tokenizer: lấy tokenizer từ model gốc microsoft/deberta-v3-large.
hf download yimingzhang/deberta-v3-large-generation-similarity --local-dir deberta-v3
hf download microsoft/deberta-v3-large spm.model tokenizer_config.json --local-dir deberta-v3
sha256sum deberta-v3/model.safetensors   # db7b5f11004905d8701c715b2799b487de44503e11600c55380caaac444fc406
```

Nếu tải bị đứng giữa chừng (hay gặp khi ghi lên `/mnt/d` từ WSL), hãy tải vào thư mục Linux
(`--local-dir ~/deberta-v3`) rồi chép sang. Nếu một bước chấm điểm bị lỗi, nó để lại file kết quả
rỗng trong `<RES_DIR>`: phải xoá file rỗng đó (`find <RES_DIR> -size 0 -delete`), nếu không
`evaluate_distinct.py` sẽ in `exist` và bỏ qua ngôn ngữ đó.

## 4. Chạy

Mọi tham số chỉnh qua biến môi trường. Giá trị mặc định là cấu hình của bài báo.

```bash
# (a) Chạy thử nhanh (vài phút): 1 ngôn ngữ, 3 câu hỏi, 2 mẫu, chỉ bước sinh mẫu
LANGS=en NUM_QUESTIONS=3 SAMPLE_NUM=2 STEPS=generate GEN_DIR=smoke_output \
MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 MAX_TOKENS=4096 GPU_UTIL=0.85 bash run_pipeline.sh

# (b) Cấu hình bài báo (GPU >= 24 GB)
bash run_pipeline.sh

# (c) Cấu hình nhóm đã dùng (xem mục 5)
MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 MAX_TOKENS=4096 GPU_UTIL=0.85 \
EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B bash run_pipeline.sh
```

| Biến | Mặc định (bài báo) | Ý nghĩa |
|---|---|---|
| `MODEL` | `Qwen/Qwen3-8B` | Model sinh mẫu |
| `SAMPLE_NUM` | 20 | Số mẫu mỗi câu hỏi mỗi ngôn ngữ. Phải ≥ 15 vì bảng dùng 15 mẫu đầu |
| `NUM_QUESTIONS` | 0 (cả 100 câu) | Chỉ dùng N câu đầu của NoveltyBench-curated |
| `MAX_MODEL_LEN` / `MAX_TOKENS` | 16384 / 8192 | Độ dài ngữ cảnh / số token sinh tối đa |
| `GPU_UTIL`, `MAX_NUM_SEQS` | 0.95, 64 | Tham số bộ nhớ và batch của vLLM |
| `EMBED_MODEL`, `EMBED_OFFLOAD_GB` | `Qwen/Qwen3-Embedding-8B`, 0 | Model embedding; số GB trọng số đẩy sang RAM |
| `GEN_DIR`, `RES_DIR` | `repro_output`, `repro_evaluation_results` | Thư mục đầu ra (không ghi đè dữ liệu gốc của tác giả) |
| `STEPS` | `generate distinct similarity show` | Chọn bước cần chạy |
| `LANGS` | 15 ngôn ngữ | Cột `mix` chỉ được tính khi chạy đủ 15 ngôn ngữ |

Thời gian đo được trên GPU 8 GB, ước lượng cho đủ 100 câu và cách chia việc cho nhóm: xem [TIMING.md](TIMING.md).

Có thể dừng script giữa chừng rồi chạy lại: ngôn ngữ nào đã có file kết quả sẽ được bỏ qua.
Muốn chạy lại một ngôn ngữ thì xoá file tương ứng của ngôn ngữ đó.

Kết quả gốc của tác giả (Qwen3-8B) có sẵn trong repo. Xem bằng lệnh
`python show_distinct.py` và `python show_similarity.py`.

## 5. Các thay đổi so với repo gốc

Các thay đổi chỉ thêm tham số tuỳ chọn; giá trị mặc định giữ nguyên như bài báo.

- `multilingual_repeated_sampling.py`: thêm `--max-model-len`, `--max-tokens`, `--num-questions`.
  Bỏ qua bước đồng bộ cuối (`init_process_group` + `barrier`) khi process group đã được vLLM
  khởi tạo sẵn: với `--dp-size 1`, bước này gây lỗi `trying to initialize the default process group twice!`
  sau khi file kết quả đã ghi xong. Nếu process group chưa được khởi tạo, code vẫn đồng bộ như cũ.
- `evaluate_similarity.py`: thêm `--embed-model`, `--cpu-offload-gb`, `--max-model-len`,
  `--gpu-memory-utilization`; tự tạo thư mục đầu ra.
- `evaluate_distinct.py`: tự tạo thư mục đầu ra.
- `show_distinct.py`, `show_similarity.py`: nhận `--model --temperature --sample_num --output-dir`
  thay vì cố định trong code; bỏ dòng import `transformers` không dùng tới.
- Thêm `requirements.txt`, `run_pipeline.sh` và tài liệu này.

Những điểm khác cấu hình bài báo do giới hạn phần cứng (GPU 8 GB):

| | Bài báo | Nhóm |
|---|---|---|
| Model sinh mẫu | Qwen3-8B (bf16, khoảng 16 GB) | Qwen3-1.7B |
| `MAX_MODEL_LEN` / `MAX_TOKENS` | 16384 / 8192 | 8192 / 4096 |
| Model embedding | Qwen3-Embedding-8B | Qwen3-Embedding-0.6B |
| Thời gian chạy | – | Sinh mẫu khoảng 34 giờ máy (chia 4 người), chấm điểm khoảng 1,1 giờ |

Vì model embedding khác, giá trị tuyệt đối của Similarity không so được với số của tác giả;
chỉ nên so các ngôn ngữ của nhóm với nhau.

Phần cứng và thời gian sinh mẫu thực tế (đủ 100 câu × 20 mẫu, ngày 11–13/12/2026, lấy từ log của từng người):

| Người | GPU | Kiểu số | Thời gian từng ngôn ngữ |
|---|---|---|---|
| Kiệt | RTX 4060 Laptop 8 GB | bf16 | `en` 28 phút, `it` 1 giờ 04, `ru` 38 phút, `de` 36 phút, `da` 1 giờ 38, `sv` 1 giờ 34 |
| Lộc | GPU 6 GB | bf16 | `tl` khoảng 16 giờ 04 |
| Kiên | Tesla T4 16 GB | fp16 | `iw` khoảng 3 giờ 45, `zh` khoảng 32 phút, `es` khoảng 40 phút |
| Lam | Tesla T4 16 GB (Kaggle) | fp16 | `bg` 1 giờ 58, `fr` 41 phút, `ms` 34 phút, `oc` 1 giờ 36, `no` 2 giờ 33 |

T4 không hỗ trợ bf16 nên 8 ngôn ngữ của Kiên và Lam chạy bằng fp16. Các tham số sinh mẫu khác giống nhau
trên mọi máy; `GPU_UTIL` có khác nhưng chỉ ảnh hưởng tới bộ nhớ và tốc độ.

### Hạn chế: ngôn ngữ ít tài nguyên với Qwen3-1.7B

Chạy thử 10 câu NoveltyBench đầu × 20 mẫu cho mỗi ngôn ngữ, với Qwen3-1.7B, `MAX_TOKENS=4096`,
trên RTX 4060 Laptop 8 GB (ngày 10/12/2026). "Mẫu lặp" là mẫu có một câu xuất hiện từ 10 lần trở lên.
"Câu chấm được" là câu hỏi còn ≥ 15 câu trả lời tiếng Anh, vì `show_*.py` bỏ qua câu hỏi có ít hơn 15.

| Ngôn ngữ | Thời gian sinh (10 câu) | Mẫu lặp | Mẫu đóng `</think>` | Câu chấm được | Distinct ↑ | Similarity ↓ |
|---|---|---|---|---|---|---|
| `en` | ~4,7 phút | 4/200 | 197/200 | 10/10 | 32,67 | 74,79 |
| `zh` | ~2,9 phút | 0/200 | 200/200 | 10/10 | 28,67 | 74,76 |
| `oc` | ~10,7 phút | 36/200 | 160/200 | 8/10 | 47,50 | 67,66 |
| `iw` | ~25 phút | 114/200 | 72/200 | **0/10** | – | – |
| `tl` | ~35,6 phút | 146/200 | 48/200 | **0/10** | – | – |

- Khi bị ép suy nghĩ bằng tiếng Tagalog (`tl`) hoặc tiếng Hebrew (`iw`), Qwen3-1.7B thường rơi vào
  vòng lặp ngay từ đầu, lặp một câu tới khi chạm `MAX_TOKENS` và không đóng `</think>`. Mẫu đó
  không có câu trả lời tiếng Anh. Cột `tl` và `iw` vì vậy không có điểm (`show_distinct.py` in `0.0`).
  Qwen3-8B của tác giả cũng lặp, nhưng ít hơn nhiều (ví dụ `tl`: 425/2000 mẫu).
- Các mẫu lặp chạy đủ 4096 token và chiếm hết KV cache. vLLM phải preempt và tính lại, nên tốc độ
  giảm từ khoảng 780 xuống 320–400 token/s. Mỗi ngôn ngữ này chậm hơn `en` khoảng 5–8 lần.
- Với `oc`, model hầu như không suy nghĩ bằng tiếng Occitan mà bằng tiếng Catalan, có lẫn tiếng
  Tây Ban Nha: ép ngôn ngữ suy nghĩ không có tác dụng hoàn toàn. Điểm `oc` chỉ dựa trên những câu
  còn đủ mẫu, nên không so sánh trực tiếp được với các cột khác.
- Nhóm giữ nguyên cấu hình (không thêm `repetition_penalty`) để không làm thay đổi phương pháp,
  và ghi nhận đây là hạn chế khi áp dụng phương pháp cho model nhỏ. Cột `mix` lấy câu trả lời
  đầu tiên của mỗi ngôn ngữ và cần đủ 15 mẫu, nên câu hỏi nào thiếu câu trả lời ở bất kỳ ngôn ngữ nào
  sẽ bị loại hẳn. Khi chạy đủ, `iw` thiếu 2 câu và `tl` thiếu 4 câu, nên `mix` còn 94/100 câu.

## 6. Kết quả

Kết quả của nhóm (Qwen3-1.7B, T = 0.6, 100 câu × 20 mẫu, chấm ngày 13/12/2026). "Số câu" là số câu hỏi
có ít nhất 15 câu trả lời tiếng Anh, tức là số câu được tính vào điểm trung bình:

| | en | it | ms | zh | ru | de | iw | bg | da | no | sv | es | tl | oc | fr | **mix** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Distinct ↑ | 38.60 | 53.49 | 43.91 | 43.47 | 52.11 | 54.69 | – | 50.67 | 53.60 | 53.83 | 51.41 | 49.21 | – | 53.33 | 49.06 | **60.92** |
| Similarity ↓ | 81.74 | 81.52 | 84.87 | 84.19 | 80.55 | 80.15 | – | 82.74 | 80.72 | 83.42 | 83.19 | 83.54 | – | 81.88 | 82.51 | **79.45** |
| Số câu | 100 | 87 | 99 | 100 | 98 | 98 | 0 | 40 | 74 | 27 | 66 | 97 | 0 | 70 | 92 | 94 |

Nhận xét:

- **Kết luận chính của bài báo được tái lập:** `mix` đa dạng nhất ở cả hai thước đo. Điều này vẫn đúng khi so
  `mix` với từng ngôn ngữ chỉ trên những câu hỏi cả hai cùng có điểm. Ví dụ với `en` (94 câu chung):
  Distinct 60.92 so với 38.79, Similarity 79.45 so với 81.68.
- **Distinct:** cả 13 ngôn ngữ khác có điểm đều cao hơn `en`, cùng xu hướng với bài báo.
- **Similarity chỉ khớp một phần:** khi so với `en` trên cùng câu hỏi, `it ru de da oc bg` đa dạng hơn, còn
  `ms zh no sv es fr` kém đa dạng hơn. Trong bài báo, mọi ngôn ngữ đều đa dạng hơn `en`.
- `tl` và `iw` không có câu nào đủ 15 câu trả lời. Script in `0.0` cho hai cột này, nhưng đó là thiếu dữ liệu,
  không phải điểm 0.
- Điểm của `no` (27 câu) và `bg` (40 câu) kém tin cậy. Các cột tính trên số câu khác nhau, nên cần thận trọng
  khi so trực tiếp hai cột trong bảng.

Số gốc của tác giả (Qwen3-8B, T = 0.6, lấy từ `evaluation_results/` trong repo):

| | en | it | ms | zh | ru | de | iw | bg | da | no | sv | es | tl | oc | fr | **mix** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Distinct ↑ | 28.55 | 34.60 | 33.47 | 29.00 | 34.14 | 35.67 | 41.33 | 39.80 | 36.03 | 39.69 | 36.74 | 32.33 | 38.35 | 38.87 | 33.93 | **43.73** |
| Similarity ↓ | 87.28 | 85.43 | 86.53 | 86.73 | 85.57 | 85.14 | 83.66 | 84.89 | 84.79 | 83.93 | 85.14 | 85.76 | 83.20 | 80.79 | 84.57 | **82.84** |
