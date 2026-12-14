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
| `NUM_QUESTIONS` | 0 (tất cả) | Chỉ dùng N câu đầu của dataset |
| `MAX_MODEL_LEN` / `MAX_TOKENS` | 16384 / 8192 | Độ dài ngữ cảnh / số token sinh tối đa |
| `GPU_UTIL`, `MAX_NUM_SEQS` | 0.95, 64 | Tham số bộ nhớ và batch của vLLM |
| `EMBED_MODEL`, `EMBED_OFFLOAD_GB` | `Qwen/Qwen3-Embedding-8B`, 0 | Model embedding; số GB trọng số đẩy sang RAM |
| `DATASET` | `novelty` | `novelty` (NoveltyBench, 100 câu) hoặc `semantic-qa-150` (mục 7) |
| `GEN_DIR`, `RES_DIR` | `outputs/$DATASET/repro_output`, `outputs/$DATASET/repro_evaluation_results` | Thư mục đầu ra, tách riêng theo dataset (không ghi đè dữ liệu gốc của tác giả) |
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

## 7. Dataset thứ hai: Semantic Diversity QA (150 câu)

Nguồn: [sociocom/semantic-diversity-qa](https://github.com/sociocom/semantic-diversity-qa), dữ liệu của bài báo
[Single-Agent Generation Surpasses Multi-Agent Systems in Semantic Diversity](https://aclanthology.org/2026.findings-acl.1894/)
(Findings of ACL 2026). Trích dẫn xem `data/semantic-diversity-qa/README.md`.

- `data/semantic-diversity-qa/qa.json`: bộ gốc, 300 câu (5 nhóm × 60).
- `data/semantic-qa-150/qa_150.json`: bộ nhóm đã chốt (`semantic-qa-150-v1`), 150 câu (5 nhóm × 30).
  SHA-256 `444ee5de3ea9cbc7ed17ae3be2f1dda82dc0a4c373cbcec6cac904308ac9e5be`.
- `data/semantic-qa-150/question_index_150.json`: đối chiếu `idx` mới (0–149) với vị trí trong bộ gốc.

Output nằm trong `outputs/semantic-qa-150/`, cùng cấu trúc với `outputs/novelty/`. Tên file không ghi dataset,
nên không chép lẫn file giữa hai thư mục.

```bash
# Chạy thử: 3 câu đầu, ghi ra thư mục riêng (không dùng NUM_QUESTIONS với thư mục output thật)
DATASET=semantic-qa-150 LANGS=en NUM_QUESTIONS=3 GEN_DIR=smoke_output RES_DIR=smoke_output_eval \
STEPS="generate distinct similarity" MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 MAX_TOKENS=4096 GPU_UTIL=0.85 \
EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B bash run_pipeline.sh

# Sinh mẫu cho các ngôn ngữ được phân công
mkdir -p outputs/semantic-qa-150/logs
DATASET=semantic-qa-150 LANGS="<các ngôn ngữ>" STEPS=generate MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 \
MAX_TOKENS=4096 GPU_UTIL=0.85 bash run_pipeline.sh 2>&1 | tee -a outputs/semantic-qa-150/logs/run_<Tên>.log

# Khi đã chép file của cả nhóm vào outputs/semantic-qa-150/: kiểm tra, rồi chấm điểm đủ 15 ngôn ngữ + mix
python check_outputs.py --dataset semantic-qa-150 && \
DATASET=semantic-qa-150 STEPS="distinct similarity show" MODEL=Qwen/Qwen3-1.7B GPU_UTIL=0.85 \
EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B bash run_pipeline.sh 2>&1 | tee -a outputs/semantic-qa-150/logs/eval_<Tên>.log
```

`check_outputs.py` báo lỗi nếu thiếu file, sai bộ câu hỏi, sai thứ tự, sai ngôn ngữ hoặc sai số mẫu.
Nó không biết được `MAX_TOKENS` mỗi người đã dùng, nên vẫn phải đối chiếu log.

### Kết quả trên 150 câu

Qwen3-1.7B, T = 0.6, 150 câu × 20 mẫu, cùng cấu hình với mục 6, chấm ngày 15/12/2026 (Distinct và Similarity
cho 15 ngôn ngữ + `mix` mất khoảng 1 giờ 10 trên RTX 4060 Laptop). "Số câu" là số câu hỏi có ít nhất 15 câu
trả lời tiếng Anh, tức là số câu được tính vào điểm trung bình:

| | en | it | ms | zh | ru | de | iw | bg | da | no | sv | es | tl | oc | fr | **mix** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Distinct ↑ | 16.89 | 29.50 | 26.80 | 19.51 | 26.67 | 31.32 | – | 21.08 | 21.35 | 15.24 | 27.29 | 27.45 | – | 25.32 | 31.97 | **36.48** |
| Similarity ↓ | 93.96 | 91.67 | 92.25 | 93.81 | 92.72 | 91.74 | – | 90.47 | 90.66 | 89.50 | 89.92 | 92.51 | – | 90.51 | 92.12 | **90.25** |
| Số câu | 150 | 139 | 150 | 150 | 150 | 146 | 0 | 37 | 79 | 7 | 86 | 145 | 0 | 129 | 147 | 146 |

Các cột tính trên số câu khác nhau, nên bảng dưới so `mix` với từng ngôn ngữ chỉ trên những câu cả hai cùng có
điểm. Trong ngoặc vuông là khoảng tin cậy 95% của chênh lệch (`mix` trừ ngôn ngữ đó), tính bằng bootstrap
theo câu hỏi, 4000 lần lấy mẫu lại. Khoảng chứa 0 nghĩa là chưa kết luận được.

| Ngôn ngữ | Câu chung | Distinct: ngôn ngữ / `mix` | Chênh lệch | Similarity: ngôn ngữ / `mix` | Chênh lệch |
|---|---|---|---|---|---|
| `en` | 146 | 16.99 / 36.48 | +19.50 [16.89, 22.28] | 93.92 / 90.25 | −3.67 [−4.06, −3.30] |
| `it` | 135 | 29.68 / 33.48 | +3.80 [1.78, 5.83] | 91.63 / 90.16 | −1.47 [−1.85, −1.10] |
| `ms` | 146 | 27.08 / 36.48 | +9.41 [7.40, 11.46] | 92.20 / 90.25 | −1.95 [−2.30, −1.61] |
| `zh` | 146 | 19.68 / 36.48 | +16.80 [14.16, 19.63] | 93.78 / 90.25 | −3.53 [−3.91, −3.15] |
| `ru` | 146 | 26.99 / 36.48 | +9.50 [7.26, 11.87] | 92.72 / 90.25 | −2.46 [−2.81, −2.13] |
| `de` | 142 | 31.46 / 35.63 | +4.18 [1.74, 6.48] | 91.73 / 90.19 | −1.53 [−1.88, −1.18] |
| `bg` | 35 | 21.33 / 23.62 | +2.29 [−1.14, 5.71] | 90.66 / 90.18 | −0.47 [−1.10, 0.20] |
| `da` | 77 | 21.47 / 25.80 | +4.33 [1.56, 7.01] | 90.71 / 89.42 | −1.29 [−1.81, −0.80] |
| `no` | 7 | 15.24 / 14.29 | −0.95 [−6.67, 5.71] | 89.50 / 89.21 | −0.29 [−1.91, 1.05] |
| `sv` | 85 | 27.45 / 27.84 | +0.39 [−2.27, 2.98] | 89.99 / 89.65 | −0.34 [−0.86, 0.15] |
| `es` | 141 | 27.52 / 36.26 | +8.75 [6.43, 11.06] | 92.48 / 90.21 | −2.27 [−2.65, −1.90] |
| `oc` | 125 | 25.17 / 31.09 | +5.92 [3.57, 8.21] | 90.52 / 89.98 | −0.54 [−0.94, −0.14] |
| `fr` | 143 | 32.40 / 35.62 | +3.22 [1.17, 5.41] | 92.11 / 90.22 | −1.90 [−2.23, −1.57] |

Nhận xét:

- **Xu hướng chính của bài báo được lặp lại trên bộ câu hỏi thứ hai:** `mix` có Distinct cao nhất. So trên cùng
  câu hỏi, `mix` đa dạng hơn rõ ở cả hai thước đo so với 10 ngôn ngữ (`en it ms zh ru de da es oc fr`).
- **Với `sv`, `bg`, `no` thì chưa kết luận được:** khoảng tin cậy ở cả hai thước đo đều chứa 0. Trong bảng đầu,
  `sv` và `no` có Similarity thấp hơn `mix` vì được tính trên ít câu hơn; trên cùng câu hỏi thì `mix` thấp hơn một chút.
- **`en` kém đa dạng nhất:** so với `en` trên cùng câu hỏi, cả 12 ngôn ngữ khác có điểm đều có Distinct cao hơn và
  Similarity thấp hơn. Riêng Similarity của `zh` gần như bằng `en` (93.81 so với 93.96, khoảng tin cậy chứa 0).
  `no` trông có Distinct thấp hơn `en` trong bảng đầu chỉ vì có 7 câu; trên 7 câu đó `en` đạt 8.57.
- **Khác với NoveltyBench:** ở đó Similarity chỉ khớp một phần với bài báo, còn ở bộ này mọi ngôn ngữ có điểm đều
  không kém đa dạng hơn `en`, đúng xu hướng của bài báo.
- **Mức đa dạng thấp hơn nhiều so với NoveltyBench** (Distinct của `mix` 36.48 so với 60.92, của `en` 16.89 so với
  38.60). Nhóm chưa kiểm chứng nguyên nhân.

Hạn chế:

- `tl` và `iw` không có câu nào đủ 15 câu trả lời. Script in `0.0` cho hai cột này, nhưng đó là thiếu dữ liệu,
  không phải điểm 0. Nguyên nhân là model lặp vòng, như ở mục 5.
- Điểm của `no` (7 câu) và `bg` (37 câu) kém tin cậy.
- `mix` còn 146/150 câu, vì 4 câu không có câu trả lời nào ở một ngôn ngữ: `idx` 62 (`no`), 85 (`iw`), 112 và 132 (`tl`).
- Năm ngôn ngữ chạy bằng bf16, mười ngôn ngữ còn lại chạy bằng fp16 (T4 không hỗ trợ bf16).

Số câu trả lời tiếng Anh thu được và thời gian sinh mẫu (ngày 12–15/12/2026, lấy từ `outputs/semantic-qa-150/logs/`):

| Người | GPU | Kiểu số | Ngôn ngữ: số câu trả lời / 3000, thời gian |
|---|---|---|---|
| Kiệt | RTX 4060 Laptop 8 GB | bf16 | `en` 3000, 1 giờ 06; `it` 2759, 1 giờ 51; `ru` 2987, 1 giờ 04; `de` 2841, 1 giờ 21; `da` 2123, 3 giờ 34 |
| Lộc | Tesla T4 16 GB | fp16 | `sv` 2240, ít nhất 2 giờ 23; `tl` 592, ít nhất 6 giờ 57 |
| Kiên | Tesla T4 16 GB | fp16 | `zh` 2995, 1 giờ 05; `es` 2785, ít nhất 1 giờ 06; `iw` 659, ít nhất 6 giờ 53 |
| Lam | Tesla T4 16 GB (Kaggle) | fp16 | `bg` 1774, 4 giờ 03; `fr` 2871, 1 giờ 19; `ms` 2923, 1 giờ 21; `oc` 2597, 2 giờ 09; `no` 1103, 5 giờ 33 |

"Ít nhất" là vì log không ghi giờ kết thúc, nên chỉ tính được tới dòng log cuối cùng có mốc giờ.
