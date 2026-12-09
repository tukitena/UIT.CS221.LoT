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

# Classifier dùng cho Distinct Score (evaluate_distinct.py đọc thư mục ./deberta-v3)
huggingface-cli download yimingzhang/deberta-v3-large-generation-similarity --local-dir deberta-v3
```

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

Có thể dừng script giữa chừng rồi chạy lại: ngôn ngữ nào đã có file kết quả sẽ được bỏ qua.
Muốn chạy lại một ngôn ngữ thì xoá file tương ứng của ngôn ngữ đó.

Kết quả gốc của tác giả (Qwen3-8B) có sẵn trong repo. Xem bằng lệnh
`python show_distinct.py` và `python show_similarity.py`.

## 5. Các thay đổi so với repo gốc

Các thay đổi chỉ thêm tham số tuỳ chọn; giá trị mặc định giữ nguyên như bài báo.

- `multilingual_repeated_sampling.py`: thêm `--max-model-len`, `--max-tokens`, `--num-questions`.
- `evaluate_similarity.py`: thêm `--embed-model`, `--cpu-offload-gb`, `--max-model-len`,
  `--gpu-memory-utilization`; tự tạo thư mục đầu ra.
- `evaluate_distinct.py`: tự tạo thư mục đầu ra.
- `show_distinct.py`, `show_similarity.py`: nhận `--model --temperature --sample_num --output-dir`
  thay vì cố định trong code; bỏ dòng import `transformers` không dùng tới.
- Thêm `requirements.txt`, `run_pipeline.sh` và tài liệu này.

Những điểm khác cấu hình bài báo do giới hạn phần cứng (GPU 8 GB):
_(điền sau khi chạy: model, MAX_MODEL_LEN/MAX_TOKENS, model embedding, thời gian chạy)_

## 6. Kết quả

_(điền sau khi chạy: bảng Distinct/Similarity của nhóm đặt cạnh số gốc của tác giả bên dưới)_

Số gốc của tác giả (Qwen3-8B, T = 0.6, lấy từ `evaluation_results/` trong repo):

| | en | it | ms | zh | ru | de | iw | bg | da | no | sv | es | tl | oc | fr | **mix** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Distinct ↑ | 28.55 | 34.60 | 33.47 | 29.00 | 34.14 | 35.67 | 41.33 | 39.80 | 36.03 | 39.69 | 36.74 | 32.33 | 38.35 | 38.87 | 33.93 | **43.73** |
| Similarity ↓ | 87.28 | 85.43 | 86.53 | 86.73 | 85.57 | 85.14 | 83.66 | 84.89 | 84.79 | 83.93 | 85.14 | 85.76 | 83.20 | 80.79 | 84.57 | **82.84** |
