# Ghi nhận chạy thử và ước lượng thời gian

Số đo từ các lần chạy thử ngày 10/12/2026, dùng để ước lượng thời gian chạy đủ pipeline và chia việc.
Dữ liệu đầu ra của các lần chạy thử đã được xoá; file này giữ lại các con số cần thiết.

## Cấu hình máy và tham số

- GPU: NVIDIA GeForce RTX 4060 Laptop 8 GB; Windows 11 + WSL2 Ubuntu 22.04 (vLLM báo `pin_memory=False` do WSL).
- Model sinh mẫu: `Qwen/Qwen3-1.7B`, `MAX_MODEL_LEN=8192`, `MAX_TOKENS=4096`, `GPU_UTIL=0.85`, `MAX_NUM_SEQS=64`.
  vLLM báo `Maximum concurrency for 8192 tokens per request: 3.49x`, nên KV cache chỉ đủ chứa vài chuỗi dài cùng lúc.
- Model embedding: `Qwen/Qwen3-Embedding-0.6B`. Classifier: `deberta-v3` (NoveltyBench).
- Mỗi ngôn ngữ chạy 10 câu NoveltyBench đầu × `SAMPLE_NUM=20`, tức 1/10 khối lượng thật.

Lệnh đã dùng (thay `LANGS` theo ngôn ngữ cần đo):

```bash
LANGS="en tl zh" NUM_QUESTIONS=10 SAMPLE_NUM=20 STEPS="generate distinct similarity" \
GEN_DIR=timing_output RES_DIR=timing_eval MODEL=Qwen/Qwen3-1.7B MAX_MODEL_LEN=8192 MAX_TOKENS=4096 \
GPU_UTIL=0.85 EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B bash run_pipeline.sh
```

## Sinh mẫu (10 câu × 20 mẫu)

"Pha 1" là bước suy nghĩ bằng ngôn ngữ đích. "Pha 2" là bước sinh lại câu trả lời tiếng Anh, chỉ chạy cho
các mẫu đã đóng `</think>`. Tổng thời gian tính từ mốc giờ trong log, đã gồm khoảng 40 giây nạp model.

| Ngôn ngữ | Pha 1 | Tốc độ pha 1 | Pha 2 | Tổng | Token suy nghĩ TB / mẫu | Mẫu chạm 4096 | Câu trả lời tiếng Anh |
|---|---|---|---|---|---|---|---|
| `zh` | 1 phút 26 giây | 1264 tok/s | 40 giây | 2 phút 52 giây | 544 | 0/200 | 200 |
| `en` | 3 phút 21 giây | 780 tok/s | 45 giây | 4 phút 44 giây | 785 | 3/200 | 197 |
| `oc` | 9 phút 29 giây | 508 tok/s | 42 giây | 10 phút 43 giây | 1439 | 36/200 | 160 |
| `iw` | 24 phút 17 giây | 395 tok/s | 15 giây | 25 phút 09 giây | 2859 | 100/200 | 72 |
| `tl` | 33 phút 25 giây | 339 tok/s | 1 phút 36 giây | 35 phút 36 giây | 3393 | 148/200 | 48 |

Thời gian gần như tỉ lệ với tổng số token. Mẫu càng dài thì tốc độ càng giảm, vì KV cache đầy khiến
vLLM phải preempt rồi tính lại chuỗi. Nguyên nhân mẫu dài ở `tl`/`iw` là lặp vòng (xem mục *Hạn chế*
trong [REPRODUCE.md](REPRODUCE.md)).

## Chấm điểm (10 câu)

| Bước | Thời gian mỗi ngôn ngữ | Ghi chú |
|---|---|---|
| Distinct | 20–33 giây | Khoảng 10 giây nạp DeBERTa, sau đó khoảng 50 ms một cặp (en: 420 cặp) |
| Similarity | 21–23 giây | Gần như toàn bộ là thời gian khởi tạo vLLM embedding |

## Ước lượng cho đủ 100 câu

| | Ước lượng |
|---|---|
| `zh` | khoảng 20 phút |
| `en` | khoảng 40 phút |
| `oc` | khoảng 1,7 giờ |
| `iw` | khoảng 4 giờ |
| `tl` | khoảng 6 giờ |
| 10 ngôn ngữ chưa đo (`it ms ru de bg da no sv es fr`) | giả định 20–45 phút mỗi ngôn ngữ; `no`, `ms` có rủi ro chậm hơn |
| **Sinh mẫu cả 15 ngôn ngữ trên một máy** | **khoảng 17–20 giờ** |
| Chấm điểm 15 ngôn ngữ + `mix` | khoảng 1–1,5 giờ (Distinct khoảng 4 phút, Similarity khoảng 1 phút mỗi cột) |

Mười câu đầu chưa chắc đại diện cho cả bộ, nên các con số trên chỉ để chia việc, không phải cam kết.
`tl` và `iw` không cho điểm riêng nhưng vẫn phải chạy đủ, vì cột `mix` cần đủ 15 file với cùng số câu hỏi.

## Thời gian tải model (lần đầu trên mỗi máy)

| Model | Dung lượng | Ghi nhận |
|---|---|---|
| `Qwen/Qwen3-1.7B` | khoảng 4 GB | khoảng 20 phút (khoảng 10 MB/s). Log đứng yên ở `Starting to load model` trong lúc tải |
| `Qwen/Qwen3-Embedding-0.6B` | khoảng 1,2 GB | vài phút |
| `deberta-v3` | khoảng 1,7 GB | `hf download` bị treo nhiều lần khi ghi lên `/mnt/d`; tải bằng `curl -C -` vào `~` mất khoảng 9 phút (khoảng 2,6 MB/s) |

## Chia việc đề xuất (4 máy, GPU tương đương)

| Người | Ngôn ngữ | Ước tính |
|---|---|---|
| A | `tl` | khoảng 6 giờ |
| B | `iw zh es` | khoảng 5,5 giờ |
| C | `oc no ms bg fr` | khoảng 5 giờ |
| D (gom file + chấm điểm) | `en it ru de da sv` | khoảng 4 giờ + 1,5 giờ chấm |

Mỗi người chạy `STEPS=generate LANGS="..."` với đúng `MODEL`, `MAX_MODEL_LEN`, `MAX_TOKENS`, `SAMPLE_NUM`
như trên, rồi gửi các file `outputs/novelty/repro_output_english_answer/*.jsonl` cho người D. Người D chạy
`STEPS="distinct similarity show"` với đủ 15 ngôn ngữ.
