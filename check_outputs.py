"""Kiểm tra file sinh mẫu của từng ngôn ngữ trước khi chấm điểm hoặc gom kết quả.

Tên file không ghi dataset, nên một file của bộ câu hỏi khác vẫn chấm được mà không báo lỗi.
Script so số câu, thứ tự, nội dung câu hỏi, prompt ngôn ngữ và số mẫu với dataset đã chọn.
Thoát với mã 1 nếu có file thiếu hoặc sai.

    python check_outputs.py --dataset semantic-qa-150
    python check_outputs.py --dataset semantic-qa-150 --langs en it ru
"""
import argparse
import json
import os
import sys

LANGS = ["en", "it", "ms", "zh", "ru", "de", "iw", "bg", "da", "no", "sv", "es", "tl", "oc", "fr"]


def load_questions(dataset):
    if dataset == "semantic-qa-150":
        with open("data/semantic-qa-150/qa_150.json", encoding="utf-8") as f:
            return [q for group in json.load(f).values() for q in group]
    from datasets import load_from_disk
    return list(load_from_disk("data/novelty-bench/curated")["prompt"])


def check_file(path, questions, control, sample_num, english):
    """Trả về (danh sách lỗi, các bản ghi)."""
    if not os.path.exists(path):
        return ["thiếu file"], []
    try:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
    except ValueError as e:
        return [f"JSON hỏng: {e}"], []
    if len(rows) != len(questions):
        return [f"có {len(rows)} câu, cần {len(questions)}"], rows
    errors = []
    for i, (row, q) in enumerate(zip(rows, questions)):
        if row["idx"] != i or row["question"] != q:
            errors.append(f"câu {i}: sai idx hoặc nội dung câu hỏi")
        elif (f"{control['instruction']}\n\nQuestion: {q}\n" not in row["prompt"]
              or not row["prompt"].endswith(control["prefix"])):
            errors.append(f"câu {i}: prompt không phải của ngôn ngữ này")
        elif len(row["responses"]) != sample_num:
            errors.append(f"câu {i}: có {len(row['responses'])} mẫu, cần {sample_num}")
        elif english and len(row.get("final_answer", [])) != len(row.get("gen_id", [])):
            errors.append(f"câu {i}: final_answer và gen_id lệch nhau")
    return errors, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["novelty", "semantic-qa-150"])
    p.add_argument("--gen-dir", help="mặc định: outputs/<dataset>/repro_output")
    p.add_argument("--langs", nargs="+", default=LANGS)
    p.add_argument("--model", default="Qwen3-1.7B")
    p.add_argument("--temperature", default="0.6")
    p.add_argument("--sample_num", type=int, default=20)
    a = p.parse_args()

    questions = load_questions(a.dataset)
    with open("prompt_for_thinking_language_control.json", encoding="utf-8") as f:
        controls = json.load(f)
    gen_dir = a.gen_dir or f"outputs/{a.dataset}/repro_output"
    failed = []
    for lang in a.langs:
        name = f"{a.model}_{lang}_{a.temperature}_{a.sample_num}_0_dp_rank_0.jsonl"
        e1, r1 = check_file(f"{gen_dir}/{name}", questions, controls[lang], a.sample_num, False)
        e2, r2 = check_file(f"{gen_dir}_english_answer/{name}", questions, controls[lang], a.sample_num, True)
        errors = [f"pha 1: {e}" for e in e1] + [f"pha 2: {e}" for e in e2]
        if not errors and any(x["responses"] != y["responses"] for x, y in zip(r1, r2)):
            errors.append("pha 1 và pha 2 không cùng một lần chạy")
        if errors:
            failed.append(lang)
            print(f"{lang}: LỖI - {'; '.join(errors[:3])}" + (f" (và {len(errors) - 3} lỗi khác)" if len(errors) > 3 else ""))
        else:
            n = [len(r.get("final_answer", [])) for r in r2]
            print(f"{lang}: OK | câu chấm được (>= 15 câu trả lời): {sum(k >= 15 for k in n)}/{len(n)}"
                  f" | câu không có câu trả lời: {n.count(0)}")
    print(f"=> {len(a.langs) - len(failed)}/{len(a.langs)} ngôn ngữ đạt" + (f"; cần xử lý: {' '.join(failed)}" if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
