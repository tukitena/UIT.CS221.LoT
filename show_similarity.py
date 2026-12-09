import json
import os
import numpy as np

import argparse
_p = argparse.ArgumentParser()
_p.add_argument("--model", default="Qwen3-8B")
_p.add_argument("--temperature", type=float, default=0.6)
_p.add_argument("--sample_num", type=int, default=20)
_p.add_argument("--flag", type=int, default=0)
_p.add_argument("--output-dir", default="evaluation_results")
_a = _p.parse_args()
model = _a.model
languages = ["en", "it", "ms", "zh", "ru", "de", "iw", "bg", "da", "no", "sv",
             "es", "tl", "oc", "fr", "mix"]
temperature = _a.temperature
data = "novelty"
output_dir = _a.output_dir
result_table = {}

for lang in languages:
    if lang == 'mix':
        path =  f"{output_dir}/{model}_multilingual_{temperature}_{_a.sample_num}_{_a.flag}_similarity.jsonl"
    else:
        path = f"{output_dir}/{model}_{lang}_{temperature}_{_a.sample_num}_{_a.flag}_similarity.jsonl"

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as f:
        instances = [json.loads(l) for l in f]

    if len(instances) == 0:
        raise FileNotFoundError(path)

    res_lst = []
    less_cot = 0

    for item in instances:
        score = item.get("score", [])

        if len(score) < 15:
            less_cot += 1
            continue
        score = score[:15]
        all_score = []
        for s in score:
            all_score.extend(s)
        avg = np.mean(score).item()
        res_lst.append(avg)
    if len(res_lst) == 0:
        avg_res = 0.0
    else:
        avg_res = sum(res_lst) / len(res_lst)
    result_table[lang] = round(avg_res*100, 3)

print(result_table)