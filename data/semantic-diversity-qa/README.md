# Creative Open-Ended Question Dataset

This repository provides the public dataset and core generation implementations for the paper **[Single-Agent Generation Surpasses Multi-Agent Systems in Semantic Diversity](https://aclanthology.org/2026.findings-acl.1894/)**, published in *Findings of the Association for Computational Linguistics: ACL 2026*.

## Dataset Creation

This dataset was generated using GPT. It contains 300 English open-ended questions organized into five task categories, with 60 questions per category. The generated questions were grouped by task category and saved in `qa.json`.

| Task Category | Description | Number of Questions |
|---|---|---:|
| Alternative Uses Task | Explore alternative uses for everyday objects. | 60 |
| Impossible Situations / Consequences Task | Explore the consequences of impossible or unusual situations. | 60 |
| Improvement Task | Propose ways to improve objects or products. | 60 |
| Just Suppose Task | Explore changes arising from hypothetical scenarios. | 60 |
| Bridge-the-Associative-Gap Task | Identify connections between two things. | 60 |

## Question Format

Each category uses a fixed question template. The fixed wording defines the task, while the variable content specifies the object, scenario, improvement target, or pair of concepts for an individual question. Placeholders below are explanatory notation; the dataset stores complete questions.

| Task Category | Fixed Template | Variable Core Content | Example from the Dataset |
|---|---|---|---|
| Alternative Uses Task | `What are alternative uses for {object}?` | The object whose alternative uses should be explored. | What are alternative uses for **a paperclip**? |
| Impossible Situations / Consequences Task | `What would happen if {scenario}?` | The hypothetical condition whose consequences should be explored. | What would happen if **humans could fly like birds**? |
| Improvement Task | `How could you improve {object} {improvement_goal}?` | The object to improve and the desired outcome or function. Goals are introduced with wording such as `to …` or `for …`. | How could you improve **a bicycle** **to make it safer**? |
| Just Suppose Task | `Just suppose {scenario}—what would change?` | The hypothetical condition whose effects should be explored. | Just suppose **humans could breathe underwater**—what would change? |
| Bridge-the-Associative-Gap Task | `What is the connection between {concept_1} and {concept_2}?` | The two objects or concepts to connect. | What is the connection between **a cloud** and **a pillow**? |

For example, in `What are alternative uses for a paperclip?`, the fixed task wording is `What are alternative uses for …?`, and the question-specific core is `a paperclip`. In an improvement question, both the object and the improvement goal are part of the variable content.

## Citation

If you use this dataset in your research, please cite the associated paper:

```bibtex
@inproceedings{encheng-etal-2026-single,
  title = {Single-Agent Generation Surpasses Multi-Agent Systems in Semantic Diversity},
  author = {Encheng, Cui and Peng, Shaowen and Ito, Kazuhiro and Jinsha, XU and Shohei, Hisada and Wakamiya, Shoko and Aramaki, Eiji},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year = {2026},
  pages = {37993--38008},
  publisher = {Association for Computational Linguistics},
  doi = {10.18653/v1/2026.findings-acl.1894},
  url = {https://aclanthology.org/2026.findings-acl.1894/}
}
```
