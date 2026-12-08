# ViDoRe infovqa: 100 questions over 100 pages

Text layer: yes (dataset OCR)

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) |
|---|---|---|---|---|---|
| text | 0.78 | 0.87 | 0.9 | 0.827 | 0.013 |
| clip | 0.36 | 0.56 | 0.64 | 0.476 | 0.093 |
| visual | 0.36 | 0.56 | 0.64 | 0.476 | 0.036 |
| hybrid | 0.59 | 0.71 | 0.82 | 0.682 | 0.034 |
| auto | 0.75 | 0.84 | 0.9 | 0.804 | 0.018 |

Auto routes: {'text': 79, 'visual': 6, 'hybrid': 15}
