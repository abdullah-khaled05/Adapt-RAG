# ViDoRe docvqa: 100 questions over 100 pages

Text: ADAPT-RAG OCR on 100 pages

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) |
|---|---|---|---|---|---|
| text | 0.29 | 0.42 | 0.44 | 0.362 | 0.009 |
| clip | 0.08 | 0.14 | 0.2 | 0.136 | 0.021 |
| visual | 0.08 | 0.14 | 0.2 | 0.136 | 0.021 |
| hybrid | 0.17 | 0.27 | 0.31 | 0.25 | 0.021 |
| auto | 0.26 | 0.36 | 0.39 | 0.331 | 0.015 |

Auto routes: {'text': 48, 'visual': 4, 'hybrid': 48}
