# ADAPT-RAG retrieval evaluation

| Strategy | Subset | n | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) | Tokens | Image tokens |
|---|---|---|---|---|---|---|---|---|---|
| text | all | 36 | 0.47 | 0.72 | 0.75 | 0.61 | 0.013 | 1326 | 0 |
| text | text_questions | 18 | 0.78 | 0.94 | 0.94 | 0.86 | 0.014 | 1361 | 0 |
| text | visual_questions | 18 | 0.17 | 0.50 | 0.56 | 0.35 | 0.012 | 1290 | 0 |
| text | visual_with_reference | 11 | 0.00 | 0.27 | 0.36 | 0.17 | 0.011 | 1282 | 0 |
| text | visual_no_reference | 7 | 0.43 | 0.86 | 0.86 | 0.64 | 0.015 | 1303 | 0 |
| clip | all | 36 | 0.14 | 0.22 | 0.25 | 0.20 | 0.045 | 2525 | 1928 |
| clip | text_questions | 18 | 0.06 | 0.11 | 0.11 | 0.09 | 0.034 | 2538 | 1928 |
| clip | visual_questions | 18 | 0.22 | 0.33 | 0.39 | 0.32 | 0.056 | 2512 | 1928 |
| clip | visual_with_reference | 11 | 0.18 | 0.27 | 0.27 | 0.26 | 0.025 | 2528 | 1928 |
| clip | visual_no_reference | 7 | 0.29 | 0.43 | 0.57 | 0.41 | 0.104 | 2485 | 1928 |
| visual | all | 36 | 0.47 | 0.58 | 0.58 | 0.53 | 0.029 | 2603 | 1928 |
| visual | text_questions | 18 | 0.06 | 0.17 | 0.17 | 0.11 | 0.031 | 2548 | 1928 |
| visual | visual_questions | 18 | 0.89 | 1.00 | 1.00 | 0.94 | 0.028 | 2658 | 1928 |
| visual | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.023 | 2709 | 1928 |
| visual | visual_no_reference | 7 | 0.71 | 1.00 | 1.00 | 0.86 | 0.036 | 2579 | 1928 |
| hybrid | all | 36 | 0.56 | 0.61 | 0.64 | 0.62 | 0.029 | 3356 | 1928 |
| hybrid | text_questions | 18 | 0.17 | 0.22 | 0.28 | 0.26 | 0.030 | 3396 | 1928 |
| hybrid | visual_questions | 18 | 0.94 | 1.00 | 1.00 | 0.97 | 0.028 | 3317 | 1928 |
| hybrid | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.024 | 3399 | 1928 |
| hybrid | visual_no_reference | 7 | 0.86 | 1.00 | 1.00 | 0.93 | 0.035 | 3188 | 1928 |
| auto | all | 36 | 0.86 | 0.94 | 0.94 | 0.91 | 0.022 | 2262 | 1018 |
| auto | text_questions | 18 | 0.78 | 0.89 | 0.89 | 0.84 | 0.014 | 1487 | 107 |
| auto | visual_questions | 18 | 0.94 | 1.00 | 1.00 | 0.97 | 0.030 | 3036 | 1928 |
| auto | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.026 | 2940 | 1928 |
| auto | visual_no_reference | 7 | 0.86 | 1.00 | 1.00 | 0.93 | 0.036 | 3188 | 1928 |

**Router accuracy:** 0.97

| Question type | → text | → visual | → hybrid |
|---|---|---|---|
| text | 17 | 0 | 1 |
| visual | 0 | 8 | 10 |

## Answer quality

Model `qwen2.5vl:3b`: keyword accuracy 0.957 on 23 questions, mean generation time 77.6 s, mean prompt tokens (reported by Ollama) None.

Build times (s): ingest_s=3.4, text_index_s=0.0, visual_index_s=0.0
