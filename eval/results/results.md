# ADAPT-RAG retrieval evaluation

| Strategy | Subset | n | Hit@1 | Hit@3 | Hit@5 | MRR | Latency (s) |
|---|---|---|---|---|---|---|---|
| text | all | 36 | 0.47 | 0.72 | 0.75 | 0.61 | 0.011 |
| text | text_questions | 18 | 0.78 | 0.94 | 0.94 | 0.86 | 0.011 |
| text | visual_questions | 18 | 0.17 | 0.50 | 0.56 | 0.35 | 0.011 |
| text | visual_with_reference | 11 | 0.00 | 0.27 | 0.36 | 0.17 | 0.011 |
| text | visual_no_reference | 7 | 0.43 | 0.86 | 0.86 | 0.64 | 0.011 |
| clip | all | 36 | 0.14 | 0.22 | 0.25 | 0.20 | 0.024 |
| clip | text_questions | 18 | 0.06 | 0.11 | 0.11 | 0.09 | 0.024 |
| clip | visual_questions | 18 | 0.22 | 0.33 | 0.39 | 0.32 | 0.024 |
| clip | visual_with_reference | 11 | 0.18 | 0.27 | 0.27 | 0.26 | 0.023 |
| clip | visual_no_reference | 7 | 0.29 | 0.43 | 0.57 | 0.41 | 0.026 |
| visual | all | 36 | 0.47 | 0.58 | 0.58 | 0.53 | 0.026 |
| visual | text_questions | 18 | 0.06 | 0.17 | 0.17 | 0.11 | 0.026 |
| visual | visual_questions | 18 | 0.89 | 1.00 | 1.00 | 0.94 | 0.025 |
| visual | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.025 |
| visual | visual_no_reference | 7 | 0.71 | 1.00 | 1.00 | 0.86 | 0.026 |
| hybrid | all | 36 | 0.56 | 0.61 | 0.64 | 0.62 | 0.026 |
| hybrid | text_questions | 18 | 0.17 | 0.22 | 0.28 | 0.26 | 0.026 |
| hybrid | visual_questions | 18 | 0.94 | 1.00 | 1.00 | 0.97 | 0.026 |
| hybrid | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.025 |
| hybrid | visual_no_reference | 7 | 0.86 | 1.00 | 1.00 | 0.93 | 0.027 |
| auto | all | 36 | 0.86 | 0.94 | 0.94 | 0.91 | 0.019 |
| auto | text_questions | 18 | 0.78 | 0.89 | 0.89 | 0.84 | 0.012 |
| auto | visual_questions | 18 | 0.94 | 1.00 | 1.00 | 0.97 | 0.025 |
| auto | visual_with_reference | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 0.024 |
| auto | visual_no_reference | 7 | 0.86 | 1.00 | 1.00 | 0.93 | 0.028 |

**Router accuracy:** 0.97

| Question type | → text | → visual | → hybrid |
|---|---|---|---|
| text | 17 | 0 | 1 |
| visual | 0 | 8 | 10 |

## Answer quality

Model `qwen2.5vl:3b`: keyword accuracy 0.957 on 23 questions, mean generation time 77.6 s.

Build times (s): ingest_s=0.0, text_index_s=0.1, visual_index_s=0.0
