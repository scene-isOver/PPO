# PPO-CIS two-stage cascade — results

Stage 1 (throughput): `tiny_bert`, `distil_roberta`. Stage 2 (accuracy): `bert`, `roberta_plain`, `tke_bert`.

## Classifiers

| Classifier | Stage | Acc | F1 | Latency (ms) | Throughput |
|---|---:|---:|---:|---:|---:|
| tiny_bert | 1 | 0.7869 | 0.7512 | 0.22 | 4622.3 |
| distil_roberta | 1 | 0.7995 | 0.7699 | 0.08 | 12865.3 |
| bert | 2 | 0.8177 | 0.7876 | 0.95 | 1057.7 |
| roberta_plain | 2 | 0.8192 | 0.7898 | 1.01 | 986.0 |
| tke_bert | 2 | 0.8171 | 0.7865 | 0.99 | 1010.8 |

## Test-set comparison

| Method | Acc | Prec | Rec | F1 | Calls | Latency (ms) | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny_bert | 0.7867 | 0.6945 | 0.8176 | 0.7511 | 1.00 | 0.22 | 4622.3 |
| distil_roberta | 0.7995 | 0.7017 | 0.8528 | 0.7699 | 1.00 | 0.08 | 12865.3 |
| bert | 0.8175 | 0.7268 | 0.8591 | 0.7874 | 1.00 | 0.95 | 1057.7 |
| roberta_plain | 0.8192 | 0.7280 | 0.8629 | 0.7898 | 1.00 | 1.01 | 986.0 |
| tke_bert | 0.8171 | 0.7273 | 0.8562 | 0.7865 | 1.00 | 0.99 | 1010.8 |
| static_sequential | 0.8171 | 0.7273 | 0.8562 | 0.7865 | 5.00 | 3.24 | 308.3 |
| static_cascade | 0.8190 | 0.7501 | 0.8098 | 0.7788 | 1.61 | 0.71 | 1413.3 |
| majority_vote | 0.8202 | 0.7286 | 0.8653 | 0.7911 | 5.00 | 3.24 | 308.3 |
| soft_vote | 0.8192 | 0.7284 | 0.8620 | 0.7896 | 5.00 | 3.24 | 308.3 |
| PPO-CIS | 0.8245 | 0.7478 | 0.8359 | 0.7894 | 1.60 | 0.64 | 1572.2 |
