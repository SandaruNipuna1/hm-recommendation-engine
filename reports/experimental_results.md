# Experimental Results — H&M Personalized Fashion Recommendation Engine

**Execution date:** 22 December 2026. Notebooks 06–13 completed successfully on the local H&M CSV files and DuckDB database. Raw data, database, executed notebooks and customer-level artifacts remain local and are not committed to GitHub.

## Experimental setup

| Split | Dates | Transactions |
|---|---|---:|
| Training | 2018-09-20 – 2020-07-31 | 29,752,863 |
| Validation | 2020-08-01 – 2020-08-31 | 1,237,192 |
| Final test | 2020-09-01 – 2020-09-22 | 798,269 |

The computationally intensive recommenders used a deterministic 50,000-customer sample and a shared training catalogue of 69,314 articles. Ranking metrics are warm-start metrics: only customer/article interactions represented by the sampled training catalogue are included. Cold-start prevalence is reported separately.

## Models

- M0: Popularity baseline
- M1: Implicit ALS collaborative filtering
- M2: Item-item cosine collaborative filtering
- M3: TF-IDF content-based recommendation
- M4: Weighted rank-fusion hybrid of M0–M3
- M5: M4 plus age-group and club-membership segment popularity

M4 uses rank gains, not raw component scores. All hybrid weights were selected on August validation and frozen before September testing.

## Validation results at K=12

| Model | Precision@12 | Recall@12 | MAP@12 | NDCG@12 | Catalogue coverage |
|---|---:|---:|---:|---:|---:|
| M0 — Popularity | 0.002971 | 0.010028 | 0.003235 | 0.006794 | 0.0274% |
| M1 — ALS | 0.003524 | 0.012995 | 0.004719 | 0.009015 | 4.8244% |
| M2 — Item-item CF | 0.000440 | 0.001822 | 0.000614 | 0.001182 | 31.0183% |
| M3 — Content-based | 0.002079 | 0.008037 | 0.002651 | 0.005153 | 28.2007% |
| M4 — Weighted hybrid | 0.003565 | 0.013064 | **0.004825** | 0.009214 | 11.7812% |
| M5 — Customer-aware hybrid | **0.003872** | **0.014274** | 0.004719 | **0.009438** | 9.1453% |

M5 was selected by validation NDCG@12. M4 had the highest validation MAP@12.

## Selected hybrid weights and ablation

M4 weights: M0 = 0.25, M1 = 0.50, M2 = 0.00, M3 = 0.25.

M5 used 0.60 M4 rank-fusion contribution and 0.40 customer-segment popularity contribution (age group + club membership).

| M4 ablation configuration | NDCG@12 |
|---|---:|
| Full M4 | 0.009214 |
| Without M2 | 0.009214 |
| Without M3 | 0.009106 |
| Without M0 | 0.008982 |
| Without M1 | 0.007064 |

Removing M1 caused the largest reduction. “Without M2” is identical to full M4 because M2 already has zero selected weight.

## Customer-aware hybrid

M5 improved validation NDCG@12 over M4 by 0.000224. A paired bootstrap over 8,135 customers produced a 95% interval of [-0.000225, 0.000686]. This interval includes zero. The bootstrap is exploratory because the same validation period was used to tune M5.

Activity-segment results were mixed:
- 1–5 purchases: M5 NDCG@12 0.013167 vs M4 0.014213.
- 6–20 purchases: M5 0.011209 vs M4 0.010598.
- 21–50 purchases: M5 0.009777 vs M4 0.009519.
- 51+ purchases: M5 0.006789 vs M4 0.006523.

## Final September 2020 test results at K=12

| Model | Precision@12 | Recall@12 | MAP@12 | NDCG@12 | Catalogue coverage |
|---|---:|---:|---:|---:|---:|
| M0 — Popularity | 0.002176 | 0.010932 | 0.004023 | 0.006952 | 0.0274% |
| M1 — ALS | 0.003108 | **0.016942** | **0.005584** | 0.009842 | 4.2791% |
| M2 — Item-item CF | 0.000207 | 0.001302 | 0.000363 | 0.000698 | 24.3255% |
| M3 — Content-based | 0.001261 | 0.006595 | 0.002003 | 0.003670 | 21.6623% |
| M4 — Weighted hybrid | **0.003160** | 0.016776 | 0.005576 | **0.009859** | 8.8424% |
| M5 — Customer-aware hybrid | 0.002538 | 0.013620 | 0.004441 | 0.007901 | 6.5427% |

M5 remained the validation-selected model under the pre-specified selection protocol. It did not retain its validation advantage on test. M4 had the highest test NDCG@12 and Precision@12, while M1 had the highest Recall@12 and MAP@12. M4's NDCG@12 exceeded M1's by only 0.000017; no test-set significance test was performed, so they should be treated as very close.

## Cold-start prevalence

| Period | Customers | Cold-start customers | Rate | Articles | Cold-start articles | Rate |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 254,163 | 22,974 | 9.04% | 30,162 | 3,436 | 11.39% |
| Final test | 189,510 | 19,810 | 10.45% | 26,252 | 5,811 | 22.14% |

These are descriptive rates. Warm-start ranking metrics do not evaluate unseen customers or articles.

## Coverage and diversity

M2 and M3 had the highest catalogue coverage, but substantially lower relevance. M2 had the highest metadata intra-list diversity (0.8703 validation; 0.8684 test) while its NDCG@12 was only 0.001182 validation and 0.000698 test. The diversity measure is a project-specific average pairwise categorical dissimilarity across product type, product group, colour group and department, calculated on up to 500 customers.

## Findings against the research questions

- **RQ1 / H1:** Partly supported. ALS outperformed popularity, but item-item CF did not.
- **RQ2 / H2:** Partial evidence. M3 alone was weaker than ALS; removing M3 from M4 slightly reduced validation NDCG, but its additional test contribution was small.
- **RQ3 / H3:** M4 improved validation NDCG over individual components and achieved the highest test NDCG by a very small margin. M5's validation lead did not generalize.
- **RQ4 / H4:** Not established. M5's bootstrap interval included zero and its final-test NDCG was lower than M4 and M1.
- **RQ5:** Cold-start prevalence is substantial, especially for articles. This project reports prevalence but has not established cold-start ranking effectiveness.
- **RQ6 / H5:** Mixed. M4 improved coverage over ALS while retaining relevance; M2/M3 achieved wider coverage at much lower ranking quality.

## Conclusion and limitations

Within this sampled-catalogue offline experiment, ALS was a strong individual method and M4 provided the most balanced hybrid result. M4 recorded the highest final-test NDCG@12 (0.009859), narrowly ahead of ALS (0.009842). M5 achieved the best validation NDCG@12 but did not maintain that result on the final test. Customer-segment personalization should therefore be described as exploratory, not as a proven improvement.

Limitations include the 50,000-customer sample, warm-start candidate filtering, tuning on a single validation month, exploratory same-validation bootstrap, offline historical evaluation, and the absence of an online A/B test or full fairness/privacy audit. The Streamlit application still requires a local smoke test. Do not tune against the September test outcomes.

## Reproducibility

Run from the repository root with the local dataset and DuckDB database:

```bash
.venv/bin/python scripts/run_recommendation_pipeline.py
.venv/bin/python scripts/summarize_results.py
```

The aggregate metrics above were transcribed from the completed local execution summary on 22 December 2026. Raw data, DuckDB storage, executed notebooks and customer-level artifacts remain local and excluded from GitHub.
