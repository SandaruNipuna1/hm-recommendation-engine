# Model Card — H&M Personalized Fashion Recommendation Engine

## Model purpose

This project compares six recommendation approaches for a fashion retail catalogue:

- M0: Popularity-based recommendations
- M1: Implicit ALS collaborative filtering
- M2: Item-item collaborative filtering
- M3: TF-IDF content-based recommendations
- M4: Weighted rank-fusion hybrid
- M5: Customer-aware hybrid using age-group and club-membership segments

The intended purpose is academic experimentation and demonstration of recommendation methods. These models are not production-certified and should not be used for consequential decisions about individuals.

## Data

The project uses the H&M Personalized Fashion Recommendations dataset from Kaggle:
- Transaction history
- Article/product metadata
- Customer attributes

The dataset is not stored in this repository. The intensive recommendation experiments use a deterministic 50,000-customer sample from the training period and a candidate catalogue restricted to articles purchased by that sampled group.

The M5 model uses broad age groups and club membership status. Fashion-news preference is displayed in the application when available but is not currently used in the M5 segment definition.

## Training and evaluation

| Period | Use |
|---|---|
| 2018-09-20 to 2020-07-31 | Model fitting and feature construction |
| 2020-08-01 to 2020-08-31 | Validation, model comparison and weight selection |
| 2020-09-01 to 2020-09-22 | Final temporal test |

Ranking metrics include Precision@K, Recall@K, MAP@K and NDCG@K for K = 5, 10 and 12. Catalogue coverage and metadata-based intra-list diversity are also reported. Customer/article cold-start rates are reported separately from warm-start ranking metrics.

M4 uses weighted rank fusion because raw score scales differ between the component recommenders. M5 adds segment-level popularity estimated from training-period purchases. Both sets of weights are selected using validation data and then frozen before the final test.

## Measured results

The local execution of notebooks 06–13 completed successfully on 22 December 2026.

At K=12:
- M5 was selected on validation with NDCG@12 = 0.009438.
- M4 achieved validation NDCG@12 = 0.009214 and validation MAP@12 = 0.004825.
- The M5-minus-M4 paired validation bootstrap difference was 0.000224, with 95% interval [-0.000225, 0.000686]. The interval includes zero and is exploratory because the same validation period was used for M5 tuning.
- On final test, M4 achieved NDCG@12 = 0.009859 and M1 achieved 0.009842. The difference was very small; M1 had the highest test Recall@12 (0.016942) and MAP@12 (0.005584).
- M5 achieved final-test NDCG@12 = 0.007901, below M4 and M1. Its validation advantage did not generalize.

M2 and M3 achieved higher catalogue coverage than the other methods but substantially lower ranking relevance. See [experimental_results.md](experimental_results.md) for full aggregate tables and interpretation.

## Intended use and limitations

- Academic investigation of recommender-system design.
- Demonstration of customer-level article recommendations and similar-product search.
- Comparison of popularity, collaborative, content and hybrid approaches.

The models have important limitations:

- Historical purchases can reinforce popularity and exposure biases.
- Collaborative filtering is limited for new customers and articles.
- Product metadata may be incomplete, generic or insufficient to capture fit, style compatibility or purchase intent.
- Demographic segments are coarse and can encode historical patterns that do not generalize to individuals.
- The project does not currently provide a comprehensive fairness, privacy, security or online A/B-test assessment.
- Validation performance may not represent other periods, regions, customer populations or catalogue changes.
- The application is a local research demonstration, not a production service with authentication, access controls, monitoring or service-level guarantees.

## Data handling

Raw Kaggle CSV files, processed DuckDB data, recommendation artifacts and fitted model binaries are excluded from Git. Do not upload customer-level source data or personal data to the repository. Follow the dataset provider's terms for access, storage and reuse.

## Maintenance

Re-run the complete chronological workflow when changing feature engineering, recommendation algorithms or model weights. Keep the final test period reserved for a single final assessment; do not use test results to tune the same model configuration.
