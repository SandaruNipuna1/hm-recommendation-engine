# H&M Personalized Fashion Recommendation Engine

## Research Methodology

### 1. Research Objective

To investigate whether a hybrid recommendation system combining collaborative filtering, product metadata and customer attributes improves personalized fashion product recommendations compared with individual recommendation approaches.

### 2. Dataset

H&M Personalized Fashion Recommendations (Kaggle).

- transactions_train.csv
- articles.csv
- customers.csv

Transaction records: 31,788,324

Temporal coverage: 2018-09-20 to 2020-09-22.

### 3. Research Questions

- RQ1: Does collaborative filtering outperform popularity-based recommendations?
- RQ2: Does product metadata improve recommendation quality?
- RQ3: Does a hybrid model outperform individual recommendation methods?
- RQ4: Do customer attributes provide additional recommendation value?
- RQ5: How do models perform under cold-start conditions?
- RQ6: Does hybrid recommendation improve catalogue coverage?

### 4. Research Hypotheses

- H1: Collaborative filtering outperforms popularity-based recommendations.
- H2: Product metadata improves recommendations, particularly for products with limited interactions.
- H3: Hybrid recommendations outperform individual collaborative and content-based models.
- H4: Customer attributes provide additional recommendation value.
- H5: Hybrid recommendations improve product coverage without substantially sacrificing relevance.

### 5. Temporal Data Split

Final temporal split used in the implemented experiments:

- Training: 2018-09-20 to 2020-07-31
- Validation: 2020-08-01 to 2020-08-31
- Testing: 2020-09-01 to 2020-09-22

The split is applied chronologically in DuckDB. The September period remains reserved for the final test notebook.

### 6. Recommendation Models

- M0: Popularity-based recommendation
- M1: Implicit ALS collaborative filtering
- M2: Item-item collaborative filtering
- M3: TF-IDF and cosine similarity content-based filtering
- M4: Weighted hybrid recommendation
- M5: Customer-aware hybrid recommendation

### 7. Evaluation Metrics

- Precision@K
- Recall@K
- MAP@K
- NDCG@K
- Catalogue coverage
- Intra-list diversity

Evaluate at K = 5, 10 and 12.

### 8. Research Experiments

- E1: Popularity baseline
- E2: Collaborative filtering comparison
- E3: Content-based recommendation
- E4: Hybrid model comparison
- E5: Customer feature integration
- E6: Hybrid weight optimization
- E7: Cold-start evaluation
- E8: Ablation studies
- E9: Customer activity segment analysis

### 9. Research Safeguards

- Prevent temporal data leakage.
- Fit preprocessing transformations using training data only.
- Tune hyperparameters using validation data.
- Reserve the test period for final evaluation.
- Avoid publishing competition data.
- Document experiments for reproducibility.

### 10. Planned Deployment

An interactive Streamlit application presenting personalized recommendations, similar products, customer insights and model evaluation results.

### 11. Implementation and evaluation protocol

The implementation uses a deterministic sample of 50,000 customers selected by DuckDB hash ordering for the computationally intensive recommender experiments. The candidate catalogue for M0–M5 is restricted to articles purchased by this sampled training cohort, so the component and hybrid systems share a consistent catalogue.

The component models export customer-level validation rankings to the local `data/processed/recommendation_artifacts/` directory:

- M0 popularity rankings (sampled-cohort popularity)
- M1 implicit ALS rankings
- M2 item-item collaborative-filtering rankings
- M3 TF-IDF content-based rankings

M4 combines the component rankings using weighted rank fusion. Raw scores from different algorithms are not directly added; each component contributes a discount based on its rank. A coarse grid of component weights is selected by August validation NDCG@12.

M5 adds a segment-level popularity signal using broad age groups and club membership. Segment popularity is estimated from training transactions only. Its contribution is selected on August validation data and frozen before final test evaluation.

The common validation evaluation reports ranking quality, catalogue coverage, metadata-based intra-list diversity, cold-start prevalence, an M4 ablation and recommendation quality across customer activity segments. The same categorical metadata fields are used to calculate intra-list diversity across all six models.

### 12. Final test safeguards

Notebook 13 is the sole notebook intended to access September 2020 test transactions. It refits M0–M3 on the original training period, applies the component and segment weights selected on validation, then evaluates all six approaches on warm-start test interactions. It also reports customer and article cold-start counts across the full test period.

The test results are not used to change model weights or select a different approach. If the final test reveals a weakness, it should be reported as a limitation or a future research direction rather than used to retune the model on the same test set.

### 13. Application

The Streamlit application reads the locally generated recommendation artifacts and the fitted M3 content model. It presents customer-level recommendations, similar-product lookup, model performance and cold-start summaries. It does not train models when the application starts.

### 14. Execution status

Notebook source code and the application are version-controlled, but validation and final test metrics remain pending until the workflow is executed against the local Kaggle dataset. Only generated outputs from the current notebooks should be reported as final experimental findings.
