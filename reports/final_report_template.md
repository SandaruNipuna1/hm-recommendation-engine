# H&M Personalized Fashion Recommendation Engine — Final Report

> **Execution status:** Notebooks 06–13 completed successfully on the local dataset on 22 December 2026. The measured aggregate findings are documented below and in [experimental_results.md](experimental_results.md). The related-work section and formal references still require completion.

## Abstract

This study compared six recommendation approaches (M0–M5) using the H&M Personalized Fashion Recommendations dataset and a chronological training/validation/test split. The computationally intensive experiments used a deterministic 50,000-customer training sample and a 69,314-article candidate catalogue. M5 achieved the highest validation NDCG@12 (0.009438), but did not retain its validation advantage on the final September test. M4 recorded the highest final-test NDCG@12 (0.009859), narrowly ahead of ALS (0.009842), while ALS achieved the highest final-test Recall@12 and MAP@12. The evidence supports a measured hybrid benefit but does not establish a robust gain from demographic-segment personalization.

## 1. Introduction

Fashion catalogues contain many products and customers with diverse purchase histories. Recommendation methods can use customer-item interactions, product metadata or customer attributes to rank potentially relevant products. This project implements and compares popularity-based, collaborative, content-based and hybrid approaches, evaluates them chronologically, and presents the resulting recommendations in a local Streamlit application.

### 1.1 Research objective

Investigate whether combining collaborative filtering, product metadata and customer attributes improves personalized fashion product recommendations compared with individual recommendation approaches.

### 1.2 Research questions

- RQ1: Does collaborative filtering outperform popularity-based recommendations?\n- RQ2: Does product metadata improve recommendation quality?\n- RQ3: Does a hybrid model outperform individual recommendation methods?\n- RQ4: Do customer attributes provide additional recommendation value?\n- RQ5: How do models perform under cold-start conditions?\n- RQ6: Does hybrid recommendation improve catalogue coverage?

## 2. Related work

[Discuss popularity-based recommendation, collaborative filtering, content-based filtering, hybrid recommenders and cold-start strategies. Cite the literature used.]

## 3. Dataset and exploratory analysis

The dataset includes transactions_train.csv, articles.csv and customers.csv. The transaction table contains 31,788,324 records from 20 September 2018 to 22 September 2020. The chronological split contains 29,752,863 training transactions, 1,237,192 validation transactions and 798,269 final test transactions. The high-dimensional recommendation experiments use a deterministic sample of 50,000 training customers and their 69,314-article candidate catalogue. Further EDA and metadata-quality findings should be drawn from notebooks 01–05.

## 4. Methodology

### 4.1 Temporal data split

- Training: 20 September 2018 – 31 July 2020
- Validation: 1–31 August 2020
- Test: 1–22 September 2020

### 4.2 Recommendation models

- M0: popularity ranking using training-period purchase counts.\n- M1: implicit ALS collaborative filtering.\n- M2: item-item cosine collaborative filtering.\n- M3: TF-IDF content-based recommendation using article metadata.\n- M4: weighted rank fusion of M0–M3.\n- M5: M4 blended with segment-level popularity based on age group and club-membership status.

### 4.3 Evaluation metrics

Precision@K measures the fraction of returned top-K items that were relevant; Recall@K measures the fraction of relevant items retrieved; MAP@K summarizes precision at relevant ranks; NDCG@K discounts relevant items appearing lower in the ranking. Catalogue coverage is the share of the candidate catalogue appearing in recommendations. Intra-list diversity is a project-specific average pairwise categorical dissimilarity over product type, product group, colour group and department, evaluated on up to 500 customers. Metrics were calculated at K = 5, 10 and 12.

### 4.4 Experimental safeguards

A deterministic DuckDB hash ordering selected 50,000 training customers. Their 69,314-article training catalogue was used as the common candidate set across M0–M5. Warm-start ranking evaluation excluded interactions involving unseen candidate articles; cold-start prevalence was summarized separately. August 2020 was used for model/weight selection. The September test period was only opened in notebook 13, after validation weights had been loaded.

## 5. Implementation

DuckDB stores the training, validation and test tables plus article and customer metadata. Python notebooks implement M0–M5 and generate local recommendation and evaluation artifacts. Notebook 08 uses a batched sparse cosine implementation to bound the item-item similarity storage. The Streamlit interface reads local recommendation files and the fitted M3 content model to present customer recommendations, similar products and model performance. The sequential runner executed notebooks 06–13 successfully on 22 December 2026.

## 6. Results

### 6.1 Component model comparison

[Insert results from all_model_validation_summary.csv.]

### 6.2 Hybrid weight optimization

[Report the selected M4 weights from m4_selected_weights.json and the M5 segment weight from m5_selected_weights.json.]

### 6.3 Customer-aware recommendation

M5 increased validation NDCG@12 over M4 by 0.000224. A paired bootstrap over 8,135 customers produced a 95% interval of [-0.000225, 0.000686], which includes zero. This is exploratory because the same validation set was used to tune the segment weight. M5 did not maintain its validation lead on final test (NDCG@12 0.007901 vs M4 0.009859).

### 6.4 Cold-start analysis

Validation included 22,974 cold-start customers (9.04% of 254,163) and 3,436 cold-start articles (11.39% of 30,162). Final test included 19,810 cold-start customers (10.45% of 189,510) and 5,811 cold-start articles (22.14% of 26,252). The warm-start ranking metrics do not evaluate recommendations for those unseen entities.

### 6.5 Ablation and customer activity segments

[Insert the M4 ablation and activity-segment findings.]

### 6.6 Final temporal test

[Insert the final comparison from final_test_model_comparison.csv. State which model was selected on validation and report its untouched September test result.]

## 7. Discussion

ALS outperformed popularity, while M2 did not. M3 alone was weaker than ALS; removing M3 from M4 slightly reduced validation NDCG, but its incremental final-test contribution was small. M4 outperformed individual components on validation NDCG and achieved the best final-test NDCG by a very small margin. M5's validation advantage did not generalize, and its paired bootstrap interval included zero. M2 and M3 had high coverage and metadata diversity but low ranking relevance. M4 offered a more balanced relevance/coverage trade-off. Cold-start article prevalence rose to 22.14% in the final test period, but this experiment measured prevalence rather than cold-start ranking quality.

## 8. Limitations

The experiments use a 50,000-customer sample and a restricted candidate catalogue. Warm-start metrics exclude interactions with unseen articles. One validation month was used for model and weight selection, and the M5 bootstrap is exploratory because it uses that same tuned validation cohort. The evaluation is offline and historical, with no online A/B test, user study, comprehensive fairness/privacy audit or production monitoring. The Streamlit app still requires a local smoke test.

## 9. Conclusion and future work

Within this sampled-catalogue offline experiment, ALS was a strong individual model and M4 provided the most balanced hybrid result. M4 recorded the highest final-test NDCG@12 (0.009859), narrowly ahead of ALS (0.009842). M5 achieved the best validation NDCG@12 but did not maintain that result on the final test, so age-group and membership segmentation should be described as exploratory rather than a proven improvement. Future work should evaluate cold-start ranking explicitly, test additional temporal windows, examine weight sensitivity and conduct user-facing or online evaluation.

## References

[Insert academic and dataset references using the required citation style.]

## Appendix

- Environment and package versions
- Notebook execution details
- Additional plots and metric tables
- Git commit history
- Instructions for reproducing the results
