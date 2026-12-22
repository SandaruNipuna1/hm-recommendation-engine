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

### 2.1 Collaborative filtering

Collaborative filtering uses patterns in user-item interactions to infer which items may be relevant to a user. Neighbourhood-based item-item methods compute similarities between items from the interaction histories of users and recommend items related to those a customer has previously interacted with. Sarwar et al. (2001) describe item-based collaborative filtering and compare similarity-based recommendation approaches. This provides the conceptual basis for M2, which uses cosine similarity between article interaction vectors.

Latent-factor models represent users and items in a lower-dimensional space and use their learned factors to estimate preference. Koren, Bell and Volinsky (2009) review matrix factorization techniques for recommender systems. For implicit feedback, such as purchases rather than explicit ratings, Hu, Koren and Volinsky (2008) describe a confidence-weighted factorization approach that distinguishes observed positive interactions from missing interactions. These methods motivate M1 (Implicit ALS).

### 2.2 Content-based recommendation

Content-based recommendation represents items using their attributes and builds a user profile from attributes of items the user has previously preferred. Lops, de Gemmis and Semeraro (2011) review content-based recommendation architectures, item representations, user profiles and their advantages and limitations. In this project, M3 uses article names, product types, groups, colours, departments and textual descriptions to construct TF-IDF vectors; cosine similarity is used to identify related articles.

### 2.3 Hybrid recommendation

Hybrid recommenders combine two or more recommendation strategies in an effort to use complementary signals and reduce weaknesses of individual approaches. Burke (2002) surveys hybrid recommender designs and experiments. M4 follows a rank-fusion approach because the component systems produce scores on different scales. M5 adds a segment-level popularity signal derived from customer attributes.

### 2.4 Evaluation

Herlocker et al. (2004) discuss the design choices involved in evaluating collaborative filtering recommenders, including user tasks, datasets, prediction-quality measures and evaluation beyond accuracy. This project therefore reports multiple ranking measures together with catalogue coverage, metadata-based intra-list diversity and cold-start prevalence. These offline measures describe different system properties and should not be interpreted as direct evidence of user satisfaction or online business impact.

The H&M Group Kaggle competition describes the source data as customer purchase histories and article/customer metadata for predicting customers' next purchases. The temporal split used in this project is a project-defined monthly validation/test design rather than the original competition's next-seven-day submission task (H&M Group, 2022).

## 3. Dataset and exploratory analysis

The dataset includes `transactions_train.csv`, `articles.csv` and `customers.csv`. The transaction table contains 31,788,324 records from 20 September 2018 to 22 September 2020. The chronological split contains 29,752,863 training transactions, 1,237,192 validation transactions and 798,269 final test transactions.

### 3.1 Customer characteristics and activity

The exploratory analysis found 1,356,119 known age values, with a mean age of 36.39 years and median age of 32. Missing age values represented 1.16% of customer records. The largest customer segment was aged 20–29 (524,688 customers). In the customer activity analysis, approximately 36.95% of customers recorded 1–5 transactions, 34.79% recorded 6–20, 22.24% recorded 21–100 and 3.79% recorded more than 100 transactions.

The training-period age-based purchasing analysis found that customers aged 25–34 had the highest average activity (28.39 transactions and 24.28 unique articles). These are descriptive associations and do not establish that age causes purchasing behaviour.

### 3.2 Article catalogue and metadata quality

The article catalogue contained 105,542 articles, 131 product types and 19 product groups. Trousers were the largest product type (11,169 articles), while Garment Upper body was the largest product group (42,741 articles). Product descriptions had 416 missing values (0.39%), giving 99.61% description coverage. The average description length was approximately 142 characters and the median was 132 characters. Black was the most common perceived colour, followed by blue and white.

The exploratory analysis found that product descriptions contained terms relating to materials and garment structure, including cotton, fabric, sleeves, waist, front and back. These attributes informed the M3 TF-IDF feature construction. Product descriptions with missing values were retained and treated as empty strings during text preprocessing.

### 3.3 Temporal purchasing patterns

The dataset covered 25 monthly periods. Average monthly transaction volume was approximately 1.27 million, with the highest monthly volume in June 2019 (approximately 1.91 million). The first and last months were incomplete because they coincide with the dataset's observation boundaries. The observed changes in transaction activity supported using chronological rather than random data splitting.

The high-dimensional recommendation experiments then used a deterministic sample of 50,000 training customers and their 69,314-article candidate catalogue.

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

Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*, 331–370. https://doi.org/10.1023/A:1021240730564

Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). Evaluating collaborative filtering recommender systems. *ACM Transactions on Information Systems, 22*(1), 5–53. https://doi.org/10.1145/963770.963772

H&M Group. (2022). *H&M Personalized Fashion Recommendations* [Kaggle competition and dataset]. Kaggle. https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations

Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In *Proceedings of the 2008 IEEE International Conference on Data Mining* (pp. 263–272). IEEE. https://doi.org/10.1109/ICDM.2008.22

Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263

Lops, P., de Gemmis, M., & Semeraro, G. (2011). Content-based recommender systems: State of the art and trends. In F. Ricci, L. Rokach, B. Shapira, & P. B. Kantor (Eds.), *Recommender Systems Handbook* (pp. 73–105). Springer. https://doi.org/10.1007/978-0-387-85820-3_3

Sarwar, B., Karypis, G., Konstan, J. A., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. In *Proceedings of the 10th International Conference on World Wide Web* (pp. 285–295). ACM. https://doi.org/10.1145/371920.372071

## Appendix

- Environment and package versions
- Notebook execution details
- Additional plots and metric tables
- Git commit history
- Instructions for reproducing the results
