from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import duckdb
except ImportError:  # pragma: no cover - requirements install DuckDB
    duckdb = None

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "processed" / "hm_recommendations.duckdb"
ARTIFACT_DIR = ROOT / "data" / "processed" / "recommendation_artifacts"
CONTENT_MODEL_PATH = ROOT / "models" / "m3_content_model.joblib"

MODEL_LABELS = {
    "m0": "M0 — Popularity",
    "m1": "M1 — Implicit ALS",
    "m2": "M2 — Item-item CF",
    "m3": "M3 — Content-based",
    "m4": "M4 — Weighted hybrid",
    "m5": "M5 — Customer-aware hybrid",
}

ARTICLE_COLUMNS = [
    "article_id", "prod_name", "product_type_name", "product_group_name",
    "colour_group_name", "perceived_colour_master_name",
    "department_name", "section_name", "garment_group_name", "detail_desc"
]


@st.cache_data(show_spinner=False)
def load_articles() -> pd.DataFrame:
    # Prefer the source CSV so the app does not depend on the working-directory
    # used when DuckDB views over relative CSV paths were originally created.
    path = RAW_DIR / "articles.csv"
    if path.is_file():
        frame = pd.read_csv(path, dtype={"article_id": "string"})
    elif DB_PATH.exists() and duckdb is not None:
        connection = duckdb.connect(str(DB_PATH), read_only=True)
        try:
            frame = connection.execute("SELECT * FROM articles").df()
        finally:
            connection.close()
    else:
        return pd.DataFrame(columns=ARTICLE_COLUMNS)

    frame["article_id"] = frame["article_id"].astype(str)
    keep = [column for column in ARTICLE_COLUMNS if column in frame.columns]
    return frame[keep].drop_duplicates("article_id")


@st.cache_data(show_spinner=False)
def load_customers() -> pd.DataFrame:
    # As above, prefer the CSV to avoid relative-path resolution issues in
    # DuckDB views; the database remains a fallback for materialized tables.
    path = RAW_DIR / "customers.csv"
    if path.is_file():
        frame = pd.read_csv(path, dtype={"customer_id": "string"})
    elif DB_PATH.exists() and duckdb is not None:
        connection = duckdb.connect(str(DB_PATH), read_only=True)
        try:
            frame = connection.execute("SELECT * FROM customers").df()
        finally:
            connection.close()
    else:
        return pd.DataFrame()

    if "customer_id" in frame.columns:
        frame["customer_id"] = frame["customer_id"].astype(str)
    return frame.drop_duplicates("customer_id") if "customer_id" in frame else frame


@st.cache_data(show_spinner=False)
def load_recommendations(model_code: str) -> pd.DataFrame:
    path = ARTIFACT_DIR / f"{model_code}_validation_recommendations.csv"
    if not path.exists():
        return pd.DataFrame(columns=["customer_id", "rank", "article_id"])
    frame = pd.read_csv(
        path,
        dtype={"customer_id": "string", "article_id": "string"}
    )
    frame["customer_id"] = frame["customer_id"].astype(str)
    frame["article_id"] = frame["article_id"].astype(str)
    frame["rank"] = pd.to_numeric(frame["rank"], errors="coerce")
    return frame.dropna(subset=["customer_id", "article_id", "rank"])


@st.cache_data(show_spinner=False)
def load_validation_metrics() -> pd.DataFrame:
    path = ARTIFACT_DIR / "all_model_validation_summary.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_test_metrics() -> pd.DataFrame:
    path = ARTIFACT_DIR / "final_test_model_comparison.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_cold_start_summary(final_test: bool = False) -> pd.DataFrame:
    filename = (
        "final_test_cold_start_summary.csv"
        if final_test else "validation_cold_start_summary.csv"
    )
    path = ARTIFACT_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_resource(show_spinner=False)
def load_content_model() -> dict[str, Any] | None:
    if not CONTENT_MODEL_PATH.exists():
        return None
    try:
        import joblib
        model = joblib.load(CONTENT_MODEL_PATH)
        required = {"article_tfidf", "article_ids", "article_to_idx"}
        if not required.issubset(model):
            return None
        return model
    except Exception as exc:  # show a useful message in the UI
        st.warning(f"The saved content model could not be loaded: {exc}")
        return None


def render_customer_recommendations(
    articles: pd.DataFrame,
    customers: pd.DataFrame
) -> None:
    st.subheader("Personalized recommendations")
    model_code = st.selectbox(
        "Recommendation model",
        options=list(MODEL_LABELS),
        format_func=lambda code: MODEL_LABELS[code],
        key="recommendation_model"
    )
    recommendations = load_recommendations(model_code)
    if recommendations.empty:
        st.info(
            f"No {MODEL_LABELS[model_code]} recommendations were found. "
            "Run the corresponding recommendation notebooks to create local artifacts."
        )
        return

    available_customers = sorted(recommendations["customer_id"].unique())
    sample_options = available_customers[:8]
    sample_customer = st.selectbox(
        "Quick sample customer",
        options=[""] + sample_options,
        format_func=lambda value: "Choose a sample" if value == "" else value,
        key="sample_customer"
    )
    typed_customer = st.text_input(
        "Or enter a customer ID",
        placeholder="Paste a customer ID from the dataset",
        key="typed_customer"
    ).strip()
    selected_customer = typed_customer or sample_customer

    top_k = st.slider("Number of recommendations", 5, 12, 12)
    if not selected_customer:
        st.caption("Choose a sample customer or enter a customer ID to view recommendations.")
        return

    customer_rows = recommendations[
        recommendations["customer_id"] == selected_customer
    ].sort_values("rank").head(top_k)
    if customer_rows.empty:
        st.warning("This customer does not have saved recommendations for the selected model.")
        return

    profile = customers[
        customers["customer_id"].astype(str) == selected_customer
    ] if not customers.empty and "customer_id" in customers.columns else pd.DataFrame()

    if not profile.empty:
        preferred_fields = [
            column for column in [
                "age", "club_member_status", "fashion_news_frequency"
            ] if column in profile.columns
        ]
        if preferred_fields:
            st.markdown("**Customer attributes**")
            st.dataframe(profile[preferred_fields].head(1), hide_index=True)

    result = customer_rows.merge(articles, on="article_id", how="left")
    display_columns = [
        column for column in [
            "rank", "article_id", "prod_name", "product_type_name",
            "product_group_name", "colour_group_name", "department_name"
        ] if column in result.columns
    ]
    st.dataframe(
        result[display_columns],
        hide_index=True,
        use_container_width=True
    )
    st.download_button(
        "Download recommendations as CSV",
        data=result[display_columns].to_csv(index=False).encode("utf-8"),
        file_name=f"{model_code}_{selected_customer}_recommendations.csv",
        mime="text/csv"
    )


def render_similar_products(articles: pd.DataFrame) -> None:
    st.subheader("Find similar products")
    model = load_content_model()
    if model is None:
        st.info(
            "The fitted M3 model is not available yet. Run notebook "
            "09_content_based_recommendation.ipynb to create "
            "models/m3_content_model.joblib."
        )
        return

    article_id = st.text_input(
        "H&M article ID",
        placeholder="For example: 0762782002",
        key="similar_article_id"
    ).strip()
    if not article_id:
        st.caption("Enter an article ID from the H&M catalogue.")
        return

    article_to_idx = model["article_to_idx"]
    article_tfidf = model["article_tfidf"]
    article_ids = model["article_ids"]
    if article_id not in article_to_idx:
        st.warning("That article is not in the fitted training catalogue.")
        return

    if st.button("Find similar products", type="primary"):
        item_idx = int(article_to_idx[article_id])
        similarities = (
            article_tfidf @ article_tfidf[item_idx].T
        ).toarray().ravel()
        similarities[item_idx] = -np.inf
        count = min(10, int(np.isfinite(similarities).sum()))
        nearest = np.argpartition(similarities, -count)[-count:]
        nearest = nearest[np.argsort(similarities[nearest])[::-1]]

        similar = pd.DataFrame({
            "article_id": [str(article_ids[int(index)]) for index in nearest],
            "similarity": [float(similarities[int(index)]) for index in nearest]
        }).merge(articles, on="article_id", how="left")
        display_columns = [
            column for column in [
                "article_id", "similarity", "prod_name",
                "product_type_name", "product_group_name", "colour_group_name"
            ] if column in similar.columns
        ]
        st.dataframe(
            similar[display_columns],
            hide_index=True,
            use_container_width=True
        )


def render_model_performance() -> None:
    st.subheader("Model performance")
    validation = load_validation_metrics()
    testing = load_test_metrics()

    validation_tab, test_tab, cold_tab = st.tabs([
        "Validation (August 2020)",
        "Final test (September 2020)",
        "Cold-start analysis"
    ])
    with validation_tab:
        if validation.empty:
            st.info("Validation results are not available yet. Run notebooks 10–12.")
        else:
            st.dataframe(validation, hide_index=True, use_container_width=True)
            at_12 = validation[validation["K"] == 12].set_index("Model")
            if "NDCG@K" in at_12.columns:
                st.markdown("**NDCG@12 by model**")
                st.bar_chart(at_12[["NDCG@K"]])

    with test_tab:
        if testing.empty:
            st.info("Final test results are not available yet. Run notebook 13.")
        else:
            st.dataframe(testing, hide_index=True, use_container_width=True)
            at_12 = testing[testing["K"] == 12].set_index("Model")
            if "NDCG@K" in at_12.columns:
                st.markdown("**Final test NDCG@12**")
                st.bar_chart(at_12[["NDCG@K"]])
            selected_path = ARTIFACT_DIR / "final_selected_model.txt"
            if selected_path.exists():
                st.success(
                    "Model selected using validation data: "
                    + selected_path.read_text(encoding="utf-8").strip()
                )

    with cold_tab:
        validation_cold = load_cold_start_summary(False)
        test_cold = load_cold_start_summary(True)
        st.markdown("**Validation-period cold-start summary**")
        if validation_cold.empty:
            st.info("Run notebook 12 to create the validation cold-start summary.")
        else:
            st.dataframe(validation_cold, hide_index=True, use_container_width=True)
        st.markdown("**Final test-period cold-start summary**")
        if test_cold.empty:
            st.info("Run notebook 13 to create the final test cold-start summary.")
        else:
            st.dataframe(test_cold, hide_index=True, use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="H&M Fashion Recommender",
        page_icon="🛍️",
        layout="wide"
    )
    st.title("🛍️ H&M Personalized Fashion Recommendation Engine")
    st.markdown(
        "Explore personalized fashion recommendations, find similar articles "
        "and compare recommendation models."
    )

    articles = load_articles()
    customers = load_customers()
    if articles.empty:
        st.warning(
            "The H&M article catalogue is not available. Place articles.csv in "
            "data/raw or create the DuckDB database by running notebook 02."
        )

    recommendations_tab, similar_tab, performance_tab, about_tab = st.tabs([
        "Customer recommendations",
        "Similar products",
        "Model performance",
        "About the project"
    ])

    with recommendations_tab:
        render_customer_recommendations(articles, customers)

    with similar_tab:
        render_similar_products(articles)

    with performance_tab:
        render_model_performance()

    with about_tab:
        st.markdown(
            """
            **Research objective**

            Investigate whether combining collaborative filtering, product
            metadata and customer attributes improves fashion recommendations.

            **Models**

            - M0: Popularity-based baseline
            - M1: Implicit ALS collaborative filtering
            - M2: Item-item collaborative filtering
            - M3: TF-IDF content-based recommendation
            - M4: Weighted hybrid recommendation
            - M5: Customer-aware hybrid recommendation

            **Evaluation design**

            Models are trained on the historical training period, tuned on
            August 2020 validation data and finally evaluated on September
            2020 test data. The app displays the saved experiment outputs;
            it does not retrain models when a page is opened.

            **Data**

            The Kaggle dataset is not included in this repository. Download it
            separately and place the three CSV files in the data/raw folder.
            """
        )


if __name__ == "__main__":
    main()
