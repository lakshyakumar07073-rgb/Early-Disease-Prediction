
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pathlib import Path


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Early Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "datasets" / "outputs" / "models"
OUTPUT_DIR = BASE_DIR / "datasets" / "outputs"

HEART_CSV = BASE_DIR / "heart_cleveland_upload.csv"
BREAST_CSV = BASE_DIR / "data.csv"


# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

div.stButton > button {
    width: 100%;
    border-radius: 8px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD DATASETS
# =====================================================

@st.cache_data
def load_datasets():

    if not HEART_CSV.exists():
        raise FileNotFoundError(
            f"Heart dataset not found: {HEART_CSV}"
        )

    if not BREAST_CSV.exists():
        raise FileNotFoundError(
            f"Breast cancer dataset not found: {BREAST_CSV}"
        )

    heart = pd.read_csv(HEART_CSV)
    breast = pd.read_csv(BREAST_CSV)

    if "condition" not in heart.columns:
        raise ValueError(
            "Heart dataset must contain condition column."
        )

    if "diagnosis" not in breast.columns:
        raise ValueError(
            "Breast cancer dataset must contain diagnosis column."
        )

    # Heart dataset cleaning
    heart["condition"] = pd.to_numeric(
        heart["condition"],
        errors="coerce"
    )

    heart = heart.dropna(
        subset=["condition"]
    ).copy()

    heart["condition"] = heart["condition"].astype(int)

    # Breast cancer dataset cleaning
    breast["diagnosis"] = (
        breast["diagnosis"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({
            "B": 0,
            "M": 1
        })
    )

    breast = breast.dropna(
        subset=["diagnosis"]
    ).copy()

    breast["diagnosis"] = breast["diagnosis"].astype(int)

    # Remove unnecessary columns
    breast.drop(
        columns=["id", "Unnamed: 32"],
        errors="ignore",
        inplace=True
    )

    # Remove duplicate records
    heart.drop_duplicates(inplace=True)
    breast.drop_duplicates(inplace=True)

    # Convert feature columns to numeric
    for dataframe, target in [
        (heart, "condition"),
        (breast, "diagnosis")
    ]:

        for column in dataframe.columns:

            if column != target:

                dataframe[column] = pd.to_numeric(
                    dataframe[column],
                    errors="coerce"
                )

    return heart, breast


# =====================================================
# 4. MODEL FILES
# =====================================================

MODEL_FILES = {

    "Heart Disease": {
        "XGBoost": "heart_xgboost.pkl",
        "Random Forest": "heart_random_forest.pkl",
        "Neural Network": "heart_neural_network.pkl"
    },

    "Breast Cancer": {
        "XGBoost": "breast_xgboost.pkl",
        "Random Forest": "breast_random_forest.pkl",
        "Neural Network": "breast_neural_network.pkl"
    }
}


@st.cache_resource
def load_model(filename):

    model_path = MODEL_DIR / filename

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


# =====================================================
# 5. LOAD MODEL PERFORMANCE
# =====================================================

@st.cache_data
def load_performance():

    result_path = OUTPUT_DIR / "model_comparison_results.csv"

    if result_path.exists():

        return pd.read_csv(result_path)

    return pd.DataFrame()


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🩺 Disease Prediction")

st.sidebar.caption(
    "Machine Learning Based Risk Assessment"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Heart Disease Prediction",
        "Breast Cancer Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()




# =====================================================
# 7. LOAD DATA
# =====================================================

try:

    heart_data, breast_data = load_datasets()

    performance = load_performance()

except Exception as error:

    st.error(
        f"Dataset loading error: {error}"
    )

    st.stop()


# =====================================================
# 8. REUSABLE PREDICTION FORM
# =====================================================

def prediction_page(disease, dataframe, target):

    st.title(f"{disease} Prediction")

    st.write(
        "Enter the required dataset features below "
        "and select a trained machine learning model."
    )

    # Get all features except target
    features = [
        column for column in dataframe.columns
        if column != target
    ]

    heart_categorical = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "ca",
        "thal"
    ]

    input_values = {}

    st.subheader("Patient Feature Information")

    with st.form(f"{disease}_form"):

        columns = st.columns(2)

        for index, feature in enumerate(features):

            with columns[index % 2]:

                values = dataframe[feature].dropna()

                if values.empty:

                    default_value = 0.0

                else:

                    default_value = float(
                        values.median()
                    )

                # Heart disease categorical features
                if (
                    disease == "Heart Disease"
                    and feature in heart_categorical
                ):

                    choices = sorted(
                        pd.to_numeric(
                            values,
                            errors="coerce"
                        ).dropna().unique().tolist()
                    )

                    if choices:

                        default_index = choices.index(
                            min(
                                choices,
                                key=lambda value: abs(
                                    value - default_value
                                )
                            )
                        )

                        selected = st.selectbox(
                            feature.replace("_", " ").title(),
                            choices,
                            index=default_index
                        )

                    else:

                        selected = st.number_input(
                            feature.replace("_", " ").title(),
                            value=default_value
                        )

                    input_values[feature] = selected

                # Age as integer
                elif feature == "age":

                    input_values[feature] = st.number_input(
                        "Age",
                        min_value=1,
                        max_value=120,
                        value=int(round(default_value)),
                        step=1,
                        format="%d",
                        key=f"{disease}_{feature}"
                    )

                # All remaining numerical features
                else:

                    input_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=default_value,
                        format="%.4f",
                        key=f"{disease}_{feature}"
                    )

        st.divider()

        selected_model = st.selectbox(
            "Select Machine Learning Model",
            [
                "XGBoost",
                "Random Forest",
                "Neural Network"
            ]
        )

        submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary"
        )

    # =================================================
    # PREDICTION RESULT
    # =================================================

    if submitted:

        try:

            filename = MODEL_FILES[disease][selected_model]

            model = load_model(filename)

            input_df = pd.DataFrame(
                [input_values],
                columns=features
            )

            prediction = int(
                model.predict(input_df)[0]
            )

            probability = None

            # Calculate positive-class probability
            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                classes = list(model.classes_)

                if 1 in classes:

                    positive_index = classes.index(1)

                    probability = float(
                        probabilities[positive_index]
                    ) * 100

            st.divider()

            st.subheader("Prediction Result")

            # Heart disease result
            if disease == "Heart Disease":

                if prediction == 1:

                    st.error(
                        "Model Output: Disease Class Predicted"
                    )

                else:

                    st.success(
                        "Model Output: No Disease Class Predicted"
                    )

            # Breast cancer result
            else:

                if prediction == 1:

                    st.error(
                        "Model Output: Malignant Class Predicted"
                    )

                else:

                    st.success(
                        "Model Output: Benign Class Predicted"
                    )

            # Probability visualisation
            if probability is not None:

                st.metric(
                    "Model Estimated Positive-Class Probability",
                    f"{probability:.2f}%"
                )

                probability_chart = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability,
                        title={
                            "text": "Positive-Class Probability"
                        },
                        gauge={
                            "axis": {
                                "range": [0, 100]
                            },
                            "bar": {
                                "color": "#2563eb"
                            },
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#dbeafe"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#bfdbfe"
                                }
                            ]
                        }
                    )
                )

                probability_chart.update_layout(
                    height=300
                )

                st.plotly_chart(
                    probability_chart,
                    use_container_width=True
                )

            st.info(
                f"Selected Model: {selected_model}"
            )

            st.warning(
                "This is a machine learning classification "
                "output, not a confirmed medical diagnosis. "
                "Consult a qualified healthcare professional."
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )


# =====================================================
# 9. HOME PAGE
# =====================================================

if page == "Home":

    st.title(
        "Early Disease Prediction & Risk Assessment"
    )

    st.markdown(
        "### Machine Learning Based Healthcare Assessment System"
    )

    st.write(
        "An integrated academic prototype for preliminary "
        "Heart Disease and Breast Cancer risk assessment "
        "using machine learning."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediction Modules",
        "2"
    )

    col2.metric(
        "ML Algorithms",
        "3"
    )

    col3.metric(
        "Trained Models",
        "6"
    )

    st.divider()

    st.subheader(
        "Available Prediction Modules"
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            "### ❤️ Heart Disease"
        )

        st.write(
            "Enter clinical attributes to obtain a "
            "preliminary heart disease prediction."
        )

        st.write(
            "Dataset: Heart Disease Cleveland UCI"
        )

    with c2:

        st.markdown(
            "### 🎗️ Breast Cancer"
        )

        st.write(
            "Enter diagnostic measurements to obtain "
            "a preliminary breast cancer classification."
        )

        st.write(
            "Dataset: Wisconsin Breast Cancer Diagnostic"
        )

    st.divider()

    st.subheader(
        "Machine Learning Algorithms"
    )

    st.write(
        "XGBoost, Random Forest and Neural Network "
        "are available for both prediction modules."
    )

  


# =====================================================
# 10. HEART DISEASE PREDICTION PAGE
# =====================================================

elif page == "Heart Disease Prediction":

    prediction_page(
        "Heart Disease",
        heart_data,
        "condition"
    )


# =====================================================
# 11. BREAST CANCER PREDICTION PAGE
# =====================================================

elif page == "Breast Cancer Prediction":

    prediction_page(
        "Breast Cancer",
        breast_data,
        "diagnosis"
    )


# =====================================================
# 12. MODEL PERFORMANCE PAGE
# =====================================================

elif page == "Model Performance":

    st.title(
        "Machine Learning Model Performance"
    )

    st.write(
        "Comparison of the trained models using "
        "the held-out test dataset."
    )

    if performance.empty:

        st.warning(
            "Model performance file not found. "
            "Run the notebook export cells first."
        )

    else:

        required_columns = [
            "Dataset",
            "Model"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in performance.columns
        ]

        if missing_columns:

            st.error(
                "Performance CSV is missing required columns: "
                + ", ".join(missing_columns)
            )

        else:

            dataset_choice = st.selectbox(
                "Select Dataset",
                [
                    "Heart Disease",
                    "Breast Cancer"
                ]
            )

            filtered = performance[
                performance["Dataset"] == dataset_choice
            ].copy()

            metric_columns = [
                "Test Accuracy",
                "Test Precision",
                "Test Recall",
                "Test F1-score",
                "Test ROC-AUC"
            ]

            available_metrics = [
                column for column in metric_columns
                if column in filtered.columns
            ]

            if filtered.empty:

                st.warning(
                    f"No performance results found for {dataset_choice}."
                )

            else:

                st.subheader(
                    "Performance Metrics"
                )

                if available_metrics:

                    st.dataframe(
                        filtered[
                            ["Model"] + available_metrics
                        ].round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                    selected_metric = st.selectbox(
                        "Select Comparison Metric",
                        available_metrics
                    )

                    fig = px.bar(
                        filtered,
                        x="Model",
                        y=selected_metric,
                        color="Model",
                        text_auto=".3f",
                        title=(
                            f"{dataset_choice} - "
                            f"{selected_metric}"
                        )
                    )

                    fig.update_layout(
                        yaxis_range=[0, 1],
                        height=450,
                        showlegend=False
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No recognised test metric columns "
                        "were found in the performance CSV."
                    )

            # Overall comparison
            if "Test F1-score" in performance.columns:

                st.subheader(
                    "Model Comparison Overview"
                )

                fig2 = px.bar(
                    performance,
                    x="Model",
                    y="Test F1-score",
                    color="Dataset",
                    barmode="group",
                    title=(
                        "F1-score Comparison Across Both Datasets"
                    )
                )

                fig2.update_layout(
                    yaxis_range=[0, 1],
                    height=450
                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True
                )


# =====================================================
# 13. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.title(
        "About the Project"
    )

    st.markdown("""
    ### Early Disease Prediction and Risk Assessment Using Machine Learning

    **Project Scope**

    This academic prototype integrates two separate
    machine learning prediction modules:

    1. Heart Disease Prediction
    2. Breast Cancer Prediction

    **Machine Learning Algorithms**

    - XGBoost
    - Random Forest
    - Neural Network

    **Evaluation Metrics**

    - Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC
    - Confusion Matrix

    **Technology Stack**

    - Python
    - Streamlit
    - Plotly
    - Pandas
    - NumPy
    - Scikit-learn
    - XGBoost
    - Joblib
    """)



   


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.caption(
    "ICT654 | Early Disease Prediction and Risk Assessment "
    "Using Machine Learning | Academic Prototype"
)
