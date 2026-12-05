
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Churn AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# Load model
@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "model/best_model.pkl")
    columns = joblib.load(BASE_DIR / "model/feature_columns.pkl")
    return model, columns

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        BASE_DIR / "dataset/cleaned_customer_churn.csv"
    )

model, feature_columns = load_model()
data = load_data()

# Colours
colors = {
    "Yes": "#F97316",
    "No": "#22C55E"
}

# Custom CSS
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
    }

    [data-testid="stMetricValue"] {
        color: #38BDF8;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #0284C7;
        color: white;
        border-radius: 8px;
        border: none;
        width: 100%;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("📊 Churn AI")
    st.caption("Customer Intelligence System")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Predict Churn",
            "Customer Analytics",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.success("Model Loaded Successfully")
    st.caption("Algorithm: Random Forest")
    st.caption("Project Version: 1.0")

# Customer statistics
total = len(data)
churned = int((data["Churn"] == "Yes").sum())
retained = total - churned
churn_rate = churned / total * 100


# Function for churn rate charts
def churn_chart(column, title):

    grouped = (
        data.groupby(column)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        grouped,
        x=column,
        y="Churn Rate",
        title=title,
        color="Churn Rate",
        color_continuous_scale="Blues",
        text_auto=".1f"
    )

    fig.update_layout(
        template="plotly_dark",
        height=380,
        coloraxis_showscale=False
    )

    fig.update_yaxes(
        ticksuffix="%",
        range=[0, 100]
    )

    return fig


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("Customer Churn Dashboard")
    st.caption("Customer behaviour and retention insights")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            names=["Retained", "Churned"],
            values=[retained, churned],
            hole=0.65,
            title="Customer Distribution",
            color_discrete_sequence=[
                "#22C55E", "#F97316"
            ]
        )

        fig.add_annotation(
            text=f"{churn_rate:.1f}%",
            x=0.5,
            y=0.5,
            font_size=25,
            showarrow=False
        )

        fig.update_layout(
            template="plotly_dark",
            height=380
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.plotly_chart(
            churn_chart("Contract", "Churn Rate by Contract"),
            use_container_width=True
        )

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            churn_chart(
                "InternetService",
                "Churn Rate by Internet Service"
            ),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            churn_chart(
                "PaymentMethod",
                "Churn Rate by Payment Method"
            ),
            use_container_width=True
        )

    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)


# ==========================================
# PAGE 2: PREDICT CHURN
# ==========================================

elif page == "Predict Churn":

    st.title("Customer Churn Prediction")
    st.caption("Enter customer details to evaluate churn risk")

    with st.form("prediction_form"):

        st.subheader("Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col2:
            partner = st.selectbox(
                "Has Partner?", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?", ["Yes", "No"]
            )

        with col3:
            tenure = st.number_input(
                "Tenure (Months)", 0, 72, 12
            )

        st.divider()
        st.subheader("Service Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

        with col2:

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col3:

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()
        st.subheader("Billing Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

        with col2:

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with col3:

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Analyse Customer Churn Risk"
        )

    if submitted:

        # Correct inconsistent service selections
        if phone == "No":
            multiple_lines = "No phone service"
        elif multiple_lines == "No phone service":
            multiple_lines = "No"

        if internet == "No":
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

        else:
            online_security = "No" if online_security == "No internet service" else online_security
            online_backup = "No" if online_backup == "No internet service" else online_backup
            device_protection = "No" if device_protection == "No internet service" else device_protection
            tech_support = "No" if tech_support == "No internet service" else tech_support
            streaming_tv = "No" if streaming_tv == "No internet service" else streaming_tv
            streaming_movies = "No" if streaming_movies == "No internet service" else streaming_movies

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }])

        # Encode customer information
        customer_encoded = pd.get_dummies(
            customer,
            drop_first=False,
            dtype=int
        )

        customer_encoded = customer_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        churn_index = list(model.classes_).index(1)

        probability = float(
            model.predict_proba(customer_encoded)[0][churn_index]
            * 100
        )

        # Four risk classifications
        if probability < 25:

            risk = "Low Risk"
            color = "#22C55E"
            recommendation = "Maintain service quality and customer satisfaction."

        elif probability < 50:

            risk = "Moderate Risk"
            color = "#EAB308"
            recommendation = "Monitor satisfaction and provide loyalty benefits."

        elif probability < 75:

            risk = "High Risk"
            color = "#F97316"
            recommendation = "Contact the customer and provide retention offers."

        else:

            risk = "Critical Risk"
            color = "#EF4444"
            recommendation = "Immediate customer support and retention intervention."

        st.divider()
        st.header("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Churn Probability",
            f"{probability:.2f}%"
        )

        col2.metric(
            "Retention Probability",
            f"{100 - probability:.2f}%"
        )

        # Risk classification card
        st.markdown(f"""
        <div style="
            background-color: {color}20;
            border-left: 5px solid {color};
            padding: 20px;
            border-radius: 10px;
            margin-top: 15px;
        ">
            <h2 style="color: {color};">
                {risk}
            </h2>
            <p>Customer churn risk classification</p>
        </div>
        """, unsafe_allow_html=True)

        # Probability gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={"text": "Customer Churn Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 25], "color": "#14532D"},
                    {"range": [25, 50], "color": "#713F12"},
                    {"range": [50, 75], "color": "#7C2D12"},
                    {"range": [75, 100], "color": "#7F1D1D"}
                ]
            }
        ))

        fig.update_layout(
            template="plotly_dark",
            height=320
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Retention Recommendations")
        st.info(recommendation)

        # Personalised suggestions
        if contract == "Month-to-month":
            st.write("• Consider offering a discounted long-term contract.")

        if tenure < 6:
            st.write("• Provide additional onboarding and customer support.")

        if internet != "No" and tech_support == "No":
            st.write("• Consider offering technical support services.")

        if internet != "No" and online_security == "No":
            st.write("• Consider offering online security benefits.")

        if monthly_charges > data["MonthlyCharges"].median():
            st.write("• Review pricing and offer suitable affordable plans.")

        if payment == "Electronic check":
            st.write("• Offer convenient automatic payment options.")

        st.caption(
            "Risk categories use predefined thresholds. "
            "Probabilities are model estimates, not guarantees. "
            "Recommendations are rule-based suggestions."
        )


# ==========================================
# PAGE 3: CUSTOMER ANALYTICS
# ==========================================

elif page == "Customer Analytics":

    st.title("Customer Analytics")
    st.caption("Explore patterns associated with customer churn")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            data,
            x="tenure",
            color="Churn",
            nbins=30,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map=colors,
            title="Customer Tenure Distribution"
        )

        fig.update_layout(
            template="plotly_dark",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.box(
            data,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map=colors,
            title="Monthly Charges vs Churn"
        )

        fig.update_layout(
            template="plotly_dark",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            churn_chart("TechSupport", "Churn by Tech Support"),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            churn_chart("OnlineSecurity", "Churn by Online Security"),
            use_container_width=True
        )

    st.subheader("Explore Customer Data")

    selected_contract = st.selectbox(
        "Filter by Contract",
        ["All"] + sorted(data["Contract"].unique().tolist())
    )

    selected_churn = st.selectbox(
        "Filter by Churn Status",
        ["All", "Yes", "No"]
    )

    filtered = data.copy()

    if selected_contract != "All":
        filtered = filtered[
            filtered["Contract"] == selected_contract
        ]

    if selected_churn != "All":
        filtered = filtered[
            filtered["Churn"] == selected_churn
        ]

    st.metric("Matching Customers", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Dataset",
        filtered.to_csv(index=False),
        file_name="filtered_customers.csv",
        mime="text/csv"
    )


# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Machine Learning Model Performance")
    st.caption("Comparison of trained classification algorithms")

    st.subheader("Random Forest Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "77.43%")
    col2.metric("Precision", "56.28%")
    col3.metric("Recall", "67.11%")
    col4.metric("F1 Score", "61.22%")

    st.divider()

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],
        "Accuracy": [80.6955, 77.4308],
        "Precision": [65.8385, 56.2780],
        "Recall": [56.6845, 67.1123],
        "F1 Score": [60.9195, 61.2195]
    })

    st.subheader("Model Comparison")

    st.dataframe(
        results.round(2),
        use_container_width=True,
        hide_index=True
    )

    comparison = results.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        comparison,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2f",
        color_discrete_sequence=[
            "#38BDF8",
            "#22C55E"
        ],
        title="Algorithm Performance Comparison"
    )

    fig.update_layout(
        template="plotly_dark",
        height=450
    )

    fig.update_yaxes(
        range=[0, 100],
        ticksuffix="%"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Random Forest was selected because it achieved "
        "higher recall and a slightly higher F1 score, "
        "while Logistic Regression achieved higher accuracy "
        "and precision."
    )

    st.caption(
        "These metrics are recorded from the original "
        "held-out test set evaluation."
    )

    # Feature importance
    st.subheader("Important Prediction Features")

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    ).head(10)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        title="Top 10 Feature Importances"
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
        coloraxis_showscale=False,
        yaxis={"autorange": "reversed"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Feature importance indicates how the model uses "
        "features, not whether they cause customer churn."
    )


# ==========================================
# PAGE 5: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Customer Churn Prediction System")

    st.subheader("Project Overview")

    st.write("""
    Customer Churn Prediction System is a machine learning
    application designed to estimate whether a telecom
    customer is likely to discontinue their services.

    The application helps identify customers who may need
    retention support and provides insights into customer
    behaviour.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyse historical customer data.
    - Identify patterns associated with customer churn.
    - Train and compare machine learning algorithms.
    - Predict customer churn probability.
    - Classify customers into four risk levels.
    - Provide customer retention recommendations.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Plotly
    - Streamlit
    - Joblib
    - Google Colab
    """)

    st.subheader("Project Methodology")

    st.code("""
Dataset Collection
        |
Data Cleaning
        |
Exploratory Data Analysis
        |
Feature Encoding
        |
Train-Test Split
        |
Machine Learning Training
        |
Model Evaluation
        |
Model Selection
        |
Streamlit Application
        |
Customer Churn Prediction
    """, language="text")

    st.subheader("Dataset")

    st.write("IBM Telco Customer Churn Dataset")

    st.markdown(
        "[View Original Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)"
    )

    st.subheader("Project Limitations")

    st.write("""
    The model is trained on historical telecom customer data.
    Its predictions may not generalise to every business.
    Risk thresholds are predefined, and retention suggestions
    are rule-based rather than independently validated.
    """)

# Footer
st.divider()

st.caption(
    "Churn AI | Customer Churn Prediction System | "
    "Machine Learning Project"
)
