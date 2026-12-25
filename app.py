
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = joblib.load("housing_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("feature_columns.pkl")

# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# 4. WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #F3F7FD !important;
}

/* Main content area */
[data-testid="stAppViewContainer"] {
    background: #F3F7FD !important;
}

[data-testid="stMain"] {
    background: #F3F7FD !important;
}

/* All main page text */
[data-testid="stMain"] {
    color: #243B5A !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #173568 !important;
    -webkit-text-fill-color: #173568 !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] strong {
    color: #263858 !important;
    -webkit-text-fill-color: #263858 !important;
}

/* Markdown content */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] * {
    color: #263858 !important;
    -webkit-text-fill-color: #263858 !important;
}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 {
    color: #173568 !important;
    -webkit-text-fill-color: #173568 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #142D4E !important;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #DCEBFA;
    padding: 16px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #173568 !important;
    -webkit-text-fill-color: #173568 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #173568 !important;
    -webkit-text-fill-color: #173568 !important;
}

/* Buttons */
.stButton > button {
    background: #2878E8 !important;
    color: white !important;
    -webkit-text-fill-color: white !important;
    border-radius: 10px;
    border: none;
    padding: 10px;
}

.stButton > button:hover {
    background: #1459B8 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stAlert"] p {
    color: #173568 !important;
    -webkit-text-fill-color: #173568 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏡 California")
st.sidebar.subheader("House Price Predictor")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔮 Prediction",
        "ℹ️ About My Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption("DATHEON ML Internship")

# ==========================================
# 6. HOME PAGE
# ==========================================

if page == "🏠 Home":

    st.title("🏡 California House Price Prediction")

    st.subheader(
        "Machine Learning Based House Price Predictor"
    )

    st.write("""
    Welcome to the California House Price Prediction
    application.

    This project uses Machine Learning to estimate
    California house prices based on different
    housing features.
    """)

    st.info(
        "The application uses a trained Ridge Regression "
        "model to predict house prices."
    )

    st.divider()

    st.subheader("📊 Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "20,640")

    with col2:
        st.metric("Best Algorithm", "Ridge Regression")

    with col3:
        st.metric("Task Type", "Regression")

    st.divider()

    st.subheader("✨ Website Features")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🔮 House Price Prediction")

        st.write("""
        Enter housing information and get an
        estimated house price using the trained
        Machine Learning model.
        """)

    with col2:

        st.markdown("### 📈 Prediction History")

        st.write("""
        View previous predictions and compare
        estimated prices through a chart.
        """)

    st.divider()

    st.success(
        "Choose Prediction from the sidebar to get started!"
    )

# ==========================================
# 7. PREDICTION PAGE
# ==========================================

elif page == "🔮 Prediction":

    st.title("🔮 House Price Prediction")

    st.write("""
    Enter the housing details below to estimate
    the median house value.
    """)

    st.divider()

    st.subheader("🏠 Housing Details")

    col1, col2 = st.columns(2)

    with col1:

        longitude = st.number_input(
            "Longitude",
            value=-120.0
        )

        latitude = st.number_input(
            "Latitude",
            value=36.0
        )

        housing_age = st.number_input(
            "Housing Median Age",
            min_value=1.0,
            value=20.0
        )

        total_rooms = st.number_input(
            "Total Rooms",
            min_value=1.0,
            value=2000.0
        )

        total_bedrooms = st.number_input(
            "Total Bedrooms",
            min_value=1.0,
            value=400.0
        )

    with col2:

        population = st.number_input(
            "Population",
            min_value=1.0,
            value=1000.0
        )

        households = st.number_input(
            "Households",
            min_value=1.0,
            value=300.0
        )

        median_income = st.number_input(
            "Median Income",
            min_value=0.0,
            value=4.0
        )

        ocean_proximity = st.selectbox(
            "Ocean Proximity",
            [
                "<1H OCEAN",
                "INLAND",
                "ISLAND",
                "NEAR BAY",
                "NEAR OCEAN"
            ]
        )

    st.divider()

    # Prediction button

    if st.button(
        "🔮 Predict House Price",
        use_container_width=True
    ):

        if total_bedrooms > total_rooms:

            st.error(
                "Total bedrooms cannot exceed total rooms."
            )

        else:

            # Feature engineering

            rooms_per_household = (
                total_rooms / households
            )

            bedrooms_per_room = (
                total_bedrooms / total_rooms
            )

            # Create input dataframe

            input_data = pd.DataFrame([{

                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": housing_age,
                "total_rooms": total_rooms,
                "total_bedrooms": total_bedrooms,
                "population": population,
                "households": households,
                "median_income": median_income,

                "rooms_per_household": rooms_per_household,
                "bedrooms_per_room": bedrooms_per_room,

                "ocean_proximity_<1H OCEAN":
                    int(ocean_proximity == "<1H OCEAN"),

                "ocean_proximity_INLAND":
                    int(ocean_proximity == "INLAND"),

                "ocean_proximity_ISLAND":
                    int(ocean_proximity == "ISLAND"),

                "ocean_proximity_NEAR BAY":
                    int(ocean_proximity == "NEAR BAY"),

                "ocean_proximity_NEAR OCEAN":
                    int(ocean_proximity == "NEAR OCEAN")

            }])

            # Match training columns

            input_data = input_data.reindex(
                columns=features,
                fill_value=0
            )

            # Scale input

            input_scaled = scaler.transform(input_data)

            # Generate prediction

            prediction = model.predict(input_scaled)

            price = float(prediction[0])

            # Store prediction

            st.session_state.history.append({

                "Predicted Price": price,
                "Ocean Proximity": ocean_proximity,
                "Median Income": median_income

            })

            st.success("Prediction generated successfully!")

            st.subheader("🏆 Prediction Result")

            st.markdown(
                f"""
                <div style="
                    background: #DCEBFA;
                    padding: 30px;
                    border-radius: 15px;
                    text-align: center;
                    border: 1px solid #BDD5F0;
                ">

                    <h2 style="
                        color: #173568 !important;
                        -webkit-text-fill-color: #173568 !important;
                    ">
                        ${price:,.2f}
                    </h2>

                    <p style="
                        color: #263858 !important;
                        -webkit-text-fill-color: #263858 !important;
                    ">
                        Estimated House Price (USD)
                    </p>

                    <p style="
                        color: #263858 !important;
                        -webkit-text-fill-color: #263858 !important;
                    ">
                        Model: Ridge Regression
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )

    # ======================================
    # PREDICTION HISTORY
    # ======================================

    st.divider()

    st.subheader("📜 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.subheader("📊 Prediction Price Chart")

        st.bar_chart(
            history_df["Predicted Price"]
        )

        if st.button("🗑️ Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No predictions yet. Make your first prediction!"
        )

# ==========================================
# 8. ABOUT MY PROJECT PAGE
# ==========================================

elif page == "ℹ️ About My Project":

    st.title("ℹ️ About My Project")

    st.subheader("California Housing Price Prediction")

    st.write("""
    This project was developed as part of the
    DATHEON Machine Learning Internship.

    The objective is to predict median house values
    in California using housing-related features.
    """)

    st.divider()

    # Dataset

    st.subheader("📊 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric("Total Records", "20,640")

        st.metric("Original Columns", "10")

    with col2:

        st.metric("Target Variable", "median_house_value")

        st.metric("Problem Type", "Regression")

    st.divider()

    # Preprocessing

    st.subheader("🔍 Data Preprocessing")

    st.write("""
    - Loaded and explored the dataset.
    - Checked duplicate records.
    - Handled missing values using median imputation.
    - Performed Exploratory Data Analysis.
    - Created a correlation heatmap.
    - Studied relationships between features.
    """)

    st.divider()

    # Feature engineering

    st.subheader("⚙️ Feature Engineering")

    st.write("""
    Additional features created:

    - rooms_per_household
    - bedrooms_per_room

    Other preprocessing steps:

    - One-Hot Encoding for ocean_proximity.
    - Train-Test Split (80:20).
    - StandardScaler for feature scaling.
    """)

    st.divider()

    # Algorithms

    st.subheader("🤖 Machine Learning Algorithms")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("Linear Regression")

    with col2:
        st.info("Ridge Regression")

    with col3:
        st.info("Lasso Regression")

    st.write("""
    **Hyperparameter Tuning:** GridSearchCV

    **Best Model:** Ridge Regression

    **Best Alpha:** 10
    """)

    st.divider()

    # Evaluation

    st.subheader("📈 Model Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric("R² Score", "0.5971")

    col2.metric("RMSE", "72,662.60")

    col3.metric("MAE", "50,889.76")

    st.divider()

    # Technologies

    st.subheader("🛠️ Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Joblib
    - Streamlit
    """)

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write("""
    The objective of this project is to understand
    the complete Machine Learning workflow, from
    data preprocessing and model training to
    prediction and web application development.
    """)

    st.caption(
        "DATHEON Machine Learning Internship Project"
    )
