import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# ---------- 1. Page title ----------
st.title("Predicting CVD in the Framingham Heart Study")
st.write("Explore the cleaned baseline data and try our final logistic regression model.")

# ---------- 2. Load and clean the data (same steps as our notebook) ----------
DATA_URL = "https://raw.githubusercontent.com/LUCE-Blockchain/Databases-for-teaching/refs/heads/main/Framingham%20Dataset.csv"
numeric_cols = ["AGE", "TOTCHOL", "HEARTRTE", "BMI", "CIGPDAY"]

@st.cache_data  # load the data only once, not every time a slider moves
def load_clean_data():
    raw = pd.read_csv(DATA_URL)
    # baseline exam only, and no CHD or stroke at baseline
    is_baseline = raw["PERIOD"] == 1
    prevalent = (raw["PREVCHD"] == 1) | (raw["PREVSTRK"] == 1)
    df = raw.loc[is_baseline & ~prevalent,
                 ["RANDID", "SEX", "AGE", "TOTCHOL", "BMI", "HEARTRTE", "CIGPDAY", "CURSMOKE", "CVD"]].copy()
    # drop the few rows with missing values (<2%)
    df = df.dropna(subset=["TOTCHOL", "BMI", "HEARTRTE", "CIGPDAY"])
    # readable labels for the graphs
    df["Outcome"] = df["CVD"].map({0: "No CVD", 1: "CVD"})
    df["Sex"] = df["SEX"].map({1: "Male", 2: "Female"})
    df["Smoking"] = df["CURSMOKE"].map({0: "Non-smoker", 1: "Smoker"})
    # same features as in our notebook
    df["FEMALE"] = (df["SEX"] == 2).astype(int)
    df["UNDER_50"] = (df["AGE"] < 50).astype(int)
    return df

clean = load_clean_data()

# ---------- 3. Two tabs: explore the data, and try the model ----------
tab1, tab2 = st.tabs(["Explore the data", "Predict CVD"])

with tab1:
    st.header("Explore the data")
    var = st.selectbox("Variable", numeric_cols, index=1)
    group = st.selectbox("Colour by", ["Outcome", "Sex", "Smoking"])
    age_min, age_max = int(clean["AGE"].min()), int(clean["AGE"].max())
    age_range = st.slider("Age range", age_min, age_max, (age_min, age_max))

    d = clean[clean["AGE"].between(age_range[0], age_range[1])]
    st.write(f"Participants: {len(d)}, of whom {d['CVD'].mean():.1%} developed CVD")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=d, x=var, hue=group, bins=40, element="step",
                 stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title(f"Distribution of {var}")
    sns.boxplot(data=d, x=group, y=var, ax=axes[1])
    axes[1].set_title(f"{var} by {group}")
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.header("Predict CVD with our final model")
    st.write("Fill in the values of a participant. The model gives a risk score between 0 and 1.")

    features = ["AGE", "FEMALE", "UNDER_50", "TOTCHOL", "HEARTRTE", "BMI", "CIGPDAY", "CURSMOKE"]

    @st.cache_resource  # train the model only once
    def train_model():
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, class_weight="balanced", C=1))
        model.fit(clean[features], clean["CVD"])
        return model

    model = train_model()

    age = st.slider("Age", 32, 70, 50)
    sex = st.radio("Sex", ["Male", "Female"])
    chol = st.slider("Total cholesterol (mg/dL)", 110, 450, 235)
    bmi = st.slider("BMI", 15.0, 57.0, 25.8)
    hr = st.slider("Heart rate (beats/min)", 44, 143, 75)
    cigs = st.slider("Cigarettes per day", 0, 70, 0)

    person = pd.DataFrame([{
        "AGE": age,
        "FEMALE": 1 if sex == "Female" else 0,
        "UNDER_50": 1 if age < 50 else 0,
        "TOTCHOL": chol,
        "HEARTRTE": hr,
        "BMI": bmi,
        "CIGPDAY": cigs,
        "CURSMOKE": 1 if cigs > 0 else 0,
    }])

    risk = model.predict_proba(person[features])[0, 1]
    THRESHOLD = 0.41  # chosen in our notebook to catch 80% of CVD cases

    st.metric("Model risk score", f"{risk:.2f}")
    if risk >= THRESHOLD:
        st.error(f"Above the threshold of {THRESHOLD}: classified as HIGH risk of CVD")
    else:
        st.success(f"Below the threshold of {THRESHOLD}: classified as LOW risk of CVD")
    st.caption("The model uses class weights, so the score is a ranking score, not an exact probability.")
