
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "difficulty_model.joblib"
DATA_PATH = ROOT / "data" / "questions.csv"

st.set_page_config(
    page_title="Exam Difficulty Calibrator",
    page_icon="📝",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

st.title("Auto-Generated Exam Difficulty Calibrator")
st.write("Machine Learning Based Exam Question Analysis")

if not MODEL_PATH.exists():
    st.error("Model not found. Please run train_model.py first.")
    st.stop()

model = load_model()
df = load_data()

tab1, tab2, tab3 = st.tabs([
    "Question Analysis",
    "Generate Exam",
    "Dataset Analysis"
])

# TAB 1: QUESTION ANALYSIS
with tab1:
    st.header("Predict Question Difficulty")

    question = st.text_area(
        "Enter your exam question",
        placeholder="Enter a question here..."
    )

    if st.button("Predict Difficulty"):
        if question.strip():
            prediction = model.predict([question])[0]
            probabilities = model.predict_proba([question])[0]

            st.success(
                f"Predicted Difficulty: {prediction}"
            )

            scores = pd.DataFrame({
                "Difficulty": model.classes_,
                "Model Score": probabilities
            })

            st.bar_chart(
                scores.set_index("Difficulty")
            )
        else:
            st.warning("Please enter a question.")

# TAB 2: EXAM GENERATION
with tab2:
    st.header("Generate Automatic Exam Paper")

    total = st.number_input(
        "Total number of questions",
        min_value=3,
        max_value=30,
        value=10
    )

    easy = st.slider("Easy Percentage", 0, 100, 30)
    medium = st.slider("Medium Percentage", 0, 100, 40)
    hard = 100 - easy - medium

    st.write("Hard Percentage:", hard)

    if easy + medium > 100:
        st.error("Easy and Medium percentages cannot exceed 100.")

    elif st.button("Generate Exam Paper"):

        counts = {
            "Easy": round(total * easy / 100),
            "Medium": round(total * medium / 100)
        }

        counts["Hard"] = (
            total - counts["Easy"] - counts["Medium"]
        )

        bank = df.copy()

        bank["predicted"] = model.predict(
            bank["question"].astype(str).tolist()
        )

        selected = []
        shortages = []

        for level, count in counts.items():
            pool = bank[bank["predicted"] == level]

            take = min(count, len(pool))

            if take < count:
                shortages.append(
                    f"{level}: needed {count}, found {len(pool)}"
                )

            if take > 0:
                selected.append(
                    pool.sample(n=take, random_state=42)
                )

        if shortages:
            st.warning(
                "Some difficulty categories have insufficient "
                "questions: " + "; ".join(shortages)
            )

        if selected:
            paper = pd.concat(selected)
            paper = paper.sample(
                frac=1,
                random_state=7
            ).reset_index(drop=True)

            st.subheader("Your Generated Exam Paper")

            for i, row in paper.iterrows():
                st.write(
                    f"Q{i+1}. {row['question']}"
                )
                st.caption(
                    f"Difficulty: {row['predicted']}"
                )

            st.download_button(
                "Download Question Paper",
                paper[
                    ["question", "predicted"]
                ].to_csv(index=False),
                file_name="generated_exam.csv",
                mime="text/csv"
            )

# TAB 3: DATASET ANALYSIS
with tab3:
    st.header("Dataset Analysis")

    st.metric(
        "Total Questions",
        len(df)
    )

    st.subheader("Question Dataset")
    st.dataframe(df, use_container_width=True)

    st.subheader("Difficulty Distribution")

    st.bar_chart(
        df["difficulty"].value_counts()
    )
