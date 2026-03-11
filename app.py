import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="AI Job Recommendation System",
    page_icon="💼",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
<style>
.main {
    background-color:#f5f7fa;
}

.title {
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#2c3e50;
}

.subtitle {
    text-align:center;
    font-size:20px;
    color:#34495e;
}

.result-box {
    padding:15px;
    border-radius:10px;
    background-color:#ecf0f1;
    margin-bottom:10px;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<p class="title">💼 AI Job Recommendation System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Find the best jobs based on your skills</p>', unsafe_allow_html=True)

st.write("---")

# Load dataset
data = pd.read_csv("jobs_dataset.csv")

# Convert skills to vectors
cv = CountVectorizer()
skill_vectors = cv.fit_transform(data["Skills"])

# User Input
st.subheader("Enter Your Skills")

skills = st.text_input(
    "Example: python sql machine learning",
    placeholder="Type your skills here..."
)

st.write("")

# Recommendation button
if st.button("🔎 Recommend Jobs"):

    if skills.strip() == "":
        st.warning("Please enter your skills.")
    else:

        # Convert user skills to vector
        user_vector = cv.transform([skills])

        # Calculate similarity
        similarity = cosine_similarity(user_vector, skill_vectors)

        scores = similarity[0]

        # Get top 5 jobs
        top_jobs = scores.argsort()[-5:][::-1]

        st.write("---")
        st.subheader("🎯 Recommended Jobs For You")

        for i in top_jobs:
            job = data.iloc[i]["Job Title"]
            match_score = round(scores[i] * 100, 2)

            st.markdown(
                f"""
                <div class="result-box">
                <b>{job}</b><br>
                Match Score: {match_score}%
                </div>
                """,
                unsafe_allow_html=True
            )

# Footer
st.write("---")
st.caption("AI Job Recommender | Built using Python & Streamlit")