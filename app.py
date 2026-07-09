import streamlit as st
import pandas as pd
import joblib
import json
import os

# -------------------- PAGE CONFIG -------------------- #

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- CUSTOM CSS -------------------- #

st.markdown("""
<style>

footer {visibility:hidden;}

.main > div{
    padding-top:1rem;
}

.stButton>button{
    width:100%;
    border-radius:8px;
    height:3em;
    font-weight:bold;
}

div[data-testid="stMetric"]{
    border-radius:10px;
    padding:12px;
    border:1px solid #dddddd;
}

</style>
""", unsafe_allow_html=True)

# -------------------- PATHS -------------------- #

MODEL_DIR = "models"
DEPLOYMENT_DIR = "deployment"

# -------------------- LOAD RESOURCES -------------------- #

@st.cache_resource
def load_resources():

    try:

        movies = joblib.load(
            os.path.join(MODEL_DIR, "movies_processed.pkl")
        )

        cosine_sim = joblib.load(
            os.path.join(MODEL_DIR, "cosine_similarity.pkl")
        )

        title_lookup = joblib.load(
            os.path.join(MODEL_DIR, "title_to_index.pkl")
        )

        with open(
            os.path.join(DEPLOYMENT_DIR, "metadata.json"),
            "r",
            encoding="utf-8"
        ) as f:

            metadata = json.load(f)

        with open(
            os.path.join(DEPLOYMENT_DIR, "deployment_config.json"),
            "r",
            encoding="utf-8"
        ) as f:

            deployment = json.load(f)

        return (
            movies,
            cosine_sim,
            title_lookup,
            metadata,
            deployment,
        )

    except Exception as e:

        st.error(f"Unable to load deployment artifacts.\n\n{e}")

        st.stop()


(
    df,
    cosine_sim,
    title_to_index,
    metadata,
    deployment_config
) = load_resources()

# -------------------- HELPER -------------------- #

def recommend_movies(movie_name, top_n=10):

    if movie_name is None:
        return None

    movie_name = movie_name.strip()

    if movie_name == "":
        return None

    lookup = {
        str(k).strip().lower(): v
        for k, v in title_to_index.items()
    }

    key = movie_name.lower()

    if key not in lookup:
        return pd.DataFrame()

    idx = lookup[key]

    similarity_scores = list(
        enumerate(cosine_sim[idx])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[1:top_n+1]

    movie_indices = [
        i[0] for i in similarity_scores
    ]

    scores = [
        round(float(i[1]), 4)
        for i in similarity_scores
    ]

    columns = [
        c
        for c in [
            "title",
            "genres",
            "release_year"
        ]
        if c in df.columns
    ]

    recommendations = (
        df.iloc[movie_indices][columns]
        .copy()
        .reset_index(drop=True)
    )

    recommendations["Similarity Score"] = scores

    return recommendations


# -------------------- SIDEBAR -------------------- #

st.sidebar.title("🎬 Movie Engine")

page = st.sidebar.radio(

    "Navigation",

    [

        "🏠 Home",

        "🎬 Recommend Movies",

        "📊 Dataset Information",

        "🤖 Model Information",

        "👨‍💻 Developer"

    ]

)

# -------------------- HOME -------------------- #

if page == "🏠 Home":

    st.title("🎬 Movie Recommendation System")

    st.write(
        """
This recommendation engine uses **Content-Based Filtering**
powered by **TF-IDF Vectorization** and **Linear Kernel Similarity**
to recommend movies based on content.
"""
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Movies",
            metadata.get(
                "number_of_movies",
                len(df)
            )
        )

    with c2:
        st.metric(
            "Vectorizer",
            "TF-IDF"
        )

    with c3:
        st.metric(
            "Similarity",
            "Linear Kernel"
        )

    st.info(
        "Navigate using the sidebar to start recommending movies."
    )

# -------------------- RECOMMEND -------------------- #

elif page == "🎬 Recommend Movies":

    st.title("🎬 Recommend Movies")

    movie = st.selectbox(

        "Select Movie",

        sorted(df["title"].dropna().unique())

    )

    top_n = st.slider(

        "Number of Recommendations",

        5,

        20,

        10

    )

    if st.button("Recommend"):

        with st.spinner("Generating recommendations..."):

            results = recommend_movies(
                movie,
                top_n
            )

        if results is None:

            st.warning("Please select a movie.")

        elif results.empty:

            st.error("Movie not found.")

        else:

            st.success(
                f"Top {top_n} recommendations for '{movie}'"
            )

            st.dataframe(
                results,
                use_container_width=True
            )

# -------------------- DATASET -------------------- #

elif page == "📊 Dataset Information":

    st.title("📊 Dataset Information")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Movies",
            metadata.get(
                "number_of_movies",
                len(df)
            )
        )

        st.metric(
            "Recommendation Type",
            metadata.get(
                "recommendation_type",
                "Content Based"
            )
        )

    with c2:

        st.metric(
            "Vectorizer",
            metadata.get(
                "vectorizer_type",
                "TF-IDF"
            )
        )

        st.metric(
            "Similarity",
            metadata.get(
                "similarity_algorithm",
                "Linear Kernel"
            )
        )

    st.subheader("Metadata")

    st.json(metadata)

# -------------------- MODEL -------------------- #

elif page == "🤖 Model Information":

    st.title("🤖 Model Information")

    st.markdown("""

### Recommendation Pipeline

- Content-Based Recommendation

- TF-IDF Vectorization

- Linear Kernel Similarity

- Pre-computed Similarity Matrix

### Advantages

- Fast recommendations

- No online model training

- Lightweight deployment

### Limitations

- Does not use collaborative filtering.

- Recommendations depend on movie metadata.

""")

# -------------------- DEVELOPER -------------------- #

elif page == "👨‍💻 Developer":

    st.title("👨‍💻 Developer")

    st.write("Movie Recommendation System")

    st.write("Assignment 2")

    st.write("Built using Streamlit")

    st.write("Optimized for Streamlit Community Cloud")

    st.caption("© 2026")
