import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="ᄒ",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown('<style>
.main { background-color: #f8f9fa; }
.stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white; }
.stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
footer {visibility: hidden;}
</style>', unsafe_allow_html=True)

# --- RESOURCE LOADING ---
@st.cache_resource
def load_artifacts():
    try:
        df = joblib.load('models/movies_processed.pkl')
        sim = joblib.load('models/cosine_similarity.pkl')
        lookup = joblib.load('models/title_to_index.pkl')
        with open('deployment/metadata.json', 'r') as f:
            meta = json.load(f)
        return df, sim, lookup, meta
    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        return None, None, None, None

df, cosine_sim, title_to_index, metadata = load_artifacts()

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("ᄒ Movie Engine")
page = st.sidebar.radio("Navigation", ["ᄒ Home", "ᄒ Recommend Movies", "ᄒ Dataset Information", "ᄒ Model Information", "ᄒ Developer"])

# --- PAGE: HOME ---
if page == "ᄒ Home":
    st.title("Welcome to the Movie Recommendation System")
    st.markdown("This system uses NLP patterns to suggest movies based on content features.")
    col1, col2, col3 = st.columns(3)
    if metadata:
        with col1: st.metric("Movies", f"{metadata.get('number_of_movies', '4800')}")
    with col2: st.metric("Algorithm", "TF-IDF")
    with col3: st.metric("Similarity", "Linear Kernel")

# --- PAGE: RECOMMENDATION ---
elif page == "ᄒ Recommend Movies":
    st.title("ᄒ Find Your Next Favorite Movie")
    selected_movie = st.selectbox("Type or select a movie:", [""] + list(df['title'].values))
    top_n = st.slider("Count:", 5, 20, 10)
    if st.button("Recommend"):
        if selected_movie:
            idx = title_to_index[selected_movie]
            sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:top_n+1]
            results = df.iloc[[i[0] for i in sim_scores]][['title', 'genres', 'release_year']]
            st.success(f"Similar to {selected_movie}:")
            st.table(results)

# --- PAGE: DATASET ---
elif page == "ᄒ Dataset Information":
    st.title("ᄒ Dataset Overview")
    st.json(metadata)

# --- PAGE: DEVELOPER ---
elif page == "ᄒ Developer":
    st.title("ᄒ Developer Profile")
    st.write("Production system optimized for Streamlit Community Cloud.")