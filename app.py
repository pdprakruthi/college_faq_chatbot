# app.py
import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# ---------------------
# App configuration
# ---------------------
st.set_page_config(page_title="🎓 College FAQ Chatbot", layout="centered")
st.title("🎓 College FAQ Chatbot 🤖")
st.subheader("Ask me anything about your college:")

# ---------------------
# Load FAQ data
# ---------------------
@st.cache_data
def load_data():
    # Make sure your CSV is inside the same folder as app.py
    faq_data = pd.read_csv("college_faq.csv")
    # Fill empty answers with empty strings
    faq_data['answer'] = faq_data['answer'].fillna("")
    return faq_data

faq_data = load_data()

# ---------------------
# Load embedding model
# ---------------------
@st.cache_resource
def load_model():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

model = load_model()

# ---------------------
# Create embeddings for all answers
# ---------------------
@st.cache_data
def compute_embeddings(faq_data):
    faq_data['embeddings'] = faq_data['answer'].apply(lambda x: model.encode(str(x), convert_to_tensor=True))
    return faq_data

faq_data = compute_embeddings(faq_data)

# ---------------------
# User input
# ---------------------
user_question = st.text_input("Your question:")

if user_question:
    user_embedding = model.encode(user_question, convert_to_tensor=True)
    
    # Compute cosine similarity
    cosine_scores = [util.cos_sim(user_embedding, emb).item() for emb in faq_data['embeddings']]
    
    # Find best matching answer
    best_idx = cosine_scores.index(max(cosine_scores))
    answer = faq_data.iloc[best_idx]['answer']
    
    st.markdown(f"**Answer:** {answer}")

# ---------------------
# Footer
# ---------------------
st.markdown("---")
st.markdown("Developed by **Prakruthi P D**")
