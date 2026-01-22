import streamlit as st
import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import datetime
import os

# Download NLTK data
# Download NLTK data
@st.cache_resource
def download_nltk():
    try:
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('omw-1.4')
        nltk.download('punkt')
    except Exception as e:
        st.error(f"Error downloading NLTK data: {e}")

download_nltk()

# --- Absolute Path Setup ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_NAME = os.path.join(BASE_DIR, "stress_history.db")
MODEL_PATH = os.path.join(BASE_DIR, "model", "stress_model.pkl")
ASSETS_DIR = os.path.join(BASE_DIR, "frontend", "assets")

import base64

def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_background(png_file):
    bin_str = get_base64(png_file)
    page_bg_img = f'''
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{bin_str}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    '''
    st.markdown(page_bg_img, unsafe_allow_html=True)

# --- Database Setup ---
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  text TEXT,
                  stress_level TEXT,
                  confidence REAL)''')
    conn.commit()
    conn.close()

def save_to_db(text, level, conf):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO history (timestamp, text, stress_level, confidence) VALUES (?, ?, ?, ?)",
              (timestamp, text, level, conf))
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# --- Initial Setup & Styling ---
st.set_page_config(page_title="MindWatch Pro", page_icon="🧠", layout="wide")

# Set Background
bg_path = os.path.join(ASSETS_DIR, "background.png")
if os.path.exists(bg_path):
    set_background(bg_path)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Outfit', sans-serif; }
    
    /* The White Transparent Layout Overlay */
    .block-container {
        background: rgba(255, 255, 255, 0.65);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-radius: 24px;
        padding: 3rem !important;
        margin-top: 2rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.05);
        border: 1px solid rgba(255,255,255,0.6);
        max-width: 66rem !important;
    }
    
    /* Header Styling */
    .stTitle {
        font-weight: 800;
        background: linear-gradient(135deg, #0284c7, #2563eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem !important;
        text-align: center;
        letter-spacing: -1.5px;
        padding-bottom: 0.5rem;
    }
    
    .stMarkdown p {
        color: #475569 !important;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    /* Subheadings */
    h1, h2, h3 {
        color: #334155 !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }
    
    /* Input Area */
    .stTextArea textarea {
        background-color: rgba(255, 255, 255, 0.9) !important;
        color: #1e293b !important;
        border: 2px solid #e2e8f0 !important;
        border-radius: 16px !important;
        padding: 20px !important;
        font-size: 1.05rem;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.02);
        transition: all 0.3s ease;
    }
    .stTextArea textarea::placeholder {
        color: #64748b !important;
        font-weight: 500;
        opacity: 1;
    }
    .stTextArea textarea:focus {
        border-color: #3b82f6 !important;
        background-color: #ffffff !important;
        box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.15);
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 50px;
        font-weight: 600;
        padding: 0.75rem 2.5rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 14px 0 rgba(59, 130, 246, 0.39);
        width: 100%;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-size: 0.9rem;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(59, 130, 246, 0.5);
    }
    
    /* Stress Box UI */
    .stress-box {
        background: white;
        padding: 40px;
        border-radius: 24px;
        text-align: center;
        margin: 20px 0;
        border: 1px solid #f1f5f9;
        box-shadow: 0 10px 40px -10px rgba(0,0,0,0.05);
    }
    .low-stress { 
        background: linear-gradient(to bottom right, #f0fdf4, #dcfce7);
        border: 1px solid #86efac;
        color: #166534;
    }
    .medium-stress { 
        background: linear-gradient(to bottom right, #fefce8, #fef9c3);
        border: 1px solid #fde047;
        color: #854d0e;
    }
    .high-stress { 
        background: linear-gradient(to bottom right, #fef2f2, #fee2e2);
        border: 1px solid #fca5a5;
        color: #991b1b;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
        background-color: transparent;
        margin-bottom: 2rem;
        justify-content: center;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 50px;
        color: #64748b;
        padding: 10px 24px;
        font-weight: 500;
        border: 1px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #eff6ff !important;
        color: #2563eb !important;
        font-weight: 700;
        border: 1px solid #dbeafe;
    }
    
    /* Card Design */
    .card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .card h3 { color: #0284c7 !important; margin-top: 0; }
    .card p { color: #475569 !important; line-height: 1.6; }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        color: #1e293b !important;
    }
    
    /* Plot / Expander Styling */
    div[data-testid="stExpander"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        color: #1e293b;
    }
    div[data-testid="stExpander"] p {
        color: #334155;
    }
    </style>
    """, unsafe_allow_html=True)

# --- ML Model Utility ---
@st.cache_resource
def load_trained_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_trained_model()

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# --- Stress Lexicon ---
# --- Stress Lexicon ---
STRESS_LEXICON = {
    "High Stress": [
        "panic", "drowning", "breakdown", "helpless", "crushing",
        "exhausted", "despair", "terrified", "chronic", "screaming", "nightmare",
        "paralyzing", "suicide", "dying", "kill", "hatred", "unbearable", "suffocating",
        "dread", "hopeless", "agony", "miserable", "terrible", "horrible", "awful"
    ],
    "Mild Stress": [
        "worried", "anxious", "overwhelmed", "plate", "tasks", "deadlines",
        "pressure", "rushing", "restless", "bother", "headache", "tension", "uncertain", "nervous",
        "busy", "strained", "frustrated", "fatigue", "distracted", "stressful", "tough"
    ],
    "Low Stress": [
        "happy", "relaxed", "beautiful", "calm", "great", "good", "peaceful", "enjoyed",
        "awesome", "wonderful", "satisfied", "amazing", "relieved", "positive", "light",
        "content", "joy", "peace", "blessed", "stable", "smiling", "fine", "okay"
    ]
}

def identify_keywords(text):
    text_lower = text.lower()
    found = {"High Stress": [], "Mild Stress": [], "Low Stress": []}
    for category, keywords in STRESS_LEXICON.items():
        for word in keywords:
            # Precise word matching to avoid false positives (e.g. "pa" triggering "panic")
            if re.search(rf'\b{re.escape(word)}\b', text_lower):
                found[category].append(word)
    return found

# --- App Logic ---
st.title("MindWatch Pro")
st.markdown("<p style='color: #94a3b8; font-size: 1.1rem; margin-top: -10px;'>Your AI-powered journal for emotional well-being.</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📝 New Entry", "📈 Mood Trends", "📜 Past History"])

with tab1:
    col1, col2 = st.columns([2, 1], gap="large")
    
    with col1:
        st.subheader("How are you feeling today?")
        user_input = st.text_area("Share your thoughts...", height=250, placeholder="Write about your day, your worries, or your wins...", label_visibility="collapsed")
        
        if st.button("Analyze My State"):
            if model is None:
                st.error(f"Model not found. Please run training script.")
            elif not user_input.strip():
                st.warning("Please type something before analyzing!")
            else:
                cleaned = preprocess_text(user_input)
                
                # Hybrid Detection: Keywords + ML
                keywords_found = identify_keywords(user_input)
                
                prediction = model.predict([cleaned])[0]
                probs = model.predict_proba([cleaned])[0]
                
                # KEYWORD OVERRIDE LOGIC
                # Override only if there is a strong signal from keywords closer to the user's intent
                
                # If High Stress keywords are found AND the model didn't predict High Stress
                if keywords_found["High Stress"] and prediction != 2:
                    # If model is relatively unsure, or predicted Low Stress, trust the safety keywords
                    if prediction == 0 or confidence < 0.7:
                        prediction = 2
                        confidence = 0.95
                
                # If Mild Stress keywords found AND model predicted Low Stress
                elif keywords_found["Mild Stress"] and prediction == 0:
                     # Only upgrade to mild if NO positive keywords are present 
                     # (e.g. prevent "I was worried but now I am happy" from being flagged as mild)
                    if not keywords_found["Low Stress"]:
                        prediction = 1
                        confidence = 0.85
                    elif len(keywords_found["Mild Stress"]) > len(keywords_found["Low Stress"]):
                         prediction = 1
                         confidence = 0.75
                
                else:
                    confidence = np.max(probs)
                
                levels = {0: "Low Stress", 1: "Mild Stress", 2: "High Stress"}
                css_classes = {0: "low-stress", 1: "medium-stress", 2: "high-stress"}
                
                res_level = levels[prediction]
                res_class = css_classes[prediction]
                
                # Result Display
                st.markdown(f'''
                    <div class="stress-box {res_class}">
                        <h1 style="margin:0; font-size: 2.5rem;">{res_level}</h1>
                        <p style="opacity: 0.8; font-size: 1.1rem;">Confidence: {confidence:.2%}</p>
                    </div>
                ''', unsafe_allow_html=True)
                
                # Prominent Keyword Display
                st.subheader("🔑 Detected Keywords")
                cols = st.columns(3)
                with cols[0]:
                    if keywords_found["High Stress"]:
                        st.error(f"**High/Trigger:** {', '.join(keywords_found['High Stress'])}")
                with cols[1]:
                    if keywords_found["Mild Stress"]:
                        st.warning(f"**Mild/Moderate:** {', '.join(keywords_found['Mild Stress'])}")
                with cols[2]:
                    if keywords_found["Low Stress"]:
                        st.success(f"**Positive/Calm:** {', '.join(keywords_found['Low Stress'])}")
                
                if not any(keywords_found.values()):
                    st.info("No specific keywords detected. Analysis based on text structure.")

                # Persistence
                save_to_db(user_input, res_level, confidence)
                
                # Safety Check
                toxic = ["kill", "die", "suicide", "hurt myself", "end it"]
                if any(k in user_input.lower() for k in toxic):
                    st.error("⚠️ **Urgent:** Please reach out for support. You are not alone. Help is available 24/7 at **988**.")
                
                # AI Logic Expander
                with st.expander("🔍 Deeper Analysis"):
                    fig, ax = plt.subplots(figsize=(8, 4))
                    fig.patch.set_facecolor('none')
                    ax.set_facecolor('none')
                    sns.barplot(x=list(levels.values()), y=probs, palette="viridis", ax=ax)
                    ax.tick_params(colors='#334155')
                    ax.spines['bottom'].set_color('#cbd5e1')
                    ax.spines['left'].set_color('#cbd5e1')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    st.pyplot(fig)

    with col2:
        st.markdown("""
        <div class="card">
            <h3>💡 Daily Insight</h3>
            <p>Taking deep breaths for just 2 minutes can significantly lower cortisol levels and reset your nervous system. Try the 4-7-8 technique right now.</p>
            <hr style="border: 0; border-top: 1px solid #334155; margin: 20px 0;">
            <p style="font-size: 0.85rem; font-style: italic;">
            <b>Note:</b> MindWatch uses machine learning for emotional estimation. It is <u>not</u> a replacement for clinical diagnosis.
            </p>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.subheader("Mood Over Time")
    history_df = get_history()
    if not history_df.empty:
        history_df['timestamp'] = pd.to_datetime(history_df['timestamp'])
        history_df = history_df.sort_values('timestamp')
        
        level_map = {"Low Stress": 0, "Mild Stress": 1, "High Stress": 2}
        history_df['level_num'] = history_df['stress_level'].map(level_map)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')
        plt.plot(history_df['timestamp'], history_df['level_num'], marker='o', linestyle='-', color='#0ea5e9', linewidth=3, markersize=8)
        plt.yticks([0, 1, 2], ["Low", "Mild", "High"])
        ax.tick_params(colors='#334155')
        plt.grid(True, alpha=0.3, color='#94a3b8', linestyle='--')
        plt.title("Stress Level Trend", color='#1e293b', pad=20, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_color('#cbd5e1')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        st.pyplot(fig)
    else:
        st.info("Your mood analytics will appear here once you have at least one entry.")

with tab3:
    st.subheader("Journal History")
    history_df = get_history()
    if not history_df.empty:
        st.dataframe(history_df[['timestamp', 'stress_level', 'confidence', 'text']], use_container_width=True)
    else:
        st.info("Your past entries will be archived here.")
