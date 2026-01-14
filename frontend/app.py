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
@st.cache_resource
def download_nltk():
    nltk.download('stopwords')
    nltk.download('wordnet')

download_nltk()

# --- Absolute Path Setup ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_NAME = os.path.join(BASE_DIR, "stress_history.db")
MODEL_PATH = os.path.join(BASE_DIR, "model", "stress_model.pkl")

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

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main { 
        background-color: #0f172a; 
        color: #f8fafc;
    }
    
    /* Header Styling */
    .stTitle {
        font-weight: 800;
        background: linear-gradient(to right, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        margin-bottom: 0px !important;
    }
    
    /* Card Design */
    .st-emotion-cache-12w0qpk, .card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    
    /* Fix for the white box */
    .card {
        color: #e2e8f0 !important;
    }
    .card h3 { color: #818cf8 !important; margin-top: 0; }
    .card p { color: #94a3b8 !important; line-height: 1.6; }
    
    /* Input Area */
    .stTextArea textarea {
        background-color: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        padding: 15px !important;
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.39);
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
        opacity: 0.9;
    }
    
    /* Stress Box UI */
    .stress-box {
        padding: 40px;
        border-radius: 24px;
        text-align: center;
        margin: 20px 0;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .low-stress { 
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(21, 128, 61, 0.1) 100%);
        border: 1px solid #22c55e;
        color: #4ade80;
    }
    .medium-stress { 
        background: linear-gradient(135deg, rgba(234, 179, 8, 0.1) 0%, rgba(161, 98, 7, 0.1) 100%);
        border: 1px solid #eab308;
        color: #facc15;
    }
    .high-stress { 
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1) 0%, rgba(185, 28, 28, 0.1) 100%);
        border: 1px solid #ef4444;
        color: #f87171;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        border-radius: 8px 8px 0 0;
        color: #94a3b8;
        padding: 8px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #334155 !important;
        color: white !important;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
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
STRESS_LEXICON = {
    "High Stress": [
        "panic", "overwhelmed", "drowning", "breakdown", "racing", "helpless", "falling", "crushing",
        "exhausted", "despair", "terrified", "chronic", "screaming", "nightmare", "failing", "burnt",
        "paralyzing", "suicide", "dying", "kill", "hatred", "unbearable", "crying", "suffocating",
        "anxiety", "panic", "dread", "hopeless", "agony", "miserable", "terrible", "horrible", "awful"
    ],
    "Mild Stress": [
        "tired", "worried", "anxious", "overwhelmed", "plate", "break", "tasks", "deadlines",
        "pressure", "rushing", "restless", "bother", "headache", "tension", "uncertain", "nervous",
        "busy", "strained", "frustrated", "fatigue", "distracted", "stressful", "bad", "tough"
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
            # Basic fuzzy match for common typos like "terible"
            pattern = re.compile(rf'\b{word[:3]}.*?\b') 
            if word in text_lower or (len(word) > 3 and word[:len(word)//2] in text_lower and word[-2:] in text_lower):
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
                # If high/mild keywords are found, we override the ML if it's too confident in "Low Stress"
                if keywords_found["High Stress"]:
                    prediction = 2
                    confidence = 0.95
                elif keywords_found["Mild Stress"] and prediction == 0:
                    prediction = 1
                    confidence = 0.85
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
                    fig.patch.set_facecolor('#0f172a')
                    ax.set_facecolor('#1e293b')
                    sns.barplot(x=list(levels.values()), y=probs, palette="viridis", ax=ax)
                    ax.tick_params(colors='white')
                    ax.spines['bottom'].set_color('white')
                    ax.spines['left'].set_color('white')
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
        fig.patch.set_facecolor('#0f172a')
        ax.set_facecolor('#1e293b')
        plt.plot(history_df['timestamp'], history_df['level_num'], marker='o', linestyle='-', color='#818cf8', linewidth=3, markersize=8)
        plt.yticks([0, 1, 2], ["Low", "Mild", "High"])
        ax.tick_params(colors='white')
        plt.grid(True, alpha=0.1)
        plt.title("Stress Level Trend", color='white', pad=20)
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
