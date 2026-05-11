import streamlit as st
import pickle
import re
import string
import scipy.sparse as sp
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('punkt',     quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="SMS Spam Classifier",
                   page_icon="📱", layout="centered")

# ── Green theme CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0d1f0f; }
    .main-card {
        background: linear-gradient(145deg, #132b14, #1a3d1c);
        border: 1px solid #2e7d32; border-radius: 16px;
        padding: 2.5rem 2rem;
        box-shadow: 0 4px 32px rgba(46,125,50,0.25); margin-top: 1rem;
    }
    .app-title { color: #69f0ae; font-size: 2.2rem; font-weight: 800; text-align: center; letter-spacing: 1px; margin-bottom: 0.3rem; }
    .app-subtitle { color: #81c784; font-size: 0.95rem; text-align: center; margin-bottom: 2rem; }
    .stTextArea label { color: #a5d6a7 !important; font-weight: 600; font-size: 1rem; }
    .stTextArea textarea { background-color: #0a1a0b !important; color: #e8f5e9 !important; border: 1.5px solid #2e7d32 !important; border-radius: 10px !important; font-size: 1rem !important; }
    .stTextArea textarea:focus { border-color: #69f0ae !important; box-shadow: 0 0 0 2px rgba(105,240,174,0.2) !important; }
    .stButton > button { background: linear-gradient(135deg, #2e7d32, #1b5e20); color: #e8f5e9; font-size: 1.05rem; font-weight: 700; border: none; border-radius: 10px; padding: 0.65rem 2.5rem; width: 100%; transition: all 0.2s ease; }
    .stButton > button:hover { background: linear-gradient(135deg, #388e3c, #2e7d32); box-shadow: 0 4px 20px rgba(105,240,174,0.3); transform: translateY(-1px); }
    .result-spam { background: linear-gradient(135deg,#b71c1c22,#d32f2f11); border: 2px solid #ef5350; border-radius: 12px; padding: 1.2rem; text-align: center; margin-top: 1.5rem; }
    .result-spam .result-label { color: #ef9a9a; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 2px; }
    .result-spam .result-verdict { color: #ff5252; font-size: 2rem; font-weight: 800; }
    .result-ham { background: linear-gradient(135deg,#1b5e2022,#2e7d3211); border: 2px solid #66bb6a; border-radius: 12px; padding: 1.2rem; text-align: center; margin-top: 1.5rem; }
    .result-ham .result-label { color: #a5d6a7; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 2px; }
    .result-ham .result-verdict { color: #69f0ae; font-size: 2rem; font-weight: 800; }
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Preprocessing (must match notebook exactly) ───────────────────────────────
ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stopwords.words(
        'english') and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)


def has_spam_signals(text):
    t = text.lower()
    patterns = [
        r'https?://\S+',
        r'\b\d{10}\b',
        r'(free|claim|win|prize|offer|urgent|verify|click|limited)',
        r'(kyc|upi|otp|aadhaar|lucky|reward|cashback|lottery)',
        r'(₹|rs\.?\s*\d+|\$\d+)',
        r'(whatsapp|telegram|t\.me)',
        r'(congratulations|selected|awarded|winner)',
        r'(account.*lock|suspend|deactivat)',
        r'(bit\.ly|tinyurl|\S+\.in/\S+)',
    ]
    return int(any(re.search(p, t) for p in patterns))


def url_count(text):
    return len(re.findall(r'https?://\S+|www\.\S+|\S+\.(com|in|net|org)\S*', text.lower()))


def has_phone(text):
    return int(bool(re.search(r'\b\d{10}\b|\+\d{10,13}\b', text)))

# ── Load model, vectorizer, scaler ────────────────────────────────────────────


@st.cache_resource
def load_artifacts():
    with open("model.pkl",      "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("scaler.pkl",     "rb") as f:
        scaler = pickle.load(f)
    return model, vectorizer, scaler


try:
    model, vectorizer, scaler = load_artifacts()
    model_loaded = True
except FileNotFoundError as e:
    model_loaded = False
    missing_file = str(e)

# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-card">', unsafe_allow_html=True)
st.markdown('<div class="app-title">📱 SMS Spam Classifier</div>',
            unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Enter an SMS message below to check if it\'s spam or not</div>',
            unsafe_allow_html=True)

if not model_loaded:
    st.error(
        f"⚠️ Could not load model files. Make sure `model.pkl`, `vectorizer.pkl`, and `scaler.pkl` are in the same folder as `app.py`.\n\nError: {missing_file}")
else:
    sms_input = st.text_area(
        "Enter SMS Message",
        placeholder="e.g. Congratulations! You've won a free prize. Call now to claim...",
        height=140,
    )

    if st.button("🔍 Predict"):
        if not sms_input.strip():
            st.warning("⚠️ Please enter a message before predicting.")
        else:
            # ── Full pipeline (must mirror notebook exactly) ───────────────
            # 1: text preprocessing
            cleaned = transform_text(sms_input)

            # 2: TF-IDF
            tfidf_vec = vectorizer.transform([cleaned])

            # 3: custom features
            extra = [[
                has_spam_signals(sms_input),
                url_count(sms_input),
                has_phone(sms_input),
                len(sms_input),
                len(nltk.word_tokenize(sms_input)),
            ]]

            # 4: combine TF-IDF + custom
            X_combined = sp.hstack([tfidf_vec, sp.csr_matrix(extra)]).toarray()

            # 5: scale
            X_scaled = scaler.transform(X_combined)

            # 6: predict
            prediction = model.predict(X_scaled)[0]
            is_spam = int(prediction) == 1

            if is_spam:
                st.markdown("""
                <div class="result-spam">
                    <div class="result-label">Prediction Result</div>
                    <div class="result-verdict">🚨 SPAM</div>
                    <p style="color:#ef9a9a;margin:0.4rem 0 0;font-size:0.9rem;">
                        This message appears to be spam. Stay safe!
                    </p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-ham">
                    <div class="result-label">Prediction Result</div>
                    <div class="result-verdict">✅ NOT SPAM</div>
                    <p style="color:#a5d6a7;margin:0.4rem 0 0;font-size:0.9rem;">
                        This message looks legitimate. All clear!
                    </p>
                </div>""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
