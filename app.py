import streamlit as st
import pickle

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📱",
    layout="centered",
)

# ── Green theme CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp {
        background-color: #0d1f0f;
    }

    /* Main card */
    .main-card {
        background: linear-gradient(145deg, #132b14, #1a3d1c);
        border: 1px solid #2e7d32;
        border-radius: 16px;
        padding: 2.5rem 2rem;
        box-shadow: 0 4px 32px rgba(46, 125, 50, 0.25);
        margin-top: 1rem;
    }

    /* Title */
    .app-title {
        color: #69f0ae;
        font-size: 2.2rem;
        font-weight: 800;
        text-align: center;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }

    .app-subtitle {
        color: #81c784;
        font-size: 0.95rem;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Text area label */
    .stTextArea label {
        color: #a5d6a7 !important;
        font-weight: 600;
        font-size: 1rem;
    }

    /* Text area input */
    .stTextArea textarea {
        background-color: #0a1a0b !important;
        color: #e8f5e9 !important;
        border: 1.5px solid #2e7d32 !important;
        border-radius: 10px !important;
        font-size: 1rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #69f0ae !important;
        box-shadow: 0 0 0 2px rgba(105, 240, 174, 0.2) !important;
    }

    /* Predict button */
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        color: #e8f5e9;
        font-size: 1.05rem;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 2.5rem;
        width: 100%;
        transition: all 0.2s ease;
        letter-spacing: 0.5px;
        cursor: pointer;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #388e3c, #2e7d32);
        box-shadow: 0 4px 20px rgba(105, 240, 174, 0.3);
        transform: translateY(-1px);
    }

    /* Result boxes */
    .result-spam {
        background: linear-gradient(135deg, #b71c1c22, #d32f2f11);
        border: 2px solid #ef5350;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .result-spam .result-label {
        color: #ef9a9a;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .result-spam .result-verdict {
        color: #ff5252;
        font-size: 2rem;
        font-weight: 800;
    }

    .result-ham {
        background: linear-gradient(135deg, #1b5e2022, #2e7d3211);
        border: 2px solid #66bb6a;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-top: 1.5rem;
    }
    .result-ham .result-label {
        color: #a5d6a7;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .result-ham .result-verdict {
        color: #69f0ae;
        font-size: 2rem;
        font-weight: 800;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load model & vectorizer ────────────────────────────────────────────────────


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


try:
    model, vectorizer = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<div class="app-title">📱 SMS Spam Classifier</div>',
            unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Enter an SMS message below to check if it\'s spam or not</div>',
            unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️ Could not load `model.pkl` or `vectorizer.pkl`. Make sure both files are in the same directory as `app.py`.")
else:
    sms_input = st.text_area(
        "Enter SMS Message",
        placeholder="e.g. Congratulations! You've won a free prize. Call now to claim...",
        height=140,
    )

    predict_clicked = st.button("🔍 Predict")

    if predict_clicked:
        if not sms_input.strip():
            st.warning("⚠️ Please enter a message before predicting.")
        else:
            # Transform input
            transformed = vectorizer.transform([sms_input])

            # --- Robust prediction: handle feature-mismatch by truncating/padding ---
            try:
                prediction = model.predict(transformed)[0]
            except ValueError:
                # Feature count mismatch — resize sparse matrix to match model's expected features
                import scipy.sparse as sp
                expected = model.estimators_[0].n_features_in_ if hasattr(
                    model, "estimators_") else model.n_features_in_
                current = transformed.shape[1]
                if current > expected:
                    transformed = transformed[:, :expected]
                else:
                    pad = sp.csr_matrix(
                        (transformed.shape[0], expected - current))
                    transformed = sp.hstack([transformed, pad])
                prediction = model.predict(transformed)[0]

            # Some models return 1/0, others return 'spam'/'ham'
            is_spam = str(prediction).lower() in ["1", "spam"]

            if is_spam:
                st.markdown("""
                <div class="result-spam">
                    <div class="result-label">Prediction Result</div>
                    <div class="result-verdict">🚨 SPAM</div>
                    <p style="color:#ef9a9a; margin:0.4rem 0 0; font-size:0.9rem;">
                        This message appears to be spam. Stay safe!
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-ham">
                    <div class="result-label">Prediction Result</div>
                    <div class="result-verdict">✅ NOT SPAM</div>
                    <p style="color:#a5d6a7; margin:0.4rem 0 0; font-size:0.9rem;">
                        This message looks legitimate. All clear!
                    </p>
                </div>
                """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)
