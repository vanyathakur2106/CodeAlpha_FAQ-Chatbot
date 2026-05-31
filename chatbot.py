# =============================================================================
#  chatbot.py  —  FAQ Chatbot using NLTK, scikit-learn, and Streamlit
#  Author  : Your Name
#  Project : NLP FAQ Chatbot — College Internship Project
# =============================================================================

# ── Standard library ──────────────────────────────────────────────────────────
import re
import string

# ── Third-party libraries ─────────────────────────────────────────────────────
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Download required NLTK data (runs once, cached after that) ────────────────
nltk.download("punkt",       quiet=True)
nltk.download("stopwords",   quiet=True)
nltk.download("wordnet",     quiet=True)
nltk.download("omw-1.4",     quiet=True)
nltk.download("punkt_tab",   quiet=True)


# =============================================================================
#  1. FAQ DATASET
#     Each entry is a dict with a "question" (used for matching) and
#     an "answer" (shown to the user).
# =============================================================================
FAQ_DATA = [
    {
        "question": "What is artificial intelligence?",
        "answer": (
            "Artificial Intelligence (AI) is the simulation of human intelligence "
            "by machines. It includes tasks like learning, reasoning, problem-solving, "
            "perception, and language understanding."
        ),
    },
    {
        "question": "What is machine learning?",
        "answer": (
            "Machine Learning is a subset of AI where algorithms learn patterns "
            "from data and improve their performance over time without being "
            "explicitly programmed for each task."
        ),
    },
    {
        "question": "What is deep learning?",
        "answer": (
            "Deep Learning is a subset of machine learning that uses neural networks "
            "with many layers (hence 'deep') to model complex patterns in data, "
            "especially useful for images, audio, and text."
        ),
    },
    {
        "question": "What is natural language processing?",
        "answer": (
            "Natural Language Processing (NLP) is a branch of AI that enables "
            "computers to understand, interpret, and generate human language. "
            "Examples include chatbots, translation, and sentiment analysis."
        ),
    },
    {
        "question": "What is a neural network?",
        "answer": (
            "A neural network is a computing system inspired by the human brain. "
            "It consists of layers of interconnected nodes (neurons) that process "
            "data and learn to recognise patterns."
        ),
    },
    {
        "question": "What is TF-IDF?",
        "answer": (
            "TF-IDF stands for Term Frequency–Inverse Document Frequency. "
            "It is a numerical statistic used in NLP to reflect how important "
            "a word is to a document relative to a collection of documents."
        ),
    },
    {
        "question": "What is cosine similarity?",
        "answer": (
            "Cosine similarity measures the cosine of the angle between two vectors. "
            "In NLP it is used to compare text documents: a score of 1 means identical "
            "and 0 means completely different."
        ),
    },
    {
        "question": "What is Python?",
        "answer": (
            "Python is a high-level, interpreted, general-purpose programming language "
            "known for its simple syntax and readability. It is widely used in data "
            "science, web development, and automation."
        ),
    },
    {
        "question": "What is Streamlit?",
        "answer": (
            "Streamlit is an open-source Python library that makes it easy to build "
            "and share beautiful web applications for machine learning and data science, "
            "all in pure Python with no front-end experience needed."
        ),
    },
    {
        "question": "What is scikit-learn?",
        "answer": (
            "Scikit-learn is a free Python library for machine learning. It provides "
            "simple and efficient tools for data mining, data analysis, and building "
            "ML models, built on NumPy, SciPy, and matplotlib."
        ),
    },
    {
        "question": "What is NLTK?",
        "answer": (
            "NLTK (Natural Language Toolkit) is a leading Python platform for working "
            "with human language data. It provides libraries for tokenisation, "
            "stemming, tagging, parsing, and more."
        ),
    },
    {
        "question": "What is tokenisation?",
        "answer": (
            "Tokenisation is the process of splitting text into smaller units called "
            "tokens — usually words or sentences. It is one of the first steps in "
            "any NLP pipeline."
        ),
    },
    {
        "question": "What are stopwords?",
        "answer": (
            "Stopwords are common words (like 'the', 'is', 'in') that carry little "
            "meaningful information and are usually removed during text preprocessing "
            "to improve NLP model performance."
        ),
    },
    {
        "question": "What is lemmatisation?",
        "answer": (
            "Lemmatisation reduces a word to its base or root form (called a lemma). "
            "For example, 'running' becomes 'run' and 'better' becomes 'good'. "
            "It is more accurate than stemming."
        ),
    },
    {
        "question": "What is the difference between stemming and lemmatisation?",
        "answer": (
            "Stemming chops off word endings using simple rules (fast but crude). "
            "Lemmatisation uses vocabulary and grammar rules to find the true root "
            "form (slower but more accurate)."
        ),
    },
    {
        "question": "What is a chatbot?",
        "answer": (
            "A chatbot is a software application designed to simulate conversation "
            "with humans. Chatbots can be rule-based (using patterns) or AI-based "
            "(using NLP and machine learning)."
        ),
    },
    {
        "question": "What is data preprocessing?",
        "answer": (
            "Data preprocessing is the step of cleaning and transforming raw data "
            "before feeding it to a model. In NLP this includes lowercasing, removing "
            "punctuation, stopword removal, and lemmatisation."
        ),
    },
    {
        "question": "What is overfitting in machine learning?",
        "answer": (
            "Overfitting occurs when a model learns the training data too well, "
            "including its noise, and performs poorly on new unseen data. "
            "It can be reduced using techniques like cross-validation and regularisation."
        ),
    },
    {
        "question": "What is a vector in NLP?",
        "answer": (
            "In NLP a vector is a numerical representation of text. Words or sentences "
            "are converted into arrays of numbers so that mathematical operations "
            "(like similarity comparison) can be performed on them."
        ),
    },
    {
        "question": "How does a FAQ chatbot work?",
        "answer": (
            "A FAQ chatbot works by converting both stored questions and the user's "
            "input into TF-IDF vectors, then computing cosine similarity between them. "
            "The stored question with the highest similarity score provides the answer."
        ),
    },
]


# =============================================================================
#  2. TEXT PREPROCESSING
#     Cleans and normalises text so the TF-IDF comparison is more accurate.
# =============================================================================

# Initialise the lemmatiser once (reused for every call)
lemmatizer = WordNetLemmatizer()

def preprocess(text: str) -> str:
    """
    Clean and normalise a text string.

    Steps:
      1. Lowercase  — 'What' and 'what' should match
      2. Remove punctuation  — strip commas, question marks, etc.
      3. Tokenise  — split into individual words
      4. Remove stopwords  — drop 'the', 'is', 'a', etc.
      5. Lemmatise  — reduce words to their root form

    Returns a single clean string ready for TF-IDF vectorisation.
    """

    # Step 1 — Lowercase
    text = text.lower()

    # Step 2 — Remove punctuation using str.translate
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 3 — Tokenise (split into word list)
    tokens = nltk.word_tokenize(text)

    # Step 4 — Remove stopwords
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]

    # Step 5 — Lemmatise each token
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Rejoin tokens into a single string
    return " ".join(tokens)


# =============================================================================
#  3. BUILD TF-IDF MODEL
#     Pre-process all FAQ questions and fit the TF-IDF vectoriser once
#     so it doesn't rebuild on every user message.
# =============================================================================

# Extract raw questions from the FAQ list
faq_questions = [item["question"] for item in FAQ_DATA]
faq_answers   = [item["answer"]   for item in FAQ_DATA]

# Preprocess every FAQ question
faq_questions_clean = [preprocess(q) for q in faq_questions]

# Fit TF-IDF vectoriser on the cleaned FAQ questions
#   - ngram_range=(1,2) captures single words AND two-word phrases
#   - This helps match "natural language" as a phrase, not just two separate words
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(faq_questions_clean)


# =============================================================================
#  4. MATCHING FUNCTION
#     Given a user's question, find the best matching FAQ answer.
# =============================================================================

SIMILARITY_THRESHOLD = 0.15   # Scores below this trigger the fallback response

def get_best_answer(user_input: str) -> tuple[str, float]:
    """
    Match the user's question against FAQ questions using TF-IDF + cosine similarity.

    Returns:
        answer (str)  — the best matching FAQ answer (or fallback message)
        score  (float) — the similarity score (0.0 – 1.0)
    """

    # Preprocess the user's input the same way as the FAQ questions
    user_clean = preprocess(user_input)

    # Transform the user input using the SAME fitted vectoriser
    user_vector = vectorizer.transform([user_clean])

    # Compute cosine similarity between user vector and all FAQ vectors
    similarities = cosine_similarity(user_vector, tfidf_matrix)

    # similarities is a 2-D array [[s1, s2, ... sN]]  — flatten to 1-D
    scores = similarities[0]

    # Find the index of the highest score
    best_index = scores.argmax()
    best_score = scores[best_index]

    # If the best score is below the threshold, return a fallback response
    if best_score < SIMILARITY_THRESHOLD:
        fallback = (
            "I'm sorry, I don't have an answer for that question. "
            "Please try rephrasing, or ask about AI, ML, NLP, Python, "
            "or this chatbot project."
        )
        return fallback, float(best_score)

    return faq_answers[best_index], float(best_score)


# =============================================================================
#  5. STREAMLIT USER INTERFACE
#     Name   : NeuraDesk — NLP Knowledge Assistant
#     Theme  : Deep forest night — dark green on near-black, warm amber accents
#              Typewriter / research-terminal aesthetic
# =============================================================================

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuraDesk · NLP Assistant",
    page_icon="🧠",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,600;0,700;1,400&family=Outfit:wght@300;400;500;600&family=Fira+Code:wght@400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
}

.stApp {
    background-color: #0d1210;
    background-image:
        radial-gradient(ellipse at 20% 0%, rgba(34,85,50,.18) 0%, transparent 60%),
        radial-gradient(ellipse at 80% 100%, rgba(20,60,35,.15) 0%, transparent 55%);
}

/* hide default streamlit top padding */
.block-container { padding-top: 1.5rem !important; }

/* ── Nameplate header ── */
.nameplate {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 18px 0 6px 0;
    margin-bottom: 6px;
    border-bottom: 1px solid rgba(74,163,92,.18);
}

.nameplate-icon {
    width: 46px; height: 46px;
    background: rgba(74,163,92,.12);
    border: 1.5px solid rgba(74,163,92,.4);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem;
}

.nameplate-title {
    font-family: 'Fraunces', serif;
    font-size: 1.65rem;
    font-weight: 700;
    color: #e8f0e9;
    letter-spacing: -0.5px;
    line-height: 1.1;
}

.nameplate-title span {
    color: #4aa35c;
}

.nameplate-sub {
    font-family: 'Fira Code', monospace;
    font-size: 0.7rem;
    color: #4d6651;
    letter-spacing: 1px;
    margin-top: 2px;
}

/* ── Divider ── */
.styled-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(74,163,92,.3), transparent);
    margin: 10px 0 18px 0;
}

/* ── Suggestion chips row ── */
.chip-label {
    font-family: 'Fira Code', monospace;
    font-size: 0.7rem;
    color: #4d6651;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* ── Chat labels ── */
.chat-label-user {
    text-align: right;
    font-family: 'Fira Code', monospace;
    font-size: 0.68rem;
    color: #c97b2a;
    margin-bottom: 3px;
    margin-right: 2px;
    letter-spacing: 0.5px;
}

.chat-label-bot {
    font-family: 'Fira Code', monospace;
    font-size: 0.68rem;
    color: #4aa35c;
    margin-bottom: 3px;
    margin-left: 2px;
    letter-spacing: 0.5px;
}

/* ── Message bubbles ── */
.user-bubble {
    background: linear-gradient(135deg, #3a2008, #2e1a06);
    color: #f5ddb8;
    padding: 13px 18px;
    border-radius: 16px 16px 4px 16px;
    margin: 4px 0 12px auto;
    max-width: 78%;
    font-size: 0.93rem;
    line-height: 1.6;
    border: 1px solid rgba(201,123,42,.25);
    box-shadow: 0 2px 12px rgba(0,0,0,.3);
}

.bot-bubble {
    background: linear-gradient(135deg, #0f1e13, #111a14);
    color: #c8ddc9;
    padding: 13px 18px;
    border-radius: 4px 16px 16px 16px;
    margin: 4px 0 6px 0;
    max-width: 78%;
    font-size: 0.93rem;
    line-height: 1.6;
    border: 1px solid rgba(74,163,92,.2);
    box-shadow: 0 2px 12px rgba(0,0,0,.3);
}

/* ── Score badge ── */
.score-badge {
    font-family: 'Fira Code', monospace;
    font-size: 0.67rem;
    color: #3d5c40;
    margin: 0 0 14px 4px;
    display: flex;
    align-items: center;
    gap: 6px;
}

.score-bar-wrap {
    display: inline-block;
    width: 60px; height: 4px;
    background: rgba(74,163,92,.12);
    border-radius: 2px;
    overflow: hidden;
    vertical-align: middle;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0b100e !important;
    border-right: 1px solid rgba(74,163,92,.12) !important;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: #7a9e7d !important;
    font-size: 0.85rem;
}

section[data-testid="stSidebar"] h3 {
    font-family: 'Fraunces', serif !important;
    color: #c8ddc9 !important;
}

/* ── Streamlit buttons override ── */
div.stButton > button {
    background: rgba(74,163,92,.08) !important;
    border: 1px solid rgba(74,163,92,.3) !important;
    color: #7dbf85 !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.78rem !important;
    border-radius: 8px !important;
    padding: 6px 10px !important;
    transition: all .2s ease !important;
}

div.stButton > button:hover {
    background: rgba(74,163,92,.18) !important;
    border-color: rgba(74,163,92,.6) !important;
    color: #a8e6b0 !important;
}

/* ── Chat input ── */
div[data-testid="stChatInput"] textarea {
    background: #0f1a11 !important;
    border: 1px solid rgba(74,163,92,.25) !important;
    color: #c8ddc9 !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.92rem !important;
    border-radius: 12px !important;
}

div[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(74,163,92,.55) !important;
    box-shadow: 0 0 0 2px rgba(74,163,92,.1) !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #3d5c40 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Nameplate header ──────────────────────────────────────────────────────────
st.markdown("""
<div class="nameplate">
    <div class="nameplate-icon">🧠</div>
    <div>
        <div class="nameplate-title">Neura<span>Desk</span></div>
        <div class="nameplate-sub">// nlp knowledge assistant · tfidf + cosine similarity</div>
    </div>
</div>
<div class="styled-divider"></div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 About NeuraDesk")
    st.info(
        "This chatbot uses **TF-IDF** vectorisation and **Cosine Similarity** "
        "to match your question with the closest FAQ entry."
    )
    st.markdown("**Tech Stack**")
    st.markdown("- 🐍 Python 3.10+")
    st.markdown("- 📝 NLTK (NLP preprocessing)")
    st.markdown("- 🔢 scikit-learn (TF-IDF + similarity)")
    st.markdown("- 🌐 Streamlit (web UI)")

    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown(
        "1. Your question is preprocessed (lowercase, remove stopwords, lemmatise)\n"
        "2. Converted to a TF-IDF vector\n"
        "3. Compared with all FAQ vectors using cosine similarity\n"
        "4. The closest match returns its answer"
    )

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Initialise session state for chat history ─────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add a greeting from the bot when the app first loads
    st.session_state.messages.append({
        "role": "bot",
        "content": (
            "Hello! I'm NeuraDesk, your NLP knowledge assistant. "
            "Ask me about AI, Machine Learning, NLP, Python, Streamlit, "
            "or how this chatbot works!"
        ),
        "score": None,
    })

# ── Suggested questions ───────────────────────────────────────────────────────
st.markdown('<div class="chip-label">— try asking —</div>', unsafe_allow_html=True)
suggestions = [
    "What is machine learning?",
    "How does a chatbot work?",
    "What is TF-IDF?",
    "What is lemmatisation?",
]
cols = st.columns(len(suggestions))
for col, suggestion in zip(cols, suggestions):
    if col.button(suggestion, use_container_width=True):
        # Treat a suggestion click exactly like the user typing that question
        st.session_state.pending_input = suggestion

st.markdown("---")

# ── Render all chat messages ──────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown('<div class="chat-label-user">you ›</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="user-bubble">{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="chat-label-bot">› neuradesk</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="bot-bubble">{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
        if msg.get("score") is not None:
            pct = int(msg["score"] * 100)
            st.markdown(
                f'<div class="score-badge">'
                f'match&nbsp;<span class="score-bar-wrap">'
                f'<span style="display:block;height:100%;width:{pct}%;background:#4aa35c;border-radius:2px"></span>'
                f'</span>&nbsp;{pct}%'
                f'</div>',
                unsafe_allow_html=True,
            )

# ── Chat input box ────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask anything about AI, ML, or NLP…")

# Handle suggestion-button click (stored in session state above)
if "pending_input" in st.session_state:
    user_input = st.session_state.pop("pending_input")

# ── Process new input ─────────────────────────────────────────────────────────
if user_input and user_input.strip():
    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input.strip(),
        "score": None,
    })

    # Get the best answer
    answer, score = get_best_answer(user_input.strip())

    # Save bot response with the confidence score
    st.session_state.messages.append({
        "role": "bot",
        "content": answer,
        "score": score,
    })

    # Rerun so the new messages render immediately
    st.rerun()
