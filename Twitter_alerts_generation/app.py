
import streamlit as st
import numpy as np
import pandas as pd
import re
import html
import json
import joblib
import time

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Disaster Tweet Intelligence",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. CUSTOM CSS AND ANIMATIONS
# =====================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(79, 70, 229, 0.16),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #080d1b,
            #10182c,
            #111827
        );

    color: #f8fafc;
}

/* Main content */

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Animated heading */

.hero-title {
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 850;
    text-align: center;

    background: linear-gradient(
        90deg,
        #38bdf8,
        #818cf8,
        #c084fc,
        #38bdf8
    );

    background-size: 300% auto;

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    animation: gradientMove 5s linear infinite;
}

@keyframes gradientMove {
    0% {
        background-position: 0% center;
    }

    100% {
        background-position: 300% center;
    }
}

/* Subtitle */

.hero-subtitle {
    text-align: center;
    color: #a5b4fc;
    font-size: 16px;
    margin-top: 8px;
    margin-bottom: 25px;
}

/* Glass cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    transition: all 0.3s ease;
    backdrop-filter: blur(12px);
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(56, 189, 248, 0.65);
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(56, 189, 248, 0.12);
}

/* Buttons */

.stButton > button {
    background: linear-gradient(
        100deg,
        #2563eb,
        #7c3aed
    );

    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;

    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(124, 58, 237, 0.4);
    color: white;
    border: none;
}

/* Text area */

.stTextArea textarea {
    background-color: #172238;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 12px;
}

.stTextArea textarea:focus {
    border: 1px solid #38bdf8;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.2);
}

/* Metrics */

div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.2);
    padding: 16px;
    border-radius: 14px;
}

/* Progress bars */

div[data-testid="stProgressBar"] > div {
    background-color: #26364f;
    border-radius: 20px;
}

/* Result cards */

.result-card {
    background: linear-gradient(
        145deg,
        rgba(30, 41, 59, 0.95),
        rgba(15, 23, 42, 0.95)
    );

    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 16px;

    padding: 20px;
    margin-bottom: 15px;

    transition: all 0.3s ease;

    animation: cardAppear 0.7s ease both;
}

.result-card:hover {
    transform: translateY(-4px);
    border-color: #6366f1;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.15);
}

@keyframes cardAppear {
    from {
        opacity: 0;
        transform: translateY(20px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.model-name {
    color: #cbd5e1;
    font-size: 15px;
    font-weight: 650;
    margin-bottom: 12px;
}

.prediction-label {
    font-size: 22px;
    font-weight: 800;
    margin-bottom: 12px;
}

.disaster-label {
    color: #fb7185;
}

.safe-label {
    color: #4ade80;
}

.probability-track {
    width: 100%;
    height: 9px;
    background: #26364f;
    border-radius: 20px;
    overflow: hidden;
    margin: 12px 0;
}

.probability-fill {
    height: 100%;
    border-radius: 20px;
    animation: fillBar 1.2s ease-out;
}

@keyframes fillBar {
    from {
        width: 0%;
    }
}

.score-text {
    color: #94a3b8;
    font-size: 12px;
}

/* Robot loader */

.robot-loader {
    text-align: center;
    padding: 35px 15px;
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(99, 102, 241, 0.35);
    border-radius: 20px;
    margin: 20px 0;
}

.robot {
    font-size: 65px;
    display: inline-block;
    animation: robotFloat 1.3s ease-in-out infinite;
}

@keyframes robotFloat {
    0%, 100% {
        transform: translateY(0) rotate(-5deg);
    }

    50% {
        transform: translateY(-15px) rotate(5deg);
    }
}

.scanner {
    width: 75%;
    max-width: 350px;
    height: 5px;
    margin: 20px auto;
    background: #26364f;
    border-radius: 20px;
    overflow: hidden;
}

.scanner-line {
    width: 35%;
    height: 100%;
    background: linear-gradient(
        90deg,
        #38bdf8,
        #a78bfa
    );

    border-radius: 20px;
    animation: scanning 1.1s ease-in-out infinite alternate;
}

@keyframes scanning {
    from {
        transform: translateX(0);
    }

    to {
        transform: translateX(190%);
    }
}

.loading-text {
    color: #c4b5fd;
    font-size: 17px;
    font-weight: 650;
}

.loading-subtext {
    color: #94a3b8;
    font-size: 13px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 20px;
}

/* Reduced motion accessibility */

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# =====================================================
# 4. LOAD MODELS
# =====================================================

@st.cache_resource
def load_artifacts():

    tfidf = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    lr_model = joblib.load(
        MODEL_DIR / "logistic_regression_sentiment.pkl"
    )

    word2vec_lstm = load_model(
        MODEL_DIR / "word2vec_lstm.keras"
    )

    word2vec_bilstm = load_model(
        MODEL_DIR / "word2vec_bilstm.keras"
    )

    glove_lstm = load_model(
        MODEL_DIR / "glove_lstm.keras"
    )

    keras_tokenizer = joblib.load(
        MODEL_DIR / "keras_tokenizer.pkl"
    )

    # Load Hugging Face model
    hf_model_name = "mahmad932/disaster-tweet-classifier"

    hf_tokenizer = AutoTokenizer.from_pretrained(
        hf_model_name
    )

    hf_model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_name
    )

    hf_model.eval()

    with open(
        MODEL_DIR / "sequence_config.json",
        "r"
    ) as file:

        config = json.load(file)

    return (
        tfidf,
        lr_model,
        word2vec_lstm,
        word2vec_bilstm,
        glove_lstm,
        keras_tokenizer,
        config["max_length"],
        hf_tokenizer,
        hf_model
    )


try:

    (
        tfidf,
        lr_model,
        word2vec_lstm,
        word2vec_bilstm,
        glove_lstm,
        keras_tokenizer,
        max_length,
        hf_tokenizer,
        hf_model
    ) = load_artifacts()

    sentiment_analyzer = SentimentIntensityAnalyzer()

except Exception as e:

    st.error(f"Unable to load model files: {e}")
    st.stop()


# =====================================================
# 5. TEXT CLEANING
# =====================================================

def clean_text(text):

    text = str(text)

    text = html.unescape(text)

    text = text.lower()

    text = re.sub(
        r'https?://\S+|www\.\S+',
        '',
        text
    )

    text = re.sub(
        r'<[^>]+>',
        '',
        text
    )

    text = re.sub(
        r'@\w+',
        '',
        text
    )

    text = re.sub(
        r'#',
        '',
        text
    )

    text = re.sub(
        r'[^a-z0-9\s]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    return text


# =====================================================
# 6. LSTM INPUT PREPARATION
# =====================================================

def prepare_lstm_input(tweet):

    cleaned_tweet = clean_text(tweet)

    sequence = keras_tokenizer.texts_to_sequences(
        [cleaned_tweet]
    )

    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    return padded_sequence


# =====================================================
# 7. LOGISTIC REGRESSION PREDICTION
# =====================================================

def predict_logistic_regression(tweet):

    cleaned_tweet = clean_text(tweet)

    tfidf_features = tfidf.transform(
        [cleaned_tweet]
    )

    scores = sentiment_analyzer.polarity_scores(
        tweet
    )

    sentiment_features = np.array([[
        scores["pos"],
        scores["neg"],
        scores["neu"],
        scores["compound"]
    ]])

    combined_features = hstack([
        tfidf_features,
        csr_matrix(sentiment_features)
    ])

    prediction = int(
        lr_model.predict(combined_features)[0]
    )

    probability = float(
        lr_model.predict_proba(
            combined_features
        )[0][1]
    )

    return prediction, probability


# =====================================================
# 8. WORD2VEC + LSTM
# =====================================================

def predict_word2vec_lstm(tweet):

    input_sequence = prepare_lstm_input(tweet)

    probability = float(
        word2vec_lstm.predict(
            input_sequence,
            verbose=0
        )[0][0]
    )

    prediction = 1 if probability >= 0.5 else 0

    return prediction, probability


# =====================================================
# 9. WORD2VEC + BiLSTM
# =====================================================

def predict_word2vec_bilstm(tweet):

    input_sequence = prepare_lstm_input(tweet)

    probability = float(
        word2vec_bilstm.predict(
            input_sequence,
            verbose=0
        )[0][0]
    )

    prediction = 1 if probability >= 0.5 else 0

    return prediction, probability


# =====================================================
# 10. GLOVE + LSTM
# =====================================================

def predict_glove_lstm(tweet):

    input_sequence = prepare_lstm_input(tweet)

    probability = float(
        glove_lstm.predict(
            input_sequence,
            verbose=0
        )[0][0]
    )

    prediction = 1 if probability >= 0.5 else 0

    return prediction, probability

# =====================================================
# HUGGING FACE DISTILBERT PREDICTION
# =====================================================

def predict_huggingface(tweet):

    inputs = hf_tokenizer(
        tweet,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = hf_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

    prediction = int(
        torch.argmax(probabilities, dim=1).item()
    )

    disaster_probability = float(
        probabilities[0][1].item()
    )

    return prediction, disaster_probability

test_tweet = "A massive earthquake destroyed several houses."

prediction, probability = predict_huggingface(test_tweet)

print("Prediction:", "Disaster" if prediction == 1 else "Non-Disaster")
print("Disaster Probability:", f"{probability:.2%}")

# =====================================================
# 11. ANIMATED ROBOT LOADER
# =====================================================

def show_robot_loader():

    loader = st.empty()

    loader.html("""
    <div class="robot-loader">

        <div class="robot">🤖</div>

        <div class="loading-text">
            AI Models Are Analyzing Your Tweet
        </div>

        <div class="scanner">
            <div class="scanner-line"></div>
        </div>

        <div class="loading-subtext">
            Processing text • Extracting features • Predicting results
        </div>

    </div>
    """)

    return loader


# =====================================================
# 12. ANIMATED HEADER
# =====================================================

st.html("""
<div class="hero-title">
    🚨 Disaster Tweet Intelligence
</div>

<div class="hero-subtitle">
    AI-Powered Disaster Classification
    using Machine Learning & Deep Learning
</div>

<div style="text-align:center; margin-bottom:25px;">

    <span style="
        background:rgba(34,197,94,0.12);
        color:#4ade80;
        padding:7px 15px;
        border-radius:20px;
        font-size:13px;
        border:1px solid rgba(34,197,94,0.3);
    ">
        ● 5 AI Models Ready
    </span>

</div>
""")

st.divider()


# =====================================================
# 13. TWEET INPUT SECTION
# =====================================================

st.subheader("📝 Analyze a Tweet")

st.write(
    "Enter your tweet below or select an example to get started."
)

st.markdown("**Try an example:**")

sample_tweets = [

    "A massive earthquake destroyed several houses.",

    "I am enjoying my vacation with friends.",

    "Rescue teams are helping people after the devastating flood."

]

sample_cols = st.columns(3)

for i, sample in enumerate(sample_tweets):

    with sample_cols[i]:

        if st.button(
            f"Example {i + 1}",
            use_container_width=True,
            key=f"sample_{i}"
        ):

            st.session_state["tweet_input"] = sample


if "tweet_input" not in st.session_state:

    st.session_state["tweet_input"] = ""


tweet_input = st.text_area(
    "Tweet Text",
    placeholder="Write or paste your tweet here...",
    height=130,
    key="tweet_input"
)

st.caption(
    f"Characters entered: {len(tweet_input)}"
)

predict_button = st.button(
    "🚀 Classify Tweet",
    type="primary",
    use_container_width=True
)


# =====================================================
# 14. RUN PREDICTIONS
# =====================================================

if predict_button:

    if not tweet_input.strip():

        st.warning(
            "Please enter a tweet before clicking Classify."
        )

    else:

        # Display robot loader
        loader_placeholder = show_robot_loader()

        # Give the browser time to render the loader
        time.sleep(0.2)

        start_time = time.perf_counter()

        try:

            # Run all four real models
            results = [

                (
                    "Logistic Regression + VADER",
                    predict_logistic_regression(tweet_input)
                ),

                (
                    "Word2Vec + LSTM",
                    predict_word2vec_lstm(tweet_input)
                ),

                (
                    "Word2Vec + BiLSTM",
                    predict_word2vec_bilstm(tweet_input)
                ),

                (
                    "GloVe + LSTM",
                    predict_glove_lstm(tweet_input)
                ),

                (
                    "Hugging Face DistilBERT",
                    predict_huggingface(tweet_input)
                )

            ]

            # Keep the loader visible for at least 2 seconds
            elapsed = time.perf_counter() - start_time

            remaining_time = max(0, 3.0 - elapsed)

            if remaining_time > 0:
                time.sleep(remaining_time)

            loader_placeholder.empty()

        except Exception as e:

            loader_placeholder.empty()

            st.error(
                f"Prediction failed: {e}"
            )

            st.stop()


        # =================================================
        # 15. INPUT TWEET DISPLAY
        # =================================================

        st.divider()

        st.subheader("📌 Analyzed Tweet")

        st.info(tweet_input)

        # =================================================
        # 16. OVERALL PREDICTION
        # =================================================

        st.divider()

        st.subheader("📊 Overall Prediction Summary")

        disaster_count = sum(
            1
            for _, (prediction, _) in results
            if prediction == 1
        )

        non_disaster_count = (
            len(results) - disaster_count
        )

        total_models = len(results)

        if disaster_count > non_disaster_count:

            majority_prediction = "Disaster"

        elif non_disaster_count > disaster_count:

            majority_prediction = "Non-Disaster"

        else:

            majority_prediction = "Tie"


        # Summary metrics

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "🚨 Disaster",
                disaster_count
            )

        with col2:

            st.metric(
                "🟢 Non-Disaster",
                non_disaster_count
            )

        with col3:

            st.metric(
                "🤖 Models",
                total_models
            )


        # Majority result

        if majority_prediction == "Disaster":

            st.error(
                "🚨 Majority Prediction: Disaster"
            )

        elif majority_prediction == "Non-Disaster":

            st.success(
                "✅ Majority Prediction: Non-Disaster"
            )

        else:

            st.warning(
                "Models are equally divided."
            )


        # Agreement

        if disaster_count == total_models:

            st.success(
                "All five models agree: Disaster."
            )

        elif non_disaster_count == total_models:

            st.success(
                "All five models agree: Non-Disaster."
            )

        else:

            st.warning(
                "The models disagree on this tweet."
            )


        # =================================================
        # 17. INDIVIDUAL MODEL RESULTS
        # =================================================

        st.divider()

        st.subheader("🤖 Individual Model Predictions")

        col1, col2 = st.columns(2)

        for index, (model_name, result) in enumerate(results):

            prediction, probability = result

            label = (
                "Disaster"
                if prediction == 1
                else "Non-Disaster"
            )

            # Probability of predicted class
            score = (
                probability
                if prediction == 1
                else 1 - probability
            )

            # Card colors
            if prediction == 1:

                label_class = "disaster-label"
                icon = "🚨"

            else:

                label_class = "safe-label"
                icon = "🟢"


            card_html = f"""
            <div class="result-card">

                <div class="model-name">
                    {model_name}
                </div>

                <div class="prediction-label {label_class}">
                    {icon} {label}
                </div>

                <div class="probability-track">

                    <div class="probability-fill"
                         style="
                            width:{score * 100:.2f}%;
                            background:linear-gradient(
                                90deg,
                                #38bdf8,
                                #818cf8,
                                #c084fc
                            );
                         ">
                    </div>

                </div>

                <div class="score-text">
                    Predicted class probability:
                    <b>{score:.2%}</b>
                </div>

            </div>
            """

            target_col = col1 if index % 2 == 0 else col2

            with target_col:

               st.html(card_html)


        # =================================================
        # 18. COMPARISON TABLE
        # =================================================

        st.divider()

        st.subheader("📋 Model Prediction Comparison")

        comparison_data = []

        for model_name, result in results:

            prediction, probability = result

            label = (
                "Disaster"
                if prediction == 1
                else "Non-Disaster"
            )

            score = (
                probability
                if prediction == 1
                else 1 - probability
            )

            comparison_data.append({

                "Model": model_name,

                "Prediction": label,

                "Disaster Probability": (
                    f"{probability:.2%}"
                ),

                "Predicted Class Probability": (
                    f"{score:.2%}"
                )

            })


        comparison_df = pd.DataFrame(
            comparison_data
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )


        # =================================================
        # 19. FOOTNOTE
        # =================================================

        st.caption(
            """
            Note: Predicted probabilities are model estimates,
            not necessarily calibrated confidence scores.
            A disaster-related prediction does not independently
            verify that a real-world disaster has occurred.
            """
        )


# =====================================================
# 20. FOOTER
# =====================================================

st.divider()

st.html("""
<div class="footer">

    🚨 Disaster Tweet Intelligence

    <br><br>

    Built using Python • Streamlit • Machine Learning • Deep Learning

    <br>

    Logistic Regression | Word2Vec | LSTM | BiLSTM | GloVe

</div>
""")
