# 🚨 Disaster Tweet Intelligence – AI-Powered Disaster Classification

<h3 align="center">🤖 Disaster Tweet Classification using Machine Learning, Deep Learning & Hugging Face Transformers</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-Hugging%20Face-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/NLP-Text%20Classification-8A2BE2?style=for-the-badge" alt="NLP">
  <img src="https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

<p align="center">
  <b>An end-to-end Natural Language Processing project that classifies disaster-related tweets using five AI models through an interactive Streamlit dashboard.</b>
</p>

---

## 🎥 Streamlit Dashboard – Video Demonstration

<p align="center">
  <a href="https://github.com/user-attachments/assets/a0a85fb7-1836-4ac8-a4f9-cd7f04aae619">
    <img src="screenshots/dashboard/video_thumbnail.png" alt="Watch Disaster Tweet Intelligence Dashboard Demo" width="850">
  </a>
</p>

<p align="center">
  <b>▶️ Click the preview image above to watch the complete dashboard walkthrough.</b>
</p>

<p align="center">
  <a href="YOUR_VIDEO_LINK">
    <img src="https://img.shields.io/badge/Watch%20Dashboard%20Demo-Streamlit%20Walkthrough-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Watch Dashboard Demo">
  </a>
</p>

**Video demonstration includes:**
- Dashboard overview and navigation.
- Entering custom tweets for classification.
- Running predictions through five AI models.
- Viewing individual model predictions and probabilities.
- Comparing model outputs.
- Generating an overall classification using majority voting.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset Overview](#-dataset-overview)
- [Technology Stack](#️-technology-stack)
- [Project Workflow](#-project-workflow)
- [Data Preprocessing](#-1-data-preprocessing)
- [Exploratory Data Analysis](#-2-exploratory-data-analysis-eda)
- [Text Preprocessing](#-3-text-preprocessing)
- [Feature Engineering](#️-4-feature-engineering)
- [Predictive Models](#-5-predictive-models)
- [Model Evaluation](#-6-model-evaluation)
- [Hugging Face Integration](#-7-hugging-face-transformer-integration)
- [Streamlit Dashboard](#️-8-streamlit-dashboard)
- [Dashboard Screenshots](#-dashboard-screenshots)
- [Repository Structure](#-repository-structure)
- [Installation and Setup](#️-installation--setup)
- [Potential Applications](#-9-potential-applications)
- [Limitations and Future Improvements](#️-project-notes--limitations)
- [Author](#-author)

---

## 🌟 Project Overview

**Disaster Tweet Intelligence** is an end-to-end Natural Language Processing (NLP) project developed to classify tweets into two categories: **Disaster** and **Non-Disaster**.

The project uses the Kaggle NLP with Disaster Tweets dataset to identify whether a tweet describes a disaster-related event or represents ordinary conversation, opinions, or metaphorical expressions.

The main objective is to explore and compare different NLP approaches, ranging from traditional Machine Learning algorithms to Deep Learning architectures and pretrained Transformer models.

Three major approaches are implemented:

1. **Traditional Machine Learning:** Logistic Regression combined with TF-IDF vectorization and VADER sentiment features.
2. **Deep Learning:** Word2Vec and GloVe embeddings with LSTM and Bidirectional LSTM architectures.
3. **Transformer-Based NLP:** Integration of a pretrained DistilBERT-based disaster classification model from Hugging Face.

All five models are integrated into an interactive **Streamlit dashboard**, allowing users to enter tweets, compare predictions, view probabilities, and obtain an overall classification through majority voting.

## 🎯 Project Objectives

- Develop an AI-based system to classify tweets as Disaster or Non-Disaster.
- Distinguish disaster-related information from metaphorical expressions.
- Explore traditional Machine Learning and Deep Learning approaches for text classification.
- Capture semantic relationships and contextual information from tweet text.
- Integrate pretrained Transformer models for disaster classification.
- Compare predictions from multiple AI models.
- Develop an interactive dashboard for tweet classification.
- Demonstrate how NLP can assist in identifying disaster-related information from social media.

## 📂 Dataset Overview

**Dataset Source:** [NLP with Disaster Tweets – Kaggle](https://www.kaggle.com/competitions/nlp-getting-started/data)

The project uses the Kaggle NLP with Disaster Tweets dataset, containing tweets related to disaster and non-disaster events.

### Dataset Features

| Feature | Description |
|---|---|
| `id` | Unique identifier assigned to each tweet |
| `keyword` | Keyword extracted from the tweet |
| `location` | Location associated with the tweet, if available |
| `text` | Actual tweet content |
| `target` | Classification label: 1 = Disaster, 0 = Non-Disaster |

### Dataset Scale

| Dataset | Records | Columns |
|---|---:|---:|
| Training Dataset | 7,613 | 5 |
| Test Dataset | 3,263 | 4 |

### Target Distribution

| Category | Records | Percentage |
|---|---:|---:|
| Non-Disaster (0) | 4,342 | 57.03% |
| Disaster (1) | 3,271 | 42.97% |

The dataset contains a moderate class imbalance, with non-disaster tweets representing a slightly larger proportion of the observations.

## 🛠️ Technology Stack

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
</p>

| Tool / Library | Purpose |
|---|---|
| Python | Data analysis and model development |
| Pandas & NumPy | Data manipulation and numerical operations |
| Matplotlib & Seaborn | Exploratory data visualization |
| NLTK | Text preprocessing and sentiment analysis |
| VADER Sentiment | Sentiment score generation |
| Scikit-learn | TF-IDF, Logistic Regression, and evaluation |
| Gensim | Word2Vec embeddings |
| TensorFlow / Keras | LSTM and BiLSTM model development |
| GloVe | Pretrained word embeddings |
| PyTorch | Hugging Face model inference |
| Transformers | Pretrained DistilBERT integration |
| Streamlit | Interactive classification dashboard |
| Joblib / Pickle | Saving and loading model artifacts |
| Git & GitHub | Version control and project hosting |

## 🔄 Project Workflow

```mermaid
flowchart TD
    A["Kaggle Disaster Tweets Dataset"] --> B["Data Preprocessing"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Text Cleaning and Tokenization"]
    D --> E["Feature Engineering"]
    E --> F["Traditional Machine Learning"]
    E --> G["Deep Learning"]
    E --> H["Hugging Face Transformer"]
    F --> I["Logistic Regression + VADER"]
    G --> J["Word2Vec + LSTM"]
    G --> K["Word2Vec + BiLSTM"]
    G --> L["GloVe + LSTM"]
    H --> M["Pretrained DistilBERT"]
    I --> N["Model Predictions"]
    J --> N
    K --> N
    L --> N
    M --> N
    N --> O["Streamlit Dashboard"]
    O --> P["Model Comparison and Majority Voting"]
```

## 🧹 1. Data Preprocessing

Prepared the raw dataset for analysis and model development.

### Key Activities

- Loaded the Kaggle training dataset.
- Inspected dataset dimensions, data types, and statistical summaries.
- Identified missing values in the `keyword` and `location` columns.
- Replaced missing keyword and location values with `"Unknown"`.
- Checked duplicate records and inconsistent values.
- Preserved the original tweet text for reference.
- Prepared the dataset for exploratory analysis and NLP preprocessing.

### Missing Value Analysis

| Feature | Missing Values | Percentage |
|---|---:|---:|
| `id` | 0 | 0% |
| `keyword` | 61 | 0.80% |
| `location` | 2,534 | 33.29% |
| `text` | 0 | 0% |
| `target` | 0 | 0% |

Missing values in keyword and location were handled without removing records, preserving all 7,613 observations.

## 🔎 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the dataset, tweet characteristics, and relationships between textual features and disaster labels.

### Analysis Areas

- Target class distribution.
- Missing value analysis.
- Keyword frequency and relationship with target labels.
- Tweet word count distribution.
- Tweet character count distribution.
- Disaster and non-disaster tweet comparison.
- Sentiment analysis using VADER.
- Positive, negative, and neutral sentiment distribution across target classes.
- Identification of frequently occurring disaster-related keywords.

### Key EDA Insights

- Non-disaster tweets represent 57.03% of the dataset, while disaster tweets account for 42.97%.
- Some keywords are more frequently associated with disaster-related tweets, while others occur more frequently in non-disaster tweets.
- Most tweets contain approximately 10–20 words.
- Disaster tweets have an average character count of approximately 108, compared with 96 for non-disaster tweets.
- Tweet length alone is insufficient to distinguish disaster-related content.
- Disaster tweets show a higher proportion of negative sentiment than non-disaster tweets.

### 📷 EDA Screenshots

Add your actual notebook charts to the `screenshots/eda/` folder.

| Analysis | Screenshot |
|---|---|
| Target Distribution | `screenshots/eda/target_distribution.png` |
| Missing Values | `screenshots/eda/missing_values.png` |
| Keyword Analysis | `screenshots/eda/keyword_analysis.png` |
| Word Count Distribution | `screenshots/eda/word_count.png` |
| Character Count Distribution | `screenshots/eda/character_count.png` |
| Sentiment Analysis | `screenshots/eda/sentiment_analysis.png` |

Example:

```markdown
![Target Distribution](screenshots/eda/target_distribution.png)
```

## ✍️ 3. Text Preprocessing

Text preprocessing was performed to transform raw tweets into a cleaner format suitable for NLP models.

### Text Cleaning

- Converted text into lowercase.
- Removed URLs and HTML tags.
- Removed Twitter mentions and unnecessary symbols.
- Removed hashtag symbols while retaining meaningful words.
- Removed special characters.
- Normalized whitespace.
- Preserved meaningful words and numbers.

### Tokenization and Stopword Removal

- Split cleaned tweets into individual tokens.
- Removed common stopwords where required.
- Retained meaningful words associated with disaster-related events.
- Prepared tokens for subsequent NLP analysis.

The original `text` column was preserved, while cleaned text was used for model development.

## ⚙️ 4. Feature Engineering

Different feature extraction and embedding techniques were used for the traditional Machine Learning and Deep Learning approaches.

### A. TF-IDF Vectorization

- Converted tweet text into numerical feature vectors.
- Captured the importance of words across the dataset.
- Generated sparse textual representations.
- Combined TF-IDF features with VADER sentiment scores for Logistic Regression.

### B. VADER Sentiment Features

Used VADER to extract sentiment information from tweets.

Four sentiment features were generated:

- Positive sentiment score.
- Negative sentiment score.
- Neutral sentiment score.
- Compound sentiment score.

These features were combined with TF-IDF vectors to provide additional sentiment-related information to the traditional ML model.

### C. Word2Vec Embeddings

- Generated word embeddings using the Word2Vec approach.
- Represented words as dense numerical vectors.
- Captured semantic relationships between words.
- Used embedding sequences as inputs to LSTM and BiLSTM architectures.

### D. GloVe Embeddings

- Used pretrained GloVe word embeddings.
- Mapped vocabulary words to dense vector representations.
- Used pretrained word vectors to provide semantic representations.
- Prepared embedding sequences for the GloVe + LSTM model.

### Embedding Configuration

| Configuration | Value |
|---|---:|
| Vocabulary Size | 13,035 |
| Embedding Dimension | 100 |
| Maximum Sequence Length | 25 |
| GloVe Matched Words | 11,138 |
| GloVe Missing Words | 1,896 |
| GloVe Coverage | 85.45% |

## 🤖 5. Predictive Models

Five AI models were integrated using three different NLP approaches.

### 📊 Model 1 – Logistic Regression + TF-IDF + VADER

A traditional Machine Learning classification model combining textual features with sentiment information.

**Approach**
- Uses TF-IDF vectorization to represent tweet text.
- Extracts four sentiment features using VADER.
- Combines TF-IDF and sentiment features.
- Applies Logistic Regression for binary classification.
- Generates disaster predictions and prediction probabilities.

**Validation Performance**

| Metric | Score |
|---|---:|
| Accuracy | 81.35% |
| Precision | 83.76% |
| Recall | 70.18% |
| F1 Score | 76.37% |

### 🧠 Model 2 – Word2Vec + LSTM

A Deep Learning model that uses Word2Vec embeddings and Long Short-Term Memory networks to capture sequential patterns in tweet text.

**Approach**
- Uses Word2Vec embeddings for semantic word representation.
- Converts tweets into padded numerical sequences.
- Uses LSTM layers to learn sequential information.
- Performs binary classification of disaster-related tweets.

**Validation Performance**

| Metric | Score |
|---|---:|
| Accuracy | 79.78% |
| Precision | 81.34% |
| Recall | 68.65% |
| F1 Score | 74.46% |
| ROC-AUC | 0.8550 |

### 🔄 Model 3 – Word2Vec + BiLSTM

A Bidirectional LSTM architecture designed to learn contextual information from both forward and backward directions in a tweet sequence.

**Approach**
- Uses Word2Vec embeddings.
- Processes text sequences in both directions.
- Captures contextual information from preceding and following words.
- Classifies tweets into disaster and non-disaster categories.

**Validation Performance**

| Metric | Score |
|---|---:|
| Accuracy | 75.97% |
| Precision | 73.45% |
| Recall | 68.96% |
| F1 Score | 71.14% |
| ROC-AUC | 0.8066 |

### 📖 Model 4 – GloVe + LSTM

A Deep Learning architecture that combines pretrained GloVe word embeddings with LSTM networks.

**Approach**
- Uses pretrained GloVe embeddings for semantic representation.
- Converts tweets into numerical sequences.
- Uses LSTM layers to capture sequential relationships.
- Predicts whether a tweet describes a disaster event.

**Validation Performance**

| Metric | Score |
|---|---:|
| Accuracy | 80.70% |
| Precision | 78.75% |
| Recall | 75.38% |
| F1 Score | 77.03% |
| ROC-AUC | 0.8700 |

### 🤗 Model 5 – Hugging Face DistilBERT

Integrated a pretrained DistilBERT-based disaster classification model from Hugging Face.

**Pretrained Model:** [mahmad932/disaster-tweet-classifier](https://huggingface.co/mahmad932/disaster-tweet-classifier)

**Approach**
- Loads the pretrained tokenizer and sequence classification model.
- Tokenizes user-provided tweets.
- Applies truncation and padding.
- Generates classification logits.
- Converts logits into class probabilities using Softmax.
- Displays the predicted class and disaster probability.

**Example Prediction**

Input tweet:

> A massive earthquake destroyed several houses.

- Classification: Disaster
- Disaster Probability: 96.77%

*This is an example inference result, not a validation accuracy score.*

## 📊 6. Model Evaluation

The models were evaluated using classification metrics to understand their ability to identify disaster and non-disaster tweets.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Measures the proportion of correctly classified tweets |
| Precision | Measures how many predicted disaster tweets are actually disasters |
| Recall | Measures how many actual disaster tweets are correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression + VADER | 81.35% | 83.76% | 70.18% | 76.37% | — |
| Word2Vec + LSTM | 79.78% | 81.34% | 68.65% | 74.46% | 0.855 |
| Word2Vec + BiLSTM | 75.97% | 73.45% | 68.96% | 71.14% | 0.807 |
| GloVe + LSTM | 80.70% | 78.75% | 75.38% | 77.03% | 0.870 |
| Hugging Face DistilBERT | Pretrained inference | — | — | — | — |

*Note: Hugging Face DistilBERT was integrated for inference. Its independent validation metrics have not been included because a comparable evaluation result is not available.*

## 🖥️ 7. Streamlit Dashboard

Developed an interactive Streamlit application that brings all five classification models together in a single interface.

The dashboard allows users to enter custom tweets and compare predictions from traditional Machine Learning, Deep Learning, and Hugging Face models.

### Dashboard Features

- 📝 Enter custom tweets through an interactive text input area.
- 🚀 Classify tweets using five different AI models.
- 🤖 View individual model predictions.
- 📊 Display prediction probabilities.
- 🔍 Compare model outputs in a consolidated comparison table.
- 🗳️ Generate an overall classification using majority voting.
- 📈 Display disaster and non-disaster prediction summaries.
- 🧪 Use sample tweets to test different classification scenarios.
- 🎨 Interactive dark-themed interface with animated elements and loading effects.

### Models Available in the Dashboard

| No. | Model | Approach |
|---:|---|---|
| 1 | Logistic Regression + VADER | Traditional Machine Learning |
| 2 | Word2Vec + LSTM | Deep Learning |
| 3 | Word2Vec + BiLSTM | Deep Learning |
| 4 | GloVe + LSTM | Deep Learning |
| 5 | Hugging Face DistilBERT | Transformer-Based NLP |

### Majority Voting

The dashboard combines predictions from all five models to generate an overall classification.

- Each model contributes one prediction.
- The majority class is selected as the final result.
- Individual model predictions remain visible for comparison.
- The voting result provides an aggregated decision rather than relying on a single model.

## 📷 Dashboard Screenshots

Add your actual Streamlit dashboard screenshots to the `screenshots/dashboard/` folder.

### 1. Main Dashboard

![Main Dashboard](screenshots/dashboard/dashboard.png)

### 2. Tweet Input Interface

![Tweet Input](screenshots/dashboard/tweet_input.png)

### 3. Individual Model Predictions

![Model Predictions](screenshots/dashboard/model_predictions.png)

### 4. Model Comparison

![Model Comparison](screenshots/dashboard/model_comparison.png)

### 5. Majority Voting Result

![Majority Voting](screenshots/dashboard/majority_voting.png)

*Replace the screenshot paths with the actual filenames available in your repository.*

## 📁 Repository Structure

```text
Disaster-Tweet-Intelligence/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── disaster_tweets_preprocessed.csv
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression_sentiment.pkl
│   ├── word2vec_lstm.keras
│   ├── word2vec_bilstm.keras
│   ├── glove_lstm.keras
│   ├── keras_tokenizer.pkl
│   └── sequence_config.json
│
├── screenshots/
│   ├── eda/
│   │   ├── target_distribution.png
│   │   ├── missing_values.png
│   │   ├── keyword_analysis.png
│   │   ├── word_count.png
│   │   ├── character_count.png
│   │   └── sentiment_analysis.png
│   │
│   └── dashboard/
│       ├── video_thumbnail.png
│       ├── dashboard.png
│       ├── tweet_input.png
│       ├── model_predictions.png
│       ├── model_comparison.png
│       └── majority_voting.png
│
├── notebooks/
│   └── EDA and model development notebooks
│
├── app.py
├── requirements.txt
└── README.md
```

*Update this example to match your actual repository. Large datasets and model artifacts may be excluded from GitHub using `.gitignore` or stored separately.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/saayan-samanta/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

> Ensure that the required model artifacts and configuration files are available in the paths expected by the application.

> The Hugging Face model and tokenizer may be downloaded automatically on the first run. An internet connection may be required.

## 💼 8. Potential Applications

This project demonstrates how NLP and AI can be applied to social media text analysis.

- 🚨 **Disaster Information Identification:** Identify tweets that may describe disaster-related events.
- 📱 **Social Media Monitoring:** Analyze large volumes of social media text.
- 🔍 **Emergency Information Analysis:** Help identify potentially relevant disaster-related messages.
- 📊 **Text Classification:** Categorize unstructured text into meaningful classes.
- 🤖 **AI Model Comparison:** Compare different NLP architectures within a unified application.

*The system provides preliminary text classification and does not independently verify real-world incidents.*

## ⚠️ Project Notes & Limitations

- Model performance depends on tweet quality, language patterns, and contextual information.
- Sarcasm, slang, abbreviations, and metaphorical expressions can make classification challenging.
- The dataset contains a moderate class imbalance.
- Deep Learning models require appropriate tokenization and embedding configurations.
- Hugging Face prediction probabilities should not automatically be interpreted as calibrated confidence.
- A disaster classification does not confirm that an actual disaster has occurred.
- The project is a classification demonstration and should not be used as a standalone emergency alert system.

## 🔮 Future Improvements

- Fine-tune Transformer models on the disaster tweet dataset.
- Evaluate pretrained models using consistent validation metrics.
- Integrate real-time social media data for continuous monitoring.
- Extend classification support to multiple languages.
- Incorporate geolocation information to identify potentially affected regions.
- Develop automated alert mechanisms for relevant disaster-related posts.
- Improve contextual understanding of sarcasm and metaphorical expressions.
- Deploy the Streamlit dashboard to a cloud platform.

## 👨‍💻 Author

**Saayan Samanta**

*Aspiring Data Scientist | Python | Machine Learning | Deep Learning | NLP | Data Analytics*

- GitHub: [saayan-samanta](https://github.com/saayan-samanta)
- LinkedIn: [saayan-samanta-103788261](https://www.linkedin.com/in/saayan-samanta-103788261/)

---

## ⭐ Support This Project

If you find this project useful or interesting, please consider giving this repository a **star** ⭐ on GitHub!

<p align="center">
  <a href="https://github.com/saayan-samanta/YOUR_REPOSITORY">
    <img src="https://img.shields.io/badge/Star%20This%20Repository-GitHub-yellow?style=for-the-badge" alt="Star this repository">
  </a>
</p>

<p align="center">
  <b>Thanks for visiting! Happy Learning & Exploring AI 🚀</b>
</p>

<p align="center">
  <b>Turning Social Media Text into Meaningful AI Insights 🤖</b>
</p>
