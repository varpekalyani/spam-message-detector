# 📩 Spam Message Detector

A Machine Learning project that classifies SMS or Email messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and Scikit-learn.

## 🚀 Features

- Detects Spam and Ham messages
- Text preprocessing (lowercasing, tokenization, stopword removal)
- TF-IDF feature extraction
- Machine Learning classification
- Confidence score visualization
- Interactive web interface using Streamlit

## 📂 Dataset

- **Dataset:** SMS Spam Collection Dataset
- **Source:** UCI Machine Learning Repository
- **Total Messages:** 5,572
- **Classes:**
  - Ham (Legitimate)
  - Spam (Unwanted)

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit
- Pickle

## 🔄 Workflow

1. Load the SMS Spam Collection dataset.
2. Preprocess text:
   - Convert to lowercase
   - Remove punctuation
   - Remove stopwords
   - Tokenize text
3. Convert text into TF-IDF vectors.
4. Split data into training and testing sets.
5. Train a Machine Learning model.
6. Evaluate using Accuracy, Precision, Recall, and F1-score.
7. Save the trained model and vectorizer.
8. Deploy using Streamlit.

## 📊 Model Performance

- Accuracy: XX%
- Precision: XX%
- Recall: XX%
- F1-score: XX%

(Update these values with your actual results.)

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/spam-message-detector.git
cd spam-message-detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📷 Screenshot

(Add a screenshot of your Streamlit app here.)

## 📌 Future Improvements

- Bulk CSV prediction
- Email attachment analysis
- Deep Learning (LSTM/BERT)
- Deployment on Streamlit Cloud

## 👩‍💻 Author

**Kalyani Varpe**