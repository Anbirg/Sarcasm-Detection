# Sarcasm-Detection
Comparison of traditional ML and deep learning models for sarcasm detection in text.
# Sarcasm Detection

## 📌 Project Overview

This project focuses on sarcasm detection in news headlines using Natural Language Processing (NLP).  
The goal is to compare traditional machine learning models and a deep learning approach for binary text classification.

## 📂 Repository Structure

- `SarcasmDetection.ipynb` — main notebook with text preprocessing, model training, evaluation, and comparison.

## 🛠️ Tools & Technologies

- Python
- pandas
- NumPy
- scikit-learn
- TensorFlow / Keras
- Gensim
- TF-IDF
- Word2Vec
- LSTM

## 🧠 Project Workflow

1. Loaded and prepared the sarcasm headlines dataset.
2. Cleaned and preprocessed text data.
3. Converted text into numerical features using TF-IDF.
4. Trained and compared several traditional ML models:
   - Logistic Regression
   - Random Forest
   - Naive Bayes
5. Applied dimensionality reduction using Truncated SVD.
6. Built an LSTM model with Word2Vec embeddings.
7. Compared models using F1-score and classification reports.

## 🔑 Key Insights

- Traditional machine learning models performed better than the LSTM model on this short-text classification task.
- Naive Bayes and Logistic Regression showed the strongest results among the tested models.
- TF-IDF features were effective for sarcasm detection in short news headlines.
- The LSTM model underperformed, likely because the dataset consists of short texts where simple lexical patterns are highly informative.

## 📊 Results

The best-performing traditional ML models achieved around **0.78–0.79 accuracy**, while the LSTM model showed a lower F1-score.  
This demonstrates that simpler NLP approaches can be very competitive for short-text classification tasks.

## 🚀 Future Improvements

- Add more detailed exploratory data analysis.
- Tune hyperparameters for all models.
- Use pre-trained embeddings such as GloVe or FastText.
- Try transformer-based models such as BERT.
- Add confusion matrix and error analysis.
- Improve deep learning architecture and training strategy.

## 📁 Dataset

The project uses a sarcasm headlines dataset for binary classification of news headlines.
