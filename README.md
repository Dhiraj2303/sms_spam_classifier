# SMS Spam Classifier

Classifies SMS messages as Spam or Not Spam using NLP and machine learning.

## Dataset
SMS Spam Collection (Kaggle / UCI) – 5,572 messages; 403 duplicates removed, leaving 5,169.
Imbalanced: about 87% ham, 13% spam.

## Steps
1. Data cleaning – removed empty columns and duplicates
2. EDA – class balance and message length (spam is ~2x longer)
3. Text preprocessing – lowercase, remove punctuation and stopwords, Porter stemming (NLTK)
4. TF-IDF vectorization (3,000 features), stratified 80/20 train-test split
5. Trained and compared Naive Bayes, Logistic Regression and Random Forest
6. Evaluated with accuracy, precision, recall, F1 and a confusion matrix
7. Saved the model with pickle and built a Streamlit web app

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.971 | 0.990 | 0.779 | 0.872 |
| Logistic Regression | 0.962 | 1.000 | 0.702 | 0.825 |
| Random Forest | 0.975 | 0.973 | 0.824 | 0.893 |

Chose Naive Bayes for its near-perfect precision (real messages are almost never marked as spam) and fast training.

## Tech
Python, Pandas, NLTK, Scikit-learn, Matplotlib, Seaborn, Streamlit

## Run
pip install pandas scikit-learn nltk streamlit
streamlit run app.py
