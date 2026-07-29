import pandas as pd

df = pd.read_csv("https://raw.githubusercontent.com/lutzhamel/fake-news/refs/heads/master/data/fake_or_real_news.csv")

print(df.head())

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

# cache stopwords set for efficiency
stop_words = set(stopwords.words('english'))

def clean_text(text):
	text = text.lower()
	text = re.sub(r"[^a-zA-Z0-9]", " ", text)
	tokens = word_tokenize(text)
	tokens = [word for word in tokens if word not in stop_words]
	return " ".join(tokens)

df['cleaned_text'] = df['text'].apply(clean_text)

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label'].map({'REAL': 0, 'FAKE': 1})

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

def predict_news(news_text):
	cleaned_text = clean_text(news_text)
	vectorized_text = vectorizer.transform([cleaned_text])
	prediction = model.predict(vectorized_text)
	# model maps: REAL -> 0, FAKE -> 1 (see y mapping), so 1 => FAKE
	return "FAKE" if prediction[0] == 1 else "REAL"

news_sample = "The economy is expected to grow by 3% next year."
prediction = predict_news(news_sample)
print(f"The news '{news_sample}' is predicted to be: {prediction}")