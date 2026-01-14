import pandas as pd
import joblib
import nltk
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Setup NLTK
nltk.download('stopwords')
nltk.download('wordnet')

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def train_and_save():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'stress_data.csv')
    model_path = os.path.join(base_dir, 'model', 'stress_model.pkl')

    print(f"Loading dataset from {data_path}...")
    if not os.path.exists(data_path):
        print("Error: Dataset not found!")
        return

    df = pd.read_csv(data_path)
    print(f"Dataset loaded accurately: {len(df)} rows.")
    
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    print("Training pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', LogisticRegression())
    ])
    
    pipeline.fit(df['clean_text'], df['label'])
    
    # Save the model
    print(f"Saving model to {model_path}...")
    dir_name = os.path.dirname(model_path)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    joblib.dump(pipeline, model_path)
    print("Done!")

if __name__ == "__main__":
    train_and_save()
