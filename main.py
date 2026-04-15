import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

class SpamDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=3000)
        self.nb_model = MultinomialNB()
        self.lr_model = LogisticRegression(random_state=42)
        self.stop_words = set(stopwords.words('english'))
        
    def download_nltk_data(self):
        """Download required NLTK data"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
    
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in self.stop_words]
        
        return ' '.join(tokens)
    
    def load_data(self, file_path):
        """Load and prepare the dataset"""
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_csv(file_path, sep='\t')
            
            print("Dataset Info:")
            print(df.info())
            print("\nFirst 5 rows:")
            print(df.head())
            
            # Handle different column names
            if 'message' in df.columns and 'label' in df.columns:
                df = df.rename(columns={'message': 'text', 'label': 'target'})
            elif 'v1' in df.columns and 'v2' in df.columns:
                df = df.rename(columns={'v1': 'target', 'v2': 'text'})
            
            # Convert target to binary (0 for ham, 1 for spam)
            if df['target'].dtype == 'object':
                df['target'] = df['target'].map({'ham': 0, 'spam': 1})
            
            print(f"\nClass distribution:")
            print(df['target'].value_counts())
            
            return df
        
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Preprocess text
        df['processed_text'] = df['text'].apply(self.preprocess_text)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            df['processed_text'], df['target'], 
            test_size=0.2, random_state=42, stratify=df['target']
        )
        
        # Vectorize text
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        return X_train_vec, X_test_vec, y_train, y_test, X_test
    
    def train_models(self, X_train, y_train):
        """Train both Naive Bayes and Logistic Regression models"""
        print("Training Naive Bayes model...")
        self.nb_model.fit(X_train, y_train)
        
        print("Training Logistic Regression model...")
        self.lr_model.fit(X_train, y_train)
        
        print("Models trained successfully!")
    
    def evaluate_models(self, X_test, y_test, X_test_original):
        """Evaluate both models and compare performance"""
        # Predictions
        nb_pred = self.nb_model.predict(X_test)
        lr_pred = self.lr_model.predict(X_test)
        
        # Accuracy scores
        nb_acc = accuracy_score(y_test, nb_pred)
        lr_acc = accuracy_score(y_test, lr_pred)
        
        print(f"\nModel Performance Comparison:")
        print(f"Naive Bayes Accuracy: {nb_acc:.4f}")
        print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
        
        # Detailed classification reports
        print(f"\nNaive Bayes Classification Report:")
        print(classification_report(y_test, nb_pred, target_names=['Ham', 'Spam']))
        
        print(f"\nLogistic Regression Classification Report:")
        print(classification_report(y_test, lr_pred, target_names=['Ham', 'Spam']))
        
        # Create confusion matrices
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Naive Bayes confusion matrix
        nb_cm = confusion_matrix(y_test, nb_pred)
        sns.heatmap(nb_cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], ax=axes[0])
        axes[0].set_title(f'Naive Bayes Confusion Matrix\nAccuracy: {nb_acc:.4f}')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Logistic Regression confusion matrix
        lr_cm = confusion_matrix(y_test, lr_pred)
        sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'], ax=axes[1])
        axes[1].set_title(f'Logistic Regression Confusion Matrix\nAccuracy: {lr_acc:.4f}')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return nb_acc, lr_acc
    
    def predict_message(self, message, model='nb'):
        """Predict if a single message is spam or not"""
        processed_message = self.preprocess_text(message)
        message_vec = self.vectorizer.transform([processed_message])
        
        if model.lower() == 'nb':
            prediction = self.nb_model.predict(message_vec)[0]
            proba = self.nb_model.predict_proba(message_vec)[0]
        elif model.lower() == 'lr':
            prediction = self.lr_model.predict(message_vec)[0]
            proba = self.lr_model.predict_proba(message_vec)[0]
        else:
            raise ValueError("Model must be 'nb' or 'lr'")
        
        result = {
            'message': message,
            'prediction': 'Spam' if prediction == 1 else 'Ham',
            'confidence': max(proba),
            'spam_probability': proba[1]
        }
        
        return result
    
    def save_models(self, directory='models'):
        """Save trained models and vectorizer"""
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        with open(f'{directory}/vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        with open(f'{directory}/nb_model.pkl', 'wb') as f:
            pickle.dump(self.nb_model, f)
        
        with open(f'{directory}/lr_model.pkl', 'wb') as f:
            pickle.dump(self.lr_model, f)
        
        print(f"Models saved to {directory}/")
    
    def load_models(self, directory='models'):
        """Load pre-trained models and vectorizer"""
        with open(f'{directory}/vectorizer.pkl', 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        with open(f'{directory}/nb_model.pkl', 'rb') as f:
            self.nb_model = pickle.load(f)
        
        with open(f'{directory}/lr_model.pkl', 'rb') as f:
            self.lr_model = pickle.load(f)
        
        print(f"Models loaded from {directory}/")

def main():
    # Initialize the spam detector
    detector = SpamDetector()
    
    # Download NLTK data
    detector.download_nltk_data()
    
    # Load dataset (you'll need to provide a dataset file)
    # Common datasets: spam.csv, SMSSpamCollection
    data_file = "spam.csv"  # Replace with your dataset file
    
    if not os.path.exists(data_file):
        print(f"Dataset file '{data_file}' not found!")
        print("Please place your spam dataset in the same directory as this script.")
        print("Common datasets:")
        print("- spam.csv (Kaggle SMS Spam Collection)")
        print("- SMSSpamCollection (UCI SMS Spam Collection)")
        return
    
    # Load and prepare data
    df = detector.load_data(data_file)
    if df is None:
        return
    
    # Prepare features
    X_train, X_test, y_train, y_test, X_test_original = detector.prepare_features(df)
    
    # Train models
    detector.train_models(X_train, y_train)
    
    # Evaluate models
    nb_acc, lr_acc = detector.evaluate_models(X_test, y_test, X_test_original)
    
    # Save models
    detector.save_models()
    
    # Interactive prediction
    print("\n" + "="*50)
    print("SPAM DETECTOR - Interactive Mode")
    print("="*50)
    
    while True:
        message = input("\nEnter a message to classify (or 'quit' to exit): ")
        if message.lower() == 'quit':
            break
        
        # Predict with both models
        nb_result = detector.predict_message(message, 'nb')
        lr_result = detector.predict_message(message, 'lr')
        
        print(f"\nMessage: {message}")
        print(f"Naive Bayes: {nb_result['prediction']} (Confidence: {nb_result['confidence']:.4f})")
        print(f"Logistic Regression: {lr_result['prediction']} (Confidence: {lr_result['confidence']:.4f})")

if __name__ == "__main__":
    main()
