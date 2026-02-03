import pandas as pd
import numpy as np
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class BengaliTextPreprocessor:
    """Preprocessor for Bengali text data"""
    
    def __init__(self):
        # Bengali stop words (partial list)
        self.bengali_stopwords = set([
            'আমি', 'আমার', 'তুমি', 'তোমার', 'সে', 'তার', 'এই', 'একটি', 'কিন্তু', 'এবং',
            'বা', 'যদি', 'তবে', 'যেমন', 'হয়ে', 'হয়েছে', 'হয়', 'নয়', 'কি', 'কী', 'কে',
            'থেকে', 'সাথে', 'জন্য', 'আর', 'ও', 'কিছু', 'সব', 'কোনো', 'এটা', 'ওটা', 'সেটা'
        ])
    
    def clean_text(self, text):
        """Clean Bengali text"""
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        
        # Remove emojis and special characters (keep Bengali characters)
        text = re.sub(r'[^\u0980-\u09FF\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_bengali(self, text):
        """Simple tokenizer for Bengali text"""
        return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove Bengali stopwords"""
        return [token for token in tokens if token not in self.bengali_stopwords]
    
    def preprocess(self, text):
        """Full preprocessing pipeline"""
        text = self.clean_text(text)
        tokens = self.tokenize_bengali(text)
        tokens = self.remove_stopwords(tokens)
        return ' '.join(tokens)

class DataGenerator:
    """Generate training, validation, and test data"""
    
    def __init__(self, data_path='depression_detection.csv'):
        self.data_path = data_path
        self.preprocessor = BengaliTextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9
        )
    
    def load_and_preprocess(self):
        """Load and preprocess the dataset"""
        # Load data
        df = pd.read_csv(self.data_path)
        print(f"Dataset loaded: {df.shape[0]} samples")
        
        # Display class distribution
        print("\nClass distribution:")
        print(df['classes'].value_counts())
        print(f"Depression rate: {(df['classes'].mean() * 100):.1f}%")
        
        # Apply preprocessing
        print("\nPreprocessing text...")
        df['cleaned_text'] = df['TEXT'].apply(self.preprocessor.preprocess)
        
        # Display sample before/after
        print("\nSample original text:")
        print(df['TEXT'].iloc[0][:100], "...")
        print("\nSample cleaned text:")
        print(df['cleaned_text'].iloc[0][:100], "...")
        
        # Split data
        X = df['cleaned_text']
        y = df['classes']
        
        # Split into train, validation, and test sets
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
        )
        
        print(f"\nData split:")
        print(f"Train: {X_train.shape[0]} samples")
        print(f"Validation: {X_val.shape[0]} samples")
        print(f"Test: {X_test.shape[0]} samples")
        
        # Fit and transform TF-IDF
        print("\nFitting TF-IDF vectorizer...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_val_tfidf = self.vectorizer.transform(X_val)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        # Save vectorizer for later use
        with open('tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print("TF-IDF vectorizer saved!")
        
        # Save processed data
        processed_data = {
            'X_train': X_train_tfidf,
            'X_val': X_val_tfidf,
            'X_test': X_test_tfidf,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'text_train': X_train,
            'text_test': X_test,
            'original_text_test': df.loc[X_test.index, 'TEXT'].tolist()
        }
        
        with open('processed_data.pkl', 'wb') as f:
            pickle.dump(processed_data, f)
        
        print("\nData preprocessing completed and saved!")
        
        return processed_data

if __name__ == "__main__":
    # Generate and save processed data
    print("="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    generator = DataGenerator()
    data = generator.load_and_preprocess()
    print("\nData generation complete!")