import pickle
import joblib
import numpy as np
import re
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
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

class ModelEvaluator:
    """Evaluate models on test data and make predictions"""
    
    def __init__(self):
        self.data = None
        self.models = {}
        self.vectorizer = None
        self.preprocessor = BengaliTextPreprocessor()
    
    def load_resources(self):
        """Load all necessary resources"""
        print("="*60)
        print("LOADING RESOURCES")
        print("="*60)
        
        try:
            # Check if files exist
            required_files = ['processed_data.pkl', 'tfidf_vectorizer.pkl', 
                            'xgboost_model.pkl', 'randomforest_model.pkl']
            
            missing_files = []
            for file in required_files:
                if not os.path.exists(file):
                    missing_files.append(file)
            
            if missing_files:
                print(f"❌ Missing files: {missing_files}")
                print("Please run data_generate.py and model_train.py first!")
                return False
            
            # Load processed data
            with open('processed_data.pkl', 'rb') as f:
                self.data = pickle.load(f)
            print("✓ Processed data loaded")
            
            # Load TF-IDF vectorizer
            with open('tfidf_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            print("✓ TF-IDF vectorizer loaded")
            
            # Load trained models with proper name mapping
            model_mappings = {
                'xgboost_model.pkl': 'XGBoost',
                'randomforest_model.pkl': 'RandomForest'
            }
            
            for model_file, model_name in model_mappings.items():
                if os.path.exists(model_file):
                    self.models[model_name] = joblib.load(model_file)
                    print(f"✓ {model_name} model loaded")
                else:
                    print(f"⚠ {model_file} not found")
            
            print(f"\n✓ Loaded {len(self.models)} models: {list(self.models.keys())}")
            return True
            
        except Exception as e:
            print(f"\n❌ Error loading resources: {e}")
            print("Please run data_generate.py and model_train.py first!")
            return False
    
    def get_available_models(self):
        """Get list of available models"""
        return list(self.models.keys())
    
    def find_model_by_name(self, model_name):
        """Find model by name (case-insensitive)"""
        model_name_lower = model_name.lower()
        for available_name in self.models.keys():
            if available_name.lower() == model_name_lower:
                return available_name
        return None
    
    def evaluate_models(self):
        """Evaluate all models on test set"""
        if self.data is None:
            print("Please load resources first!")
            return None
        
        X_test = self.data['X_test']
        y_test = self.data['y_test']
        text_test = self.data['text_test']
        
        if hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        results = {}
        
        print("\n" + "="*60)
        print("MODEL EVALUATION ON TEST SET")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\n{'='*40}")
            print(f"Evaluating {name}...")
            print('='*40)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            if y_prob is not None:
                auc = roc_auc_score(y_test, y_prob)
            else:
                auc = None
            
            # Store results
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'predictions': y_pred,
                'probabilities': y_prob
            }
            
            # Print results
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            if auc:
                print(f"AUC-ROC: {auc:.4f}")
            
            # Classification report
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=['Not Depressed', 'Depressed']))
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            print("Confusion Matrix:")
            print(cm)
            print(f"True Negatives (Not Depressed correctly predicted): {cm[0][0]}")
            print(f"False Positives (Not Depressed predicted as Depressed): {cm[0][1]}")
            print(f"False Negatives (Depressed predicted as Not Depressed): {cm[1][0]}")
            print(f"True Positives (Depressed correctly predicted): {cm[1][1]}")
            
            # Plot confusion matrix
            self.plot_confusion_matrix(cm, name)
        
        # Compare models
        self.compare_models(results)
        
        return results
    
    def plot_confusion_matrix(self, cm, model_name):
        """Plot confusion matrix for a model"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Depressed', 'Depressed'],
                   yticklabels=['Not Depressed', 'Depressed'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{model_name.lower()}.png', dpi=300)
        plt.show()
    
    def compare_models(self, results):
        """Compare performance of all models"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        comparison_df = pd.DataFrame(results).T
        # Keep only numeric columns
        numeric_cols = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        available_cols = [col for col in numeric_cols if col in comparison_df.columns]
        comparison_df = comparison_df[available_cols]
        
        print("\nPerformance Comparison:")
        print(comparison_df.round(4))
        
        # Visualize comparison
        self.plot_model_comparison(comparison_df)
        
        # Determine best model based on accuracy and F1-score
        if 'accuracy' in comparison_df.columns and 'f1_score' in comparison_df.columns:
            comparison_df['avg_score'] = comparison_df[['accuracy', 'f1_score']].mean(axis=1)
            best_model = comparison_df['avg_score'].idxmax()
            best_score = comparison_df.loc[best_model, 'avg_score']
            
            print(f"\n🎯 Best Model: {best_model} (Average Score: {best_score:.4f})")
            return best_model
        else:
            print("\n⚠ Cannot determine best model - missing metrics")
            return None
    
    def plot_model_comparison(self, comparison_df):
        """Plot model performance comparison"""
        # Only plot columns that exist
        available_metrics = [col for col in ['accuracy', 'precision', 'recall', 'f1_score'] 
                           if col in comparison_df.columns]
        
        if not available_metrics:
            print("No metrics available for plotting")
            return
        
        num_metrics = len(available_metrics)
        n_rows = min(2, (num_metrics + 1) // 2)
        n_cols = min(2, num_metrics)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10))
        if n_rows * n_cols == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
        
        for i, metric in enumerate(available_metrics):
            if i < len(axes):
                ax = axes[i]
                bars = ax.bar(range(len(comparison_df)), comparison_df[metric], 
                             color=colors[:len(comparison_df)], edgecolor='black')
                ax.set_title(f'Model {metric.capitalize()} Comparison', fontsize=14, fontweight='bold')
                ax.set_ylabel(metric.capitalize(), fontsize=12)
                ax.set_xlabel('Model', fontsize=12)
                ax.set_xticks(range(len(comparison_df)))
                ax.set_xticklabels(comparison_df.index, fontsize=11)
                ax.set_ylim([0, 1.05])
                ax.grid(axis='y', linestyle='--', alpha=0.7)
                
                # Add value labels on bars
                for j, v in enumerate(comparison_df[metric]):
                    ax.text(j, v + 0.01, f'{v:.3f}', ha='center', fontsize=11, fontweight='bold')
        
        # Hide empty subplots
        for i in range(len(available_metrics), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_new_text(self, text, model_name='XGBoost'):
        """Predict depression for new text"""
        if not self.models:
            print("No models loaded!")
            return None
        
        # Find model (case-insensitive)
        actual_model_name = self.find_model_by_name(model_name)
        if actual_model_name is None:
            print(f"Model '{model_name}' not found. Available models: {self.get_available_models()}")
            # Use the first available model
            actual_model_name = list(self.models.keys())[0]
            print(f"Using default model: {actual_model_name}")
        
        # Preprocess text
        cleaned_text = self.preprocessor.preprocess(text)
        
        # Transform using TF-IDF
        text_tfidf = self.vectorizer.transform([cleaned_text])
        
        # Make prediction
        model = self.models[actual_model_name]
        prediction = model.predict(text_tfidf)[0]
        probability = model.predict_proba(text_tfidf)[0] if hasattr(model, 'predict_proba') else None
        
        # Get class label
        label = 'Depressed' if prediction == 1 else 'Not Depressed'
        
        # Create result dictionary
        result = {
            'text': text,
            'cleaned_text': cleaned_text,
            'prediction': int(prediction),
            'label': label,
            'model': actual_model_name
        }
        
        if probability is not None:
            result['probability_depressed'] = float(probability[1])
            result['probability_not_depressed'] = float(probability[0])
            result['confidence'] = max(probability) * 100
        
        return result
    
    def analyze_misclassified(self, model_name='XGBoost'):
        """Analyze misclassified samples"""
        if not self.models:
            print("No models loaded!")
            return None
        
        # Find model (case-insensitive)
        actual_model_name = self.find_model_by_name(model_name)
        if actual_model_name is None:
            print(f"Model '{model_name}' not found. Available models: {self.get_available_models()}")
            # Use the first available model
            actual_model_name = list(self.models.keys())[0]
            print(f"Using default model: {actual_model_name}")
        
        X_test = self.data['X_test']
        y_test = self.data['y_test']
        text_test = self.data['text_test']
        
        if hasattr(X_test, 'toarray'):
            X_test = X_test.toarray()
        
        model = self.models[actual_model_name]
        y_pred = model.predict(X_test)
        
        # Find misclassified indices
        misclassified_idx = np.where(y_test != y_pred)[0]
        
        print(f"\n{actual_model_name} Misclassified Samples: {len(misclassified_idx)}/{len(y_test)}")
        print(f"Misclassification Rate: {(len(misclassified_idx)/len(y_test)*100):.1f}%")
        
        misclassified_samples = []
        print("\n" + "="*80)
        print("MISCLASSIFIED SAMPLE ANALYSIS")
        print("="*80)
        
        # Show first 5 misclassified samples
        for i, idx in enumerate(misclassified_idx[:5]):
            if hasattr(text_test, 'iloc'):
                text_sample = text_test.iloc[idx]
            else:
                text_sample = text_test[idx] if idx < len(text_test) else f"Sample {idx}"
            
            sample = {
                'sample_id': idx,
                'actual': 'Depressed' if y_test.iloc[idx] == 1 else 'Not Depressed',
                'predicted': 'Depressed' if y_pred[idx] == 1 else 'Not Depressed',
                'text': str(text_sample)[:150] + "..." if len(str(text_sample)) > 150 else str(text_sample)
            }
            misclassified_samples.append(sample)
            
            print(f"\n📝 Sample {i+1} (ID: {idx}):")
            print(f"   Actual: {sample['actual']}")
            print(f"   Predicted: {sample['predicted']}")
            print(f"   Text: {sample['text']}")
            print("-"*40)
        
        return misclassified_samples
    
    def run_interactive_test(self):
        """Run interactive testing with user input"""
        print("\n" + "="*60)
        print("INTERACTIVE TESTING MODE")
        print("="*60)
        print("Enter Bengali text to analyze for depression indicators.")
        print("Type 'exit' to quit.\n")
        
        # Let user choose model
        available_models = self.get_available_models()
        if len(available_models) > 1:
            print(f"Available models: {available_models}")
            model_choice = input(f"Choose model (default: {available_models[0]}): ").strip()
            if not model_choice:
                model_choice = available_models[0]
        else:
            model_choice = available_models[0]
        
        while True:
            text = input("\nEnter Bengali text: ").strip()
            
            if text.lower() == 'exit':
                print("Exiting interactive mode...")
                break
            
            if not text:
                print("Please enter some text!")
                continue
            
            result = self.predict_new_text(text, model_choice)
            if result:
                print("\n" + "-"*40)
                print("Analysis Results:")
                print("-"*40)
                print(f"Model: {result['model']}")
                print(f"Prediction: {result['label']}")
                if 'probability_depressed' in result:
                    print(f"Depression Probability: {result['probability_depressed']:.2%}")
                    print(f"Confression: {result['confidence']:.1f}%")
                print(f"\nOriginal Text: {text[:100]}...")
                print(f"Cleaned Text: {result['cleaned_text'][:100]}...")
            else:
                print("Could not make prediction.")

if __name__ == "__main__":
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load resources
    if not evaluator.load_resources():
        exit(1)
    
    # Show available models
    print(f"\nAvailable models: {evaluator.get_available_models()}")
    
    # Evaluate models
    results = evaluator.evaluate_models()
    
    # Analyze misclassified samples
    print("\n" + "="*80)
    print("MISCLASSIFIED SAMPLE ANALYSIS")
    print("="*80)
    misclassified = evaluator.analyze_misclassified('XGBoost')
    
    # Test with predefined samples
    print("\n" + "="*80)
    print("PREDEFINED TEST SAMPLES")
    print("="*80)
    
    test_samples = [
        "আমার মন খুব খারাপ লাগছে, কিছুই ভাল লাগে না, জীবন অর্থহীন মনে হচ্ছে",
        "আজকের দিনটি খুব সুন্দর কাটল, সবাই মিলে অনেক আনন্দ করলাম, প্রকৃতিও খুব সুন্দর ছিল",
        "কিছুই আর ভাল লাগে না, সারাদিন ঘরে শুয়ে থাকি, কাউকে দেখতে ইচ্ছে করে না",
        "নতুন একটা কাজ শুরু করেছি, অনেক উৎসাহ নিয়ে কাজ করছি, ভবিষ্যৎ নিয়ে অনেক পরিকল্পনা আছে",
        "রাতে ঘুম আসে না, সবসময় দুঃচিন্তা করি, নিজেকে একা মনে হয়",
        "পরিবারের সাথে সময় কাটালাম, ভালো খাবার খেলাম, হাসিখুশি দিন কাটল",
        "আমি ব্যর্থ, আমি কিছুই পারি না, সবাই আমাকে ছেড়ে চলে যাবে"
    ]
    
    sample_labels = [
        "Depressed (obvious)",
        "Not Depressed (happy)",
        "Depressed (lethargic)",
        "Not Depressed (motivated)",
        "Depressed (insomnia, anxiety)",
        "Not Depressed (family time)",
        "Depressed (low self-esteem)"
    ]
    
    for i, (sample, label) in enumerate(zip(test_samples, sample_labels), 1):
        result = evaluator.predict_new_text(sample)
        if result:
            print(f"\nSample {i} [{label}]:")
            print(f"Text: {sample[:80]}...")
            print(f"Model: {result['model']}")
            print(f"Prediction: {result['label']}")
            if 'probability_depressed' in result:
                print(f"Depression Probability: {result['probability_depressed']:.2%}")
                print(f"Confidence: {result['confidence']:.1f}%")
        else:
            print(f"\nSample {i} [{label}]:")
            print(f"Text: {sample[:80]}...")
            print("Could not make prediction")
        print("-"*60)
    
    # Optionally run interactive testing
    run_interactive = input("\nRun interactive testing? (y/n): ").lower()
    if run_interactive == 'y':
        evaluator.run_interactive_test()
    
    print("\n✅ Evaluation completed!")