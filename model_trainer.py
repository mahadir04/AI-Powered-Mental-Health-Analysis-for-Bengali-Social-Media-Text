import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class DepressionDetectionModels:
    """Train and save models for depression detection"""
    
    def __init__(self):
        self.models = {}
        self.model_names = ['XGBoost', 'RandomForest']
        
    def load_data(self):
        """Load processed data"""
        with open('processed_data.pkl', 'rb') as f:
            data = pickle.load(f)
        
        return data
    
    def train_models(self):
        """Train all models"""
        print("Loading data...")
        data = self.load_data()
        
        X_train = data['X_train']
        X_val = data['X_val']
        y_train = data['y_train']
        y_val = data['y_val']
        
        # Convert sparse matrix to array if needed
        if hasattr(X_train, 'toarray'):
            X_train = X_train.toarray()
            X_val = X_val.toarray()
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Validation data shape: {X_val.shape}")
        
        # 1. XGBoost Model
        print("\n" + "="*50)
        print("Training XGBoost model...")
        xgb_model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        xgb_model.fit(X_train, y_train)
        self.models['XGBoost'] = xgb_model
        
        # Predict on validation set
        y_pred_xgb = xgb_model.predict(X_val)
        accuracy_xgb = accuracy_score(y_val, y_pred_xgb)
        print(f"XGBoost Validation Accuracy: {accuracy_xgb:.4f}")
        
        # 2. Random Forest Model
        print("\n" + "="*50)
        print("Training Random Forest model...")
        rf_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        rf_model.fit(X_train, y_train)
        self.models['RandomForest'] = rf_model
        
        # Predict on validation set
        y_pred_rf = rf_model.predict(X_val)
        accuracy_rf = accuracy_score(y_val, y_pred_rf)
        print(f"Random Forest Validation Accuracy: {accuracy_rf:.4f}")
        
        # Save models
        self.save_models()
        
        return self.models
    
    def save_models(self):
        """Save trained models"""
        for name, model in self.models.items():
            filename = f'{name.lower().replace(" ", "_")}_model.pkl'
            joblib.dump(model, filename)
            print(f"Model saved: {filename}")
        
        print("\nAll models saved successfully!")
    
    def get_validation_results(self):
        """Get detailed validation results"""
        data = self.load_data()
        X_val = data['X_val']
        y_val = data['y_val']
        
        if hasattr(X_val, 'toarray'):
            X_val = X_val.toarray()
        
        results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_val)
            accuracy = accuracy_score(y_val, y_pred)
            report = classification_report(y_val, y_pred, output_dict=True)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1_score': report['weighted avg']['f1-score']
            }
            
            print(f"\n{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {report['weighted avg']['precision']:.4f}")
            print(f"Recall: {report['weighted avg']['recall']:.4f}")
            print(f"F1-Score: {report['weighted avg']['f1-score']:.4f}")
        
        return results

if __name__ == "__main__":
    # Train and save models
    trainer = DepressionDetectionModels()
    models = trainer.train_models()
    
    # Get validation results
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    results = trainer.get_validation_results()