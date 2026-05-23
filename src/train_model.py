"""
Model Training Module
Trains multiple ML models and selects the best performing one
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

from utils import setup_logging

logger = setup_logging()

class ModelTrainer:
    """Class to handle model training and selection"""
    
    def __init__(self, X, y):
        """
        Initialize ModelTrainer with features and target
        
        Parameters:
        X: feature matrix
        y: target vector
        """
        self.X = X
        self.y = y
        self.models = {}
        self.results = {}
        self.best_model = None
        
    def split_data(self, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        print(f"\nData Split Complete:")
        print(f"Training set: {self.X_train.shape}")
        print(f"Testing set: {self.X_test.shape}")
        print(f"Target distribution in training:\n{self.y_train.value_counts(normalize=True)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def define_models(self):
        """
        Define multiple machine learning models for comparison
        """
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'SVM': SVC(random_state=42, probability=True)
        }
        
        print(f"\nDefined {len(self.models)} models for training")
        return self.models
    
    def train_models(self):
        """
        Train all defined models and evaluate on test set
        """
        print("\n" + "="*50)
        print("TRAINING MODELS")
        print("="*50)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'roc_auc': roc_auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            if roc_auc:
                print(f"  ROC-AUC: {roc_auc:.4f}")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        return self.results
    
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """
        Perform hyperparameter tuning for the best model
        
        Parameters:
        model_name: name of the model to tune
        """
        print(f"\n" + "="*50)
        print(f"HYPERPARAMETER TUNING FOR {model_name}")
        print("="*50)
        
        if model_name == 'Random Forest':
            model = RandomForestClassifier(random_state=42, n_jobs=-1)
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif model_name == 'XGBoost':
            model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 1.0]
            }
        else:
            print(f"Hyperparameter tuning not configured for {model_name}")
            return None
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='roc_auc', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\nBest Parameters: {grid_search.best_params_}")
        print(f"Best CV Score: {grid_search.best_score_:.4f}")
        
        # Evaluate tuned model
        tuned_model = grid_search.best_estimator_
        y_pred = tuned_model.predict(self.X_test)
        y_pred_proba = tuned_model.predict_proba(self.X_test)[:, 1]
        
        print(f"\nTuned Model Performance on Test Set:")
        print(f"Accuracy: {accuracy_score(self.y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(self.y_test, y_pred):.4f}")
        print(f"Recall: {recall_score(self.y_test, y_pred):.4f}")
        print(f"F1-Score: {f1_score(self.y_test, y_pred):.4f}")
        print(f"ROC-AUC: {roc_auc_score(self.y_test, y_pred_proba):.4f}")
        
        return tuned_model
    
    def select_best_model(self):
        """
        Select the best performing model based on ROC-AUC score
        """
        # Find best model by ROC-AUC
        best_model_name = max(self.results, key=lambda x: self.results[x].get('roc_auc', 0))
        best_model_info = self.results[best_model_name]
        
        print("\n" + "="*50)
        print("BEST MODEL SELECTION")
        print("="*50)
        print(f"Best Model: {best_model_name}")
        print(f"ROC-AUC Score: {best_model_info['roc_auc']:.4f}")
        print(f"Accuracy: {best_model_info['accuracy']:.4f}")
        print(f"F1-Score: {best_model_info['f1_score']:.4f}")
        
        self.best_model = best_model_info['model']
        self.best_model_name = best_model_name
        
        return self.best_model, best_model_name
    
    def create_results_dataframe(self):
        """
        Create a formatted DataFrame with all model results
        """
        results_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Accuracy': [self.results[m]['accuracy'] for m in self.results],
            'Precision': [self.results[m]['precision'] for m in self.results],
            'Recall': [self.results[m]['recall'] for m in self.results],
            'F1-Score': [self.results[m]['f1_score'] for m in self.results],
            'ROC-AUC': [self.results[m].get('roc_auc', 0) for m in self.results],
            'CV Mean': [self.results[m]['cv_mean'] for m in self.results]
        })
        
        # Sort by ROC-AUC
        results_df = results_df.sort_values('ROC-AUC', ascending=False)
        
        return results_df
    
    def save_best_model(self, filename='best_model.pkl'):
        """
        Save the best model to disk
        """
        if self.best_model:
            filepath = f'models/{filename}'
            joblib.dump(self.best_model, filepath)
            print(f"\nBest model saved to {filepath}")
            
            # Also save the model name
            with open('models/best_model_name.txt', 'w') as f:
                f.write(self.best_model_name)
            
            return filepath
        else:
            print("No best model to save. Run select_best_model() first.")
            return None
