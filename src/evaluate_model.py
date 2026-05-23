"""
Model Evaluation Module
Comprehensive evaluation of the best model with visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve
)
from sklearn.model_selection import learning_curve
import joblib
import warnings
warnings.filterwarnings('ignore')

from utils import setup_logging

logger = setup_logging()

# Set style for plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ModelEvaluator:
    """Class to handle comprehensive model evaluation"""
    
    def __init__(self, model, X_train, X_test, y_train, y_test):
        """
        Initialize evaluator with model and data
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        # Make predictions
        self.y_pred = model.predict(X_test)
        self.y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
    def plot_confusion_matrix(self, save_path='visuals/confusion_matrix.png'):
        """
        Plot and save confusion matrix
        """
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Disease', 'Disease'],
                    yticklabels=['No Disease', 'Disease'])
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title('Confusion Matrix - Heart Disease Prediction', fontsize=14, fontweight='bold')
        
        # Add annotations
        total = np.sum(cm)
        accuracy = (cm[0,0] + cm[1,1]) / total
        ax.text(0.5, -0.15, f'Accuracy: {accuracy:.2%}', 
                transform=ax.transAxes, ha='center', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to {save_path}")
        
        # Print interpretation
        tn, fp, fn, tp = cm.ravel()
        print("\nConfusion Matrix Interpretation:")
        print(f"True Negatives (correctly predicted no disease): {tn}")
        print(f"True Positives (correctly predicted disease): {tp}")
        print(f"False Negatives (missed disease cases): {fn}")
        print(f"False Positives (false alarms): {fp}")
        
        return cm
    
    def plot_roc_curve(self, save_path='visuals/roc_curve.png'):
        """
        Plot and save ROC curve
        """
        if self.y_pred_proba is None:
            print("ROC curve not available for this model")
            return None
        
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        ax.fill_between(fpr, tpr, alpha=0.2, color='orange')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
        ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
        ax.set_title('ROC Curve - Heart Disease Prediction', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Add text with AUC value
        ax.text(0.6, 0.2, f'AUC = {roc_auc:.3f}', 
                fontsize=12, bbox=dict(boxstyle="round", facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ROC curve saved to {save_path}")
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        
        return fpr, tpr, roc_auc
    
    def plot_precision_recall_curve(self, save_path='visuals/precision_recall_curve.png'):
        """
        Plot and save precision-recall curve
        """
        if self.y_pred_proba is None:
            print("Precision-Recall curve not available for this model")
            return None
        
        precision, recall, thresholds = precision_recall_curve(self.y_test, self.y_pred_proba)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(recall, precision, color='green', lw=2)
        ax.fill_between(recall, precision, alpha=0.2, color='green')
        
        ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
        ax.set_ylabel('Precision (Positive Predictive Value)', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Precision-Recall curve saved to {save_path}")
        
        return precision, recall
    
    def plot_feature_importance(self, feature_names, save_path='visuals/feature_importance.png', top_n=15):
        """
        Plot feature importance for tree-based models
        """
        if not hasattr(self.model, 'feature_importances_'):
            print("Feature importance not available for this model")
            return None
        
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(indices)))
        bars = ax.barh(range(len(indices)), importances[indices], color=colors)
        
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Feature Importance Score', fontsize=12)
        ax.set_title(f'Top {top_n} Most Important Features for Heart Disease Prediction', 
                    fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, importances[indices])):
            ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, 
                   f'{val:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature importance plot saved to {save_path}")
        
        # Print top features
        print("\nTop 10 Most Important Features:")
        for i in range(min(10, len(indices))):
            print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
        
        return importances[indices], [feature_names[i] for i in indices]
    
    def generate_classification_report(self, save_path='reports/classification_report.txt'):
        """
        Generate and save detailed classification report
        """
        report = classification_report(self.y_test, self.y_pred, 
                                      target_names=['No Disease', 'Disease'])
        
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        print(report)
        
        # Save to file
        with open(save_path, 'w') as f:
            f.write("HEART DISEASE PREDICTION - CLASSIFICATION REPORT\n")
            f.write("="*50 + "\n\n")
            f.write(report)
            
            # Add additional metrics
            tn, fp, fn, tp = confusion_matrix(self.y_test, self.y_pred).ravel()
            f.write(f"\n\nAdditional Metrics:\n")
            f.write(f"Sensitivity (Recall for Disease): {tp/(tp+fn):.4f}\n")
            f.write(f"Specificity: {tn/(tn+fp):.4f}\n")
            f.write(f"Positive Predictive Value (Precision): {tp/(tp+fp):.4f}\n")
            f.write(f"Negative Predictive Value: {tn/(tn+fn):.4f}\n")
        
        print(f"\nClassification report saved to {save_path}")
        
        return report
    
    def plot_learning_curves(self, save_path='visuals/learning_curves.png'):
        """
        Plot learning curves to diagnose bias/variance
        """
        train_sizes, train_scores, test_scores = learning_curve(
            self.model, self.X_train, self.y_train, cv=5,
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='accuracy', n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, 
                        alpha=0.1, color='orange')
        ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        ax.plot(train_sizes, test_mean, 'o-', color='orange', label='Cross-Validation Score')
        
        ax.set_xlabel('Training Examples', fontsize=12)
        ax.set_ylabel('Accuracy Score', fontsize=12)
        ax.set_title('Learning Curves', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Learning curves saved to {save_path}")
        
        # Diagnose bias/variance
        final_train_score = train_mean[-1]
        final_test_score = test_mean[-1]
        gap = final_train_score - final_test_score
        
        print(f"\nLearning Curve Diagnosis:")
        print(f"Final Training Score: {final_train_score:.3f}")
        print(f"Final CV Score: {final_test_score:.3f}")
        print(f"Gap: {gap:.3f}")
        
        if gap > 0.1:
            print("Diagnosis: High variance (overfitting) - Consider regularization or more data")
        elif final_train_score < 0.7:
            print("Diagnosis: High bias (underfitting) - Consider more complex model or better features")
        else:
            print("Diagnosis: Good fit - Model generalizes well")
        
        return train_sizes, train_mean, test_mean
    
    def run_all_evaluations(self, feature_names):
        """
        Run all evaluation metrics and visualizations
        """
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*60)
        
        # Generate all plots
        self.plot_confusion_matrix()
        self.plot_roc_curve()
        self.plot_precision_recall_curve()
        self.plot_feature_importance(feature_names)
        self.plot_learning_curves()
        self.generate_classification_report()
        
        print("\n" + "="*60)
        print("EVALUATION COMPLETE! All visualizations saved to 'visuals/' folder")
        print("Classification report saved to 'reports/' folder")
        print("="*60)
