"""
Feature Engineering Module
Creates new features and transforms existing ones for better model performance
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from utils import setup_logging

logger = setup_logging()

class FeatureEngineer:
    """Class to handle all feature engineering operations"""
    
    def __init__(self, df):
        """
        Initialize FeatureEngineer with DataFrame
        
        Parameters:
        df: pandas DataFrame - cleaned dataset
        """
        self.df = df.copy()
        self.scaler = StandardScaler()
        
    def create_age_groups(self):
        """
        Create age group categories from age feature
        Business relevance: Different age groups have different risk profiles
        """
        bins = [0, 40, 50, 60, 100]
        labels = ['Young (<40)', 'Middle (40-50)', 'Senior (50-60)', 'Elderly (60+)']
        
        self.df['age_group'] = pd.cut(self.df['age'], bins=bins, labels=labels)
        logger.info("Created age_group feature")
        
        return self.df
    
    def create_bp_risk_category(self):
        """
        Create blood pressure risk categories
        Based on standard medical guidelines
        """
        def classify_bp(bp):
            if bp < 120:
                return 'Normal'
            elif bp < 130:
                return 'Elevated'
            elif bp < 140:
                return 'High_BP_Stage1'
            else:
                return 'High_BP_Stage2'
        
        self.df['bp_category'] = self.df['trestbps'].apply(classify_bp)
        logger.info("Created bp_category feature")
        
        return self.df
    
    def create_chol_risk_category(self):
        """
        Create cholesterol risk categories
        Based on medical guidelines
        """
        def classify_chol(chol):
            if chol < 200:
                return 'Desirable'
            elif chol < 240:
                return 'Borderline_High'
            else:
                return 'High_Risk'
        
        self.df['chol_category'] = self.df['chol'].apply(classify_chol)
        logger.info("Created chol_category feature")
        
        return self.df
    
    def create_heart_rate_zone(self):
        """
        Categorize maximum heart rate into fitness zones
        """
        def hr_zone(hr):
            if hr < 100:
                return 'Very_Poor'
            elif hr < 120:
                return 'Poor'
            elif hr < 140:
                return 'Average'
            elif hr < 160:
                return 'Good'
            else:
                return 'Excellent'
        
        self.df['hr_zone'] = self.df['thalach'].apply(hr_zone)
        logger.info("Created hr_zone feature")
        
        return self.df
    
    def create_stress_risk_index(self):
        """
        Create composite risk index combining oldpeak (ST depression) and angina
        Higher values indicate higher stress-induced risk
        """
        # Normalize oldpeak (0-4 range typically)
        normalized_oldpeak = self.df['oldpeak'] / 4.0
        
        # Create index (0-2 scale)
        self.df['stress_risk_index'] = normalized_oldpeak + (self.df['exang'] * 0.5)
        logger.info("Created stress_risk_index feature")
        
        return self.df
    
    def create_vessel_risk_score(self):
        """
        Create vessel risk score based on number of major vessels colored
        More vessels colored = higher risk
        """
        self.df['vessel_risk'] = self.df['ca'].apply(lambda x: 'High_Risk' if x >= 2 else 'Low_Risk')
        logger.info("Created vessel_risk feature")
        
        return self.df
    
    def encode_categorical_features(self):
        """
        Encode categorical features into numerical values
        """
        categorical_cols = ['age_group', 'bp_category', 'chol_category', 'hr_zone', 'vessel_risk']
        
        # Apply label encoding to categorical columns
        label_encoders = {}
        for col in categorical_cols:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col + '_encoded'] = le.fit_transform(self.df[col])
                label_encoders[col] = le
                logger.info(f"Encoded {col} -> {col}_encoded")
        
        return self.df, label_encoders
    
    def create_interaction_features(self):
        """
        Create interaction features between important variables
        """
        # Age x Cholesterol interaction
        self.df['age_chol_interaction'] = self.df['age'] * (self.df['chol'] / 100)
        
        # BP x Heart Rate interaction
        self.df['bp_hr_interaction'] = self.df['trestbps'] * (self.df['thalach'] / 100)
        
        # Chest pain x Age interaction
        self.df['cp_age_interaction'] = self.df['cp'] * (self.df['age'] / 50)
        
        logger.info("Created interaction features")
        
        return self.df
    
    def scale_features(self, feature_cols):
        """
        Scale numerical features using StandardScaler
        
        Parameters:
        feature_cols: list - columns to scale
        """
        # Select only numeric columns that exist
        numeric_cols = [col for col in feature_cols if col in self.df.columns and self.df[col].dtype in ['int64', 'float64']]
        
        # Scale the features
        scaled_features = self.scaler.fit_transform(self.df[numeric_cols])
        scaled_df = pd.DataFrame(scaled_features, columns=[f'scaled_{col}' for col in numeric_cols])
        
        # Add scaled columns to dataframe
        for col in scaled_df.columns:
            self.df[col] = scaled_df[col]
        
        logger.info(f"Scaled {len(numeric_cols)} features")
        
        return self.df, self.scaler
    
    def prepare_features_for_modeling(self):
        """
        Prepare final feature set for machine learning
        Returns: X (features), y (target)
        """
        # List of features to use for modeling
        features_to_use = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
            'age_chol_interaction', 'bp_hr_interaction', 'cp_age_interaction',
            'stress_risk_index'
        ]
        
        # Add encoded categorical features if they exist
        encoded_cols = [col for col in self.df.columns if col.endswith('_encoded')]
        features_to_use.extend(encoded_cols)
        
        # Filter to only existing columns
        final_features = [col for col in features_to_use if col in self.df.columns]
        
        X = self.df[final_features]
        y = self.df['target']
        
        logger.info(f"Prepared {X.shape[1]} features for modeling")
        print(f"\nFeatures for modeling: {list(X.columns)}")
        
        return X, y
    
    def run_all_engineering(self):
        """
        Execute complete feature engineering pipeline
        """
        print("\n" + "="*50)
        print("STARTING FEATURE ENGINEERING PIPELINE")
        print("="*50)
        
        # Create categorical features
        self.create_age_groups()
        self.create_bp_risk_category()
        self.create_chol_risk_category()
        self.create_heart_rate_zone()
        
        # Create risk scores
        self.create_stress_risk_index()
        self.create_vessel_risk_score()
        
        # Create interaction features
        self.create_interaction_features()
        
        # Encode categorical features
        self.encode_categorical_features()
        
        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*50)
        print(f"Original features: {len(self.df.columns) - 1}")
        print(f"Features after engineering: {len([col for col in self.df.columns if col != 'target'])}")
        
        return self.df
