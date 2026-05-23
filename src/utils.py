"""
Utility functions for the Heart Disease Prediction Project
Contains helper functions for data loading, logging, and common operations
"""

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime

# Setup logging configuration
def setup_logging():
    """Configure logging for the project"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('project.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# Create directories if they don't exist
def create_directories():
    """Create all necessary project directories"""
    directories = [
        'data/raw',
        'data/processed', 
        'visuals',
        'models',
        'reports'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    return True

# Load dataset
def load_dataset():
    """
    Load the Cleveland Heart Disease dataset from UCI repository
    Returns: pandas DataFrame
    """
    # Column names for the dataset
    column_names = [
        'age',           # age in years
        'sex',           # sex (1 = male; 0 = female)
        'cp',            # chest pain type (1-4)
        'trestbps',      # resting blood pressure (mm Hg)
        'chol',          # serum cholesterol (mg/dl)
        'fbs',           # fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
        'restecg',       # resting electrocardiographic results (0-2)
        'thalach',       # maximum heart rate achieved
        'exang',         # exercise induced angina (1 = yes; 0 = no)
        'oldpeak',       # ST depression induced by exercise relative to rest
        'slope',         # slope of the peak exercise ST segment (1-3)
        'ca',            # number of major vessels (0-3) colored by fluoroscopy
        'thal',          # thalassemia (3 = normal; 6 = fixed defect; 7 = reversible defect)
        'target'         # diagnosis of heart disease (0 = no disease, 1-4 = disease)
    ]
    
    # URL for the dataset
    url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
    
    try:
        # Load the data
        df = pd.read_csv(url, names=column_names, na_values='?')
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        
        # Convert target to binary (0 = no disease, 1 = disease)
        df['target'] = (df['target'] > 0).astype(int)
        print("Target variable converted to binary: 0 = No Disease, 1 = Disease")
        
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

# Save processed data
def save_data(df, filename):
    """Save DataFrame to processed data folder"""
    filepath = os.path.join('data/processed', filename)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    return filepath

# Load processed data
def load_processed_data(filename):
    """Load processed data from CSV"""
    filepath = os.path.join('data/processed', filename)
    return pd.read_csv(filepath)
