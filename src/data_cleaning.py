"""
Data Cleaning Module for Heart Disease Dataset
Handles missing values, duplicates, outliers, and data consistency
"""

import pandas as pd
import numpy as np
from utils import setup_logging

logger = setup_logging()

class DataCleaner:
    """Class to handle all data cleaning operations"""
    
    def __init__(self, df):
        """
        Initialize the DataCleaner with a DataFrame
        
        Parameters:
        df: pandas DataFrame - raw dataset
        """
        self.df = df.copy()
        self.original_shape = df.shape
        
    def check_missing_values(self):
        """Analyze and report missing values in the dataset"""
        missing = self.df.isnull().sum()
        missing_percent = (missing / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing_Count': missing,
            'Missing_Percentage': missing_percent
        })
        
        missing_df = missing_df[missing_df['Missing_Count'] > 0]
        
        if len(missing_df) > 0:
            logger.info(f"Missing values found in {len(missing_df)} columns")
            print(missing_df)
        else:
            logger.info("No missing values found!")
            
        return missing_df
    
    def handle_missing_values(self):
        """
        Handle missing values appropriately:
        - For numeric columns: fill with median
        - For categorical columns: fill with mode
        """
        logger.info("Handling missing values...")
        missing_before = self.df.isnull().sum().sum()
        
        # Column definitions
        numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        
        # Fill numeric columns with median
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                logger.info(f"Filled {col} with median: {median_val}")
        
        # Fill categorical columns with mode
        for col in categorical_cols:
            if self.df[col].isnull().sum() > 0:
                mode_val = self.df[col].mode()[0]
                self.df[col].fillna(mode_val, inplace=True)
                logger.info(f"Filled {col} with mode: {mode_val}")
        
        missing_after = self.df.isnull().sum().sum()
        logger.info(f"Missing values handled: {missing_before} -> {missing_after}")
        
        return self.df
    
    def remove_duplicates(self):
        """Remove duplicate rows if any"""
        duplicates_before = self.df.duplicated().sum()
        
        if duplicates_before > 0:
            self.df.drop_duplicates(inplace=True)
            logger.info(f"Removed {duplicates_before} duplicate rows")
        else:
            logger.info("No duplicate rows found")
        
        return self.df
    
    def detect_outliers(self):
        """
        Detect outliers using IQR method
        
        Returns: DataFrame with outlier information
        """
        numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        outlier_info = {}
        
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            outlier_count = len(outliers)
            outlier_percent = (outlier_count / len(self.df)) * 100
            
            outlier_info[col] = {
                'Count': outlier_count,
                'Percentage': round(outlier_percent, 2),
                'Lower_Bound': round(lower_bound, 2),
                'Upper_Bound': round(upper_bound, 2)
            }
        
        outlier_df = pd.DataFrame(outlier_info).T
        print("\nOutlier Analysis:")
        print(outlier_df)
        
        return outlier_df
    
    def handle_outliers(self, method='cap'):
        """
        Handle outliers using capping method
        
        Parameters:
        method: 'cap' or 'remove' - method to handle outliers
        """
        numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        
        if method == 'cap':
            logger.info("Capping outliers...")
            for col in numeric_cols:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Cap values
                self.df[col] = self.df[col].clip(lower_bound, upper_bound)
            
            logger.info("Outliers capped successfully")
        
        return self.df
    
    def correct_datatypes(self):
        """Ensure all columns have correct data types"""
        logger.info("Correcting data types...")
        
        # First, fill any remaining NaN values
        self.df = self.df.fillna(0)
        
        # Convert integer columns (use Int64 to handle potential NaN)
        int_cols = ['age', 'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'target']
        for col in int_cols:
            if col in self.df.columns:
                # Convert to float first to handle any decimals, then to int
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0).astype(int)
        
        # Convert float columns
        float_cols = ['trestbps', 'chol', 'thalach', 'oldpeak']
        for col in float_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0).astype(float)
        
        logger.info("Data types corrected")
        return self.df
    
    def clean_all(self, handle_outliers_method='cap'):
        """
        Execute complete data cleaning pipeline
        
        Returns: Cleaned DataFrame
        """
        print("\n" + "="*50)
        print("STARTING DATA CLEANING PIPELINE")
        print("="*50)
        
        # Step 1: Check missing values
        missing = self.check_missing_values()
        
        # Step 2: Handle missing values
        self.handle_missing_values()
        
        # Step 3: Remove duplicates
        self.remove_duplicates()
        
        # Step 4: Detect and handle outliers
        outliers = self.detect_outliers()
        self.handle_outliers(method=handle_outliers_method)
        
        # Step 5: Correct data types
        self.correct_datatypes()
        
        # Final summary
        print("\n" + "="*50)
        print("DATA CLEANING COMPLETE")
        print("="*50)
        print(f"Original shape: {self.original_shape}")
        print(f"Cleaned shape: {self.df.shape}")
        print(f"Rows removed: {self.original_shape[0] - self.df.shape[0]}")
        
        return self.df

# Standalone execution
if __name__ == "__main__":
    from utils import load_dataset
    
    # Load data
    df = load_dataset()
    
    if df is not None:
        # Clean data
        cleaner = DataCleaner(df)
        cleaned_df = cleaner.clean_all()
        
        # Save cleaned data
        cleaned_df.to_csv('../data/processed/heart_disease_cleaned.csv', index=False)
        print("\nCleaned data saved to 'data/processed/heart_disease_cleaned.csv'")
