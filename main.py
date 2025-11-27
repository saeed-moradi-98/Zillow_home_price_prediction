"""
Zillow House Price Prediction with XGBoost
==========================================
This project builds a machine learning model to predict house prices using
Zillow Economics data and answers key real estate questions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class ZillowHousePricePredictor:
    """
    A comprehensive house price prediction system using XGBoost
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath=None):
        """
        Load Zillow data. If no file provided, generates synthetic data for demonstration.
        
        For real implementation, download data from:
        https://www.zillow.com/research/data/
        """
        if filepath:
            df = pd.read_csv(filepath)
        else:
            # Generate synthetic data for demonstration
            np.random.seed(42)
            n_samples = 1000
            
            states = ['CA', 'TX', 'FL', 'NY', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI']
            cities = ['City_' + str(i) for i in range(50)]
            
            df = pd.DataFrame({
                'State': np.random.choice(states, n_samples),
                'City': np.random.choice(cities, n_samples),
                'AverageIncome': np.random.normal(65000, 20000, n_samples),
                'CrimeRate': np.random.uniform(0.5, 15, n_samples),
                'NumberOfHospitals': np.random.randint(1, 20, n_samples),
                'NumberOfSchools': np.random.randint(5, 50, n_samples),
                'PopulationDensity': np.random.uniform(100, 5000, n_samples),
                'UnemploymentRate': np.random.uniform(2, 12, n_samples),
                'SquareFeet': np.random.randint(800, 5000, n_samples),
                'YearBuilt': np.random.randint(1950, 2023, n_samples),
                'Bedrooms': np.random.randint(1, 6, n_samples),
                'Bathrooms': np.random.randint(1, 5, n_samples),
            })
            
            # Generate target variables with realistic relationships
            df['MedianHomePrice'] = (
                50000 + 
                df['AverageIncome'] * 3.5 +
                df['SquareFeet'] * 120 +
                df['NumberOfSchools'] * 5000 -
                df['CrimeRate'] * 8000 -
                df['UnemploymentRate'] * 3000 +
                df['Bedrooms'] * 15000 +
                np.random.normal(0, 50000, n_samples)
            )
            
            df['MedianRentPrice'] = df['MedianHomePrice'] * 0.004 + np.random.normal(0, 200, n_samples)
            df['ZestimatePerSqFt'] = df['MedianHomePrice'] / df['SquareFeet']
            
            # Ensure positive values
            df['MedianHomePrice'] = df['MedianHomePrice'].clip(lower=100000)
            df['MedianRentPrice'] = df['MedianRentPrice'].clip(lower=500)
            
        return df
    
    def exploratory_analysis(self, df):
        """
        Perform exploratory data analysis
        """
        print("=" * 70)
        print("EXPLORATORY DATA ANALYSIS")
        print("=" * 70)
        
        print("\n1. Dataset Overview:")
        print(f"   - Total records: {len(df)}")
        print(f"   - Features: {df.shape[1]}")
        print(f"   - States covered: {df['StateName'].nunique()}")
        
        print("\n2. Statistical Summary:")
        print(df.describe().round(2))
        
        print("\n3. Missing Values:")
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("   No missing values found!")
        
        # Visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Price distribution
        axes[0, 0].hist(df['MedianHomePrice'], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Distribution of Median Home Prices', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Price ($)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Rent distribution
        axes[0, 1].hist(df['MedianRentPrice'], bins=50, edgecolor='black', alpha=0.7, color='orange')
        axes[0, 1].set_title('Distribution of Median Rent Prices', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Rent ($)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Income vs Price
        axes[1, 0].scatter(df['AverageIncome'], df['MedianHomePrice'], alpha=0.5)
        axes[1, 0].set_title('Average Income vs Home Price', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Average Income ($)')
        axes[1, 0].set_ylabel('Median Home Price ($)')
        
        # Crime Rate vs Price
        axes[1, 1].scatter(df['CrimeRate'], df['MedianHomePrice'], alpha=0.5, color='red')
        axes[1, 1].set_title('Crime Rate vs Home Price', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Crime Rate')
        axes[1, 1].set_ylabel('Median Home Price ($)')
        
        plt.tight_layout()
        plt.show()
        
        return df
    
    def prepare_features(self, df, target='MedianHomePrice'):
        """
        Prepare features for modeling
        """
        # Create additional features
        df['HouseAge'] = 2024 - df['YearBuilt']
        df['SchoolsPerCapita'] = df['NumberOfSchools'] / (df['PopulationDensity'] + 1)
        df['HospitalsPerCapita'] = df['NumberOfHospitals'] / (df['PopulationDensity'] + 1)
        df['PricePerBedroom'] = df[target] / (df['Bedrooms'] + 1)
        
        # Select features for modeling
        categorical_features = ['StateName', 'City']
        numerical_features = [
            'AverageIncome', 'CrimeRate', 'NumberOfHospitals', 'NumberOfSchools',
            'PopulationDensity', 'UnemploymentRate', 'SquareFeet', 
            'Bedrooms', 'Bathrooms', 'HouseAge', 'SchoolsPerCapita', 'HospitalsPerCapita'
        ]
        
        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_features:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df[col])
            else:
                df_encoded[col] = self.label_encoders[col].transform(df[col])
        
        X = df_encoded[categorical_features + numerical_features]
        y = df_encoded[target]
        
        self.feature_names = categorical_features + numerical_features
        
        return X, y, df_encoded
    
    def train_model(self, X, y, test_size=0.2):
        """
        Train XGBoost model
        """
        print("\n" + "=" * 70)
        print("MODEL TRAINING")
        print("=" * 70)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train XGBoost model
        print("\nTraining XGBoost Regressor...")
        self.model = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Evaluate
        print("\nModel Performance:")
        print(f"  Training R² Score: {r2_score(y_train, y_pred_train):.4f}")
        print(f"  Testing R² Score:  {r2_score(y_test, y_pred_test):.4f}")
        print(f"  Training RMSE:     ${mean_squared_error(y_train, y_pred_train, squared=False):,.2f}")
        print(f"  Testing RMSE:      ${mean_squared_error(y_test, y_pred_test, squared=False):,.2f}")
        print(f"  Testing MAE:       ${mean_absolute_error(y_test, y_pred_test):,.2f}")
        
        # Feature importance
        self.plot_feature_importance()
        
        # Prediction plot
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred_test, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Price ($)', fontsize=12)
        plt.ylabel('Predicted Price ($)', fontsize=12)
        plt.title('Actual vs Predicted Home Prices', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return X_train, X_test, y_train, y_test
    
    def plot_feature_importance(self):
        """
        Plot feature importance
        """
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        plt.figure(figsize=(10, 8))
        plt.barh(importance_df['Feature'], importance_df['Importance'])
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title('Feature Importance in XGBoost Model', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        print("\nTop 5 Most Important Features:")
        for idx, row in importance_df.head().iterrows():
            print(f"  {row['Feature']}: {row['Importance']:.4f}")
    
    def answer_business_questions(self, df):
        """
        Answer key business questions
        """
        print("\n" + "=" * 70)
        print("BUSINESS INSIGHTS & ANALYSIS")
        print("=" * 70)
        
        # Q1: Top states with highest rent values
        print("\n1. TOP 5 STATES WITH HIGHEST MEDIAN RENT:")
        top_rent_states = df.groupby('StateName')['MedianRentPrice'].mean().sort_values(ascending=False).head()
        for state, rent in top_rent_states.items():
            print(f"   {state}: ${rent:,.2f}/month")
        
        # Q2: Best states to buy (lowest price to income ratio)
        print("\n2. BEST STATES TO BUY (Lowest Price-to-Income Ratio):")
        df['PriceToIncomeRatio'] = df['MedianHomePrice'] / df['AverageIncome']
        best_buy_states = df.groupby('StateName')['PriceToIncomeRatio'].mean().sort_values().head()
        for state, ratio in best_buy_states.items():
            print(f"   {state}: {ratio:.2f}x annual income")
        
        # Q3: Best states to rent (lowest rent to income ratio)
        print("\n3. BEST STATES TO RENT (Lowest Rent-to-Income Ratio):")
        df['RentToIncomeRatio'] = (df['MedianRentPrice'] * 12) / df['AverageIncome']
        best_rent_states = df.groupby('StateName')['RentToIncomeRatio'].mean().sort_values().head()
        for state, ratio in best_rent_states.items():
            print(f"   {state}: {ratio*100:.1f}% of annual income")
        
        # Q4: Average Zestimate per square foot by state
        print("\n4. AVERAGE ZESTIMATE PER SQUARE FOOT (Top 5 States):")
        avg_zestimate = df.groupby('StateName')['ZestimatePerSqFt'].mean().sort_values(ascending=False).head()
        for state, zest in avg_zestimate.items():
            print(f"   {state}: ${zest:.2f}/sq ft")
        
        # Q5: Overall statistics
        print("\n5. OVERALL MARKET STATISTICS:")
        print(f"   Median Home Price (All Homes):  ${df['MedianHomePrice'].median():,.2f}")
        print(f"   Median Rent Price (All Homes):  ${df['MedianRentPrice'].median():,.2f}")
        print(f"   Average Price per Sq Ft:        ${df['ZestimatePerSqFt'].mean():.2f}")
        print(f"   Average House Age:              {df['HouseAge'].mean():.1f} years")
        
        # Visualizations
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Top rent states
        top_rent_states.plot(kind='barh', ax=axes[0, 0], color='steelblue')
        axes[0, 0].set_title('Top 5 States by Median Rent', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Median Rent ($)')
        
        # Best buy states
        best_buy_states.plot(kind='barh', ax=axes[0, 1], color='green')
        axes[0, 1].set_title('Best States to Buy (Price-to-Income)', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Price-to-Income Ratio')
        
        # Zestimate per sq ft
        avg_zestimate.plot(kind='barh', ax=axes[1, 0], color='orange')
        axes[1, 0].set_title('Top 5 States by Price per Sq Ft', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Price per Sq Ft ($)')
        
        # State comparison
        state_comparison = df.groupby('StateName').agg({
            'MedianHomePrice': 'mean',
            'MedianRentPrice': 'mean'
        }).sort_values('MedianHomePrice', ascending=False).head(10)
        
        x = np.arange(len(state_comparison))
        width = 0.35
        axes[1, 1].bar(x - width/2, state_comparison['MedianHomePrice']/1000, width, label='Home Price (K$)')
        axes[1, 1].bar(x + width/2, state_comparison['MedianRentPrice']*10, width, label='Rent Price (x10 $)')
        axes[1, 1].set_xlabel('StateName')
        axes[1, 1].set_ylabel('Price')
        axes[1, 1].set_title('Top 10 States: Home Price vs Rent', fontsize=12, fontweight='bold')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(state_comparison.index, rotation=45)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.show()


def main():
    """
    Main execution function
    """
    print("\n" + "=" * 70)
    print(" ZILLOW HOUSE PRICE PREDICTION WITH XGBOOST")
    print("=" * 70)
    
    # Initialize predictor
    predictor = ZillowHousePricePredictor()
    
    # Load data (use your own CSV file path if available)
    filepath = os.path.join('', 'data.csv')  # Replace with actual path if available
    df = predictor.load_data(filepath=filepath)
    print(f"Loaded {len(df)} records successfully!")
    
    # Exploratory analysis
    df = predictor.exploratory_analysis(df)
    
    # Prepare features
    print("\nPreparing features...")
    X, y, df_encoded = predictor.prepare_features(df)
    
    # Train model
    predictor.train_model(X, y)
    
    # Answer business questions
    predictor.answer_business_questions(df)
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nNext Steps:")
    print("1. Download real Zillow data from: https://www.zillow.com/research/data/")
    print("2. Replace synthetic data with actual Zillow datasets")
    print("3. Fine-tune XGBoost hyperparameters using GridSearchCV")
    print("4. Deploy the model for real-time predictions")
    print("=" * 70)


if __name__ == "__main__":
    main()