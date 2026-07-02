"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Script: train_model.py
Description: Generates realistic synthetic flood data, conducts comprehensive EDA, 
             saves visualizations, runs preprocessing pipeline, trains and evaluates 
             multiple classifiers, and saves the best model.
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/CLI compatibility
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
import joblib

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = os.path.join(os.path.dirname(__file__), 'dataset')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
REPORTS_DIR = os.path.join(os.path.dirname(__file__), 'reports')
STATIC_IMAGES_DIR = os.path.join(os.path.dirname(__file__), 'static', 'images')
CSV_PATH = os.path.join(DATA_DIR, 'flood_data.csv')
MODEL_PATH = os.path.join(MODELS_DIR, 'floods.save')

# Create necessary directories
for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, STATIC_IMAGES_DIR]:
    os.makedirs(d, exist_ok=True)

def generate_synthetic_data(num_samples=5000, seed=42):
    """
    Generates a realistic synthetic flood dataset with physical relationships.
    """
    logger.info(f"Generating {num_samples} synthetic samples...")
    np.random.seed(seed)
    
    # Feature distributions
    annual_rainfall = np.random.uniform(500, 3500, num_samples)
    
    # Seasonal rainfall should correlate with annual rainfall
    seasonal_rainfall = annual_rainfall * np.random.uniform(0.3, 0.6, num_samples) + np.random.normal(50, 20, num_samples)
    seasonal_rainfall = np.clip(seasonal_rainfall, 100, 1800)
    
    cloud_visibility = np.random.uniform(10, 100, num_samples)
    humidity = np.random.uniform(35, 100, num_samples)
    
    # Temperature (hotter days might lead to pressure drop, or correlate with summer)
    temperature = np.random.uniform(15, 45, num_samples)
    
    # Pressure (lower pressure is often associated with rain/storms)
    pressure = 1013 - (seasonal_rainfall / 100.0) * 1.5 - (humidity / 10.0) + np.random.normal(0, 3, num_samples)
    pressure = np.clip(pressure, 970, 1030)
    
    wind_speed = np.random.uniform(0, 100, num_samples)
    
    # Calculate flood probability based on physical rules
    # High seasonal rainfall, high humidity, low pressure, high cloud visibility increase risk
    prob = 0.05
    prob += np.where(seasonal_rainfall > 1000, 0.35, 0.0)
    prob += np.where(seasonal_rainfall > 700, 0.15, 0.0)
    prob += np.where(humidity > 80, 0.15, 0.0)
    prob += np.where(pressure < 1000, 0.15, 0.0)
    prob += np.where(annual_rainfall > 2500, 0.10, 0.0)
    prob += np.where(cloud_visibility > 75, 0.05, 0.0)
    prob += np.where(wind_speed > 60, 0.05, 0.0)
    
    # Add temperature effect (cooler/humid vs hot/dry)
    prob += np.where((temperature < 25) & (humidity > 70), 0.05, -0.05)
    
    prob = np.clip(prob, 0.01, 0.99)
    
    # Generate labels
    flood = np.random.binomial(1, prob)
    
    df = pd.DataFrame({
        'Annual Rainfall': annual_rainfall,
        'Seasonal Rainfall': seasonal_rainfall,
        'Cloud Visibility': cloud_visibility,
        'Temperature': temperature,
        'Humidity': humidity,
        'Pressure': pressure,
        'Wind Speed': wind_speed,
        'Flood': flood
    })
    
    # Inject a small fraction of missing values to test preprocessing (e.g., 1%)
    for col in df.columns[:-1]:
        mask = np.random.rand(num_samples) < 0.01
        df.loc[mask, col] = np.nan
        
    df.to_csv(CSV_PATH, index=False)
    logger.info(f"Dataset generated and saved to {CSV_PATH}")
    return df

def load_and_preprocess_data():
    """
    Loads dataset, performs basic check, handles missing values, removes duplicates, 
    treats outliers, standardizes data, and splits into train/test sets.
    """
    if not os.path.exists(CSV_PATH):
        df = generate_synthetic_data()
    else:
        logger.info(f"Loading existing dataset from {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
        
    logger.info(f"Dataset shape: {df.shape}")
    
    # 1. Null Value Detection & Imputation
    null_counts = df.isnull().sum()
    logger.info(f"Null values per column before imputation:\n{null_counts}")
    for col in df.columns[:-1]:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"Imputed missing values in '{col}' with median: {median_val:.2f}")
            
    # 2. Duplicate Detection & Removal
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df.drop_duplicates(inplace=True)
        logger.info(f"Removed {dup_count} duplicate rows.")
    else:
        logger.info("No duplicates found.")
        
    # 3. Outlier Treatment using IQR (clipping outliers instead of deleting them)
    logger.info("Treating outliers by capping at 1.5 * IQR bounds...")
    features = ['Annual Rainfall', 'Seasonal Rainfall', 'Cloud Visibility', 'Temperature', 'Humidity', 'Pressure', 'Wind Speed']
    for col in features:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        # Count outliers before capping
        outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        if outliers > 0:
            logger.info(f"Feature '{col}': capping {outliers} outliers.")
            df[col] = np.clip(df[col], lower_bound, upper_bound)
            
    # 4. Feature and Target Split
    X = df[features]
    y = df['Flood']
    
    # 5. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    logger.info(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 6. Feature Scaling (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the cleaned dataframe for EDA
    return df, X_train_scaled, X_test_scaled, y_train, y_test, scaler, features

def perform_eda_and_save_plots(df):
    """
    Performs comprehensive EDA and generates all required plots.
    """
    logger.info("Generating and saving visual analysis plots...")
    sns.set_theme(style="whitegrid")
    
    # 1. Histogram / Distribution Plot of Rainfall
    plt.figure(figsize=(10, 5))
    sns.histplot(df['Seasonal Rainfall'], kde=True, color='blue', bins=30)
    plt.title('Seasonal Rainfall Distribution')
    plt.xlabel('Rainfall (mm)')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'rainfall_distribution.png'))
    plt.savefig(os.path.join(REPORTS_DIR, 'rainfall_distribution.png'))
    plt.close()
    
    # 2. Count Plot of Target Variable (Flood)
    plt.figure(figsize=(6, 5))
    sns.countplot(x='Flood', data=df, palette='Set2')
    plt.title('Flood Occurrences Count')
    plt.xlabel('Flood Occurred (0: No, 1: Yes)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'flood_count.png'))
    plt.savefig(os.path.join(REPORTS_DIR, 'flood_count.png'))
    plt.close()
    
    # 3. Box Plot (Seasonal Rainfall vs Flood)
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='Flood', y='Seasonal Rainfall', data=df, palette='Set1')
    plt.title('Seasonal Rainfall vs Flood')
    plt.xlabel('Flood Occurred')
    plt.ylabel('Seasonal Rainfall (mm)')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'rainfall_boxplot.png'))
    plt.savefig(os.path.join(REPORTS_DIR, 'rainfall_boxplot.png'))
    plt.close()
    
    # 4. Correlation Matrix Heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'correlation_matrix.png'))
    plt.savefig(os.path.join(REPORTS_DIR, 'correlation_matrix.png'))
    plt.close()
    
    # 5. Scatter Plot (Seasonal Rainfall vs Humidity colored by Flood)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='Seasonal Rainfall', y='Humidity', hue='Flood', data=df, alpha=0.6, palette='coolwarm')
    plt.title('Seasonal Rainfall vs Humidity')
    plt.xlabel('Seasonal Rainfall (mm)')
    plt.ylabel('Humidity (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'rainfall_humidity_scatter.png'))
    plt.savefig(os.path.join(REPORTS_DIR, 'rainfall_humidity_scatter.png'))
    plt.close()

    # 6. Pair Plot (Subset of features for performance/render limits)
    plt.figure(figsize=(10, 10))
    subset_cols = ['Seasonal Rainfall', 'Humidity', 'Pressure', 'Flood']
    g = sns.pairplot(df[subset_cols], hue='Flood', palette='husl', diag_kind='kde')
    g.fig.suptitle('Pair Plot of Key Variables', y=1.02)
    g.savefig(os.path.join(STATIC_IMAGES_DIR, 'pair_plot.png'))
    g.savefig(os.path.join(REPORTS_DIR, 'pair_plot.png'))
    plt.close()
    
    logger.info("EDA visualizations saved successfully.")

def train_and_evaluate_models(X_train, X_test, y_train, y_test, features):
    """
    Trains Decision Tree, Random Forest, KNN, and XGBoost models.
    Evaluates their performances and compares them.
    """
    logger.info("Starting model training and evaluation...")
    
    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, eval_metric='logloss', random_state=42)
    }
    
    results = {}
    best_f1 = 0
    best_model_name = None
    best_model_obj = None
    
    # Prepare comparison reports
    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0
        
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'Confusion Matrix': cm,
            'Classification Report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        logger.info(f"{name} Results - Acc: {acc:.4f}, F1: {f1:.4f}, AUC: {roc_auc:.4f}")
        
        # Plot Confusion Matrix for each model
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'{name} Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMAGES_DIR, f'cm_{name.lower().replace(" ", "_")}.png'))
        plt.savefig(os.path.join(REPORTS_DIR, f'cm_{name.lower().replace(" ", "_")}.png'))
        plt.close()
        
        # Select best model based on F1-Score
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = model
            
    logger.info(f"Best Model Selected: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    # Calculate Feature Importances for Best Model (if applicable)
    feature_importances = None
    if hasattr(best_model_obj, 'feature_importances_'):
        importances = best_model_obj.feature_importances_
        feature_importances = dict(zip(features, importances))
        
        # Plot Feature Importance
        plt.figure(figsize=(8, 5))
        indices = np.argsort(importances)[::-1]
        sorted_features = [features[i] for i in indices]
        sns.barplot(x=importances[indices], y=sorted_features, palette='viridis')
        plt.title(f'Feature Importance ({best_model_name})')
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_IMAGES_DIR, 'feature_importance.png'))
        plt.savefig(os.path.join(REPORTS_DIR, 'feature_importance.png'))
        plt.close()
        logger.info("Saved Feature Importance plot.")
        
    return results, best_model_name, best_model_obj, feature_importances

def save_comparison_table(results):
    """
    Generates a markdown comparison table and logs it.
    """
    rows = []
    for name, metrics in results.items():
        rows.append({
            'Model': name,
            'Accuracy': f"{metrics['Accuracy']:.4f}",
            'Precision': f"{metrics['Precision']:.4f}",
            'Recall': f"{metrics['Recall']:.4f}",
            'F1-Score': f"{metrics['F1-Score']:.4f}",
            'ROC-AUC': f"{metrics['ROC-AUC']:.4f}"
        })
    df_compare = pd.DataFrame(rows)
    markdown_table = df_compare.to_markdown(index=False)
    logger.info(f"\nModel Performance Comparison Table:\n{markdown_table}")
    
    # Save comparison text report
    with open(os.path.join(REPORTS_DIR, 'model_comparison.md'), 'w') as f:
        f.write("# Model Comparison Summary\n\n")
        f.write(markdown_table)
        f.write("\n")
        
    return df_compare

def main():
    logger.info("Starting Flood Prediction Training Pipeline...")
    
    # Load and Preprocess
    df, X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess_data()
    
    # Perform EDA
    perform_eda_and_save_plots(df)
    
    # Train and Evaluate
    results, best_name, best_model, importances = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, features
    )
    
    # Save Comparison
    df_compare = save_comparison_table(results)
    
    # Package and Save Pipeline
    logger.info(f"Saving preprocessors and best model to {MODEL_PATH}...")
    pipeline = {
        'model': best_model,
        'model_name': best_name,
        'scaler': scaler,
        'features': features,
        'metrics': {
            'Accuracy': results[best_name]['Accuracy'],
            'Precision': results[best_name]['Precision'],
            'Recall': results[best_name]['Recall'],
            'F1-Score': results[best_name]['F1-Score'],
            'ROC-AUC': results[best_name]['ROC-AUC']
        },
        'comparison': df_compare.to_dict(orient='records'),
        'feature_importances': importances
    }
    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Training pipeline completed successfully.")

if __name__ == '__main__':
    main()
