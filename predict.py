"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Script: predict.py
Description: Loads the saved pipeline models, processes raw input parameters, 
             performs inference, and formats the output predictions.
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
import joblib

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'floods.save')

def load_pipeline():
    """
    Loads the serialized model and scaler dictionary.
    """
    if not os.path.exists(MODEL_PATH):
        logger.error(f"Model file not found at {MODEL_PATH}. Please run train_model.py first.")
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    
    pipeline = joblib.load(MODEL_PATH)
    return pipeline

def get_risk_assessment(probability):
    """
    Classifies flood probability into risk levels and returns relevant safety instructions.
    """
    percent = probability * 100
    if percent < 30:
        return {
            'risk_level': 'Low Risk',
            'alert_class': 'success',
            'recommended_action': 'Weather conditions are stable. No flood threat detected. Keep monitoring standard weather updates.',
            'is_flood': False
        }
    elif percent < 60:
        return {
            'risk_level': 'Moderate Risk',
            'alert_class': 'warning',
            'recommended_action': 'Elevated atmospheric variables. Stay alert. Check local drainage channels, clear blockage, and secure critical outdoor belongings.',
            'is_flood': False
        }
    elif percent < 85:
        return {
            'risk_level': 'High Risk',
            'alert_class': 'danger',
            'recommended_action': 'Flood warning! Significant heavy rainfall/low pressure observed. Pack an emergency go-bag, move electrical devices to higher floors, and monitor local authorities.',
            'is_flood': True
        }
    else:
        return {
            'risk_level': 'Severe Risk',
            'alert_class': 'danger',
            'recommended_action': 'IMMEDIATE EVACUATION RECOMMENDED. Extreme meteorological markers. Evacuate to local high ground or designated shelters immediately. Do not walk or drive through water.',
            'is_flood': True
        }

def predict_flood_chance(input_data):
    """
    Accepts a dictionary of raw input features, scales them, executes model inference,
    and returns detailed results.
    """
    pipeline = load_pipeline()
    model = pipeline['model']
    scaler = pipeline['scaler']
    features = pipeline['features']
    
    # Structure input data as DataFrame with exact feature order
    input_df = pd.DataFrame([input_data])[features]
    
    # Scale features
    scaled_features = scaler.transform(input_df)
    
    # Inference
    prob = model.predict_proba(scaled_features)[0, 1]
    pred = int(model.predict(scaled_features)[0])
    
    # Assess risk levels
    assessment = get_risk_assessment(prob)
    
    results = {
        'probability': prob,
        'probability_percent': f"{prob * 100:.1f}%",
        'flood_chance': f"{prob * 100:.1f}%",
        'noflood_chance': f"{(1 - prob) * 100:.1f}%",
        'prediction': pred,
        'risk_level': assessment['risk_level'],
        'alert_class': assessment['alert_class'],
        'recommended_action': assessment['recommended_action'],
        'is_flood': assessment['is_flood'],
        'model_name': pipeline.get('model_name', 'Classifier')
    }
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Predict flood probability from meteorological inputs.")
    parser.add_argument('--annual-rainfall', type=float, required=True, help="Annual rainfall in mm (e.g. 2000)")
    parser.add_argument('--seasonal-rainfall', type=float, required=True, help="Seasonal rainfall in mm (e.g. 800)")
    parser.add_argument('--cloud-visibility', type=float, required=True, help="Cloud visibility percentage 0-100 (e.g. 60)")
    parser.add_argument('--temperature', type=float, required=True, help="Temperature in Celsius (e.g. 25)")
    parser.add_argument('--humidity', type=float, required=True, help="Humidity percentage 0-100 (e.g. 85)")
    parser.add_argument('--pressure', type=float, required=True, help="Barometric pressure in hPa (e.g. 995)")
    parser.add_argument('--wind-speed', type=float, required=True, help="Wind speed in km/h (e.g. 35)")
    
    args = parser.parse_args()
    
    input_dict = {
        'Annual Rainfall': args.annual_rainfall,
        'Seasonal Rainfall': args.seasonal_rainfall,
        'Cloud Visibility': args.cloud_visibility,
        'Temperature': args.temperature,
        'Humidity': args.humidity,
        'Pressure': args.pressure,
        'Wind Speed': args.wind_speed
    }
    
    try:
        res = predict_flood_chance(input_dict)
        print("\n===========================================")
        print("FLOOD PREDICTION SYSTEM INFERENCE RESULT")
        print("===========================================")
        print(f"Model Used         : {res['model_name']}")
        print(f"Flood Chance       : {res['flood_chance']}")
        print(f"No-Flood Chance    : {res['noflood_chance']}")
        print(f"Risk Assessment    : {res['risk_level']}")
        print(f"Recommended Action : {res['recommended_action']}")
        print("===========================================\n")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
