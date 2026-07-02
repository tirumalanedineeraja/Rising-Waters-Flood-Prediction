"""
Rising Waters: A Machine Learning Approach to Flood Prediction
Script: app.py
Description: Flask server implementation. Handles web routes, input validation, 
             logging, error handling, and interfaces with the ML predict pipeline.
"""

import os
import logging
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from predict import predict_flood_chance, load_pipeline

# Initialize Flask
app = Flask(__name__)
app.secret_key = 'rising_waters_secret_key_change_me'

# Setup Logging
log_file = os.path.join(os.path.dirname(__file__), 'app.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Preload Model Info
try:
    pipeline_data = load_pipeline()
    logger.info(f"Loaded ML pipeline on startup. Model Name: {pipeline_data['model_name']}")
except Exception as e:
    logger.warning(f"ML Pipeline model foods.save not found yet. Please run train_model.py. Error: {e}")
    pipeline_data = None

def validate_input(data):
    """
    Validates form input variables and returns errors if any.
    """
    errors = {}
    
    # Validation constraints
    ranges = {
        'Annual Rainfall': (100, 6000),
        'Seasonal Rainfall': (50, 3000),
        'Cloud Visibility': (0, 100),
        'Temperature': (-20, 60),
        'Humidity': (0, 100),
        'Pressure': (900, 1080),
        'Wind Speed': (0, 250)
    }
    
    for key, (min_val, max_val) in ranges.items():
        val_str = data.get(key, '').strip()
        if not val_str:
            errors[key] = f"{key} is required."
            continue
        try:
            val_float = float(val_str)
            if not (min_val <= val_float <= max_val):
                errors[key] = f"{key} must be between {min_val} and {max_val}."
        except ValueError:
            errors[key] = f"{key} must be a valid number."
            
    return errors

@app.route('/')
def home():
    """
    Home page route. Renders project details.
    """
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """
    Renders prediction page, handles prediction submissions, and conducts validation.
    """
    # Verify model is available
    global pipeline_data
    if pipeline_data is None:
        try:
            pipeline_data = load_pipeline()
        except Exception:
            flash("Model pipeline 'floods.save' is not trained yet. Please ask the system administrator to run training.", "danger")
            return render_template('predict.html', errors={"model": "Model file not found. Train first."})
            
    if request.method == 'POST':
        # Collect form inputs mapping directly to dataset names
        form_data = {
            'Annual Rainfall': request.form.get('annual_rainfall', ''),
            'Seasonal Rainfall': request.form.get('seasonal_rainfall', ''),
            'Cloud Visibility': request.form.get('cloud_visibility', ''),
            'Temperature': request.form.get('temperature', ''),
            'Humidity': request.form.get('humidity', ''),
            'Pressure': request.form.get('pressure', ''),
            'Wind Speed': request.form.get('wind_speed', '')
        }
        
        errors = validate_input(form_data)
        if errors:
            logger.warning(f"Form validation failed: {errors}")
            return render_template('predict.html', errors=errors, form_values=form_data)
            
        # Parse inputs to floats for prediction
        parsed_inputs = {k: float(v) for k, v in form_data.items()}
        logger.info(f"Running prediction with inputs: {parsed_inputs}")
        
        try:
            results = predict_flood_chance(parsed_inputs)
            logger.info(f"Prediction Output: Chance={results['flood_chance']}, Risk={results['risk_level']}")
            
            # Select target result page based on prediction severity
            if results['is_flood']:
                return render_template('result_flood.html', results=results, inputs=parsed_inputs)
            else:
                return render_template('result_noflood.html', results=results, inputs=parsed_inputs)
                
        except Exception as e:
            logger.error(f"Inference error occurred: {e}")
            flash(f"Inference processing failed: {e}", "danger")
            return render_template('predict.html', errors={"system": "Error running the prediction model."}, form_values=form_data)

    # For GET requests, render standard form
    return render_template('predict.html', errors=None, form_values={})

@app.route('/about')
def about():
    """
    Renders the about page containing project structure, EDA graphs, and training accuracy.
    """
    global pipeline_data
    if pipeline_data is None:
        try:
            pipeline_data = load_pipeline()
        except Exception:
            pass
            
    metrics = None
    comparison = None
    model_name = "N/A"
    feature_importances = None
    
    if pipeline_data is not None:
        metrics = pipeline_data.get('metrics')
        comparison = pipeline_data.get('comparison')
        model_name = pipeline_data.get('model_name')
        feature_importances = pipeline_data.get('feature_importances')
        
    return render_template(
        'about.html', 
        metrics=metrics, 
        comparison=comparison, 
        model_name=model_name,
        feature_importances=feature_importances
    )

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    """
    Renders the contact information page and handles message contact form inputs.
    """
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        message = request.form.get('message', '').strip()
        
        if not name or not email or not message:
            flash("All fields are required to send a message.", "warning")
            return render_template('contact.html', name=name, email=email, message=message)
            
        logger.info(f"Contact form message from {name} ({email}): {message}")
        flash("Thank you for reaching out! Your message has been logged.", "success")
        return render_template('contact.html', success=True)
        
    return render_template('contact.html')

# ----------------- Error Handlers -----------------

@app.errorhandler(404)
def page_not_found(e):
    logger.warning(f"404 error: {request.url}")
    return render_template('base.html', page_title="404 Not Found", custom_error="The page you are looking for does not exist. Please check the URL or return Home."), 404

@app.errorhandler(500)
def server_error(e):
    logger.error(f"500 error: {e}")
    return render_template('base.html', page_title="500 Server Error", custom_error="An unexpected internal server error occurred. Please contact the administrator or try again later."), 500

if __name__ == '__main__':
    # Flask startup
    app.run(debug=True, host='0.0.0.0', port=5000)
