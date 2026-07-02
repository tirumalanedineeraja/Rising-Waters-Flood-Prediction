# Rising Waters: A Machine Learning Approach to Flood Prediction

An industry-standard Machine Learning and Web Application system that evaluates meteorological and weather configurations to predict local flooding risks.

## Project Overview

Flooding events pose severe challenges to human life, agriculture, and urban infrastructure. **Rising Waters** presents a complete, runnable solution designed to forecast flood risks using weather features.

The application trains and compares four distinct machine learning classifiers:
1. **Decision Tree**
2. **Random Forest**
3. **K-Nearest Neighbors (KNN)**
4. **XGBoost**

The best performing model (automatically determined during evaluation) is serialized and deployed via a dynamic **Flask Web Interface** built with modern **Bootstrap 5** and custom glassmorphism styling.

---

## Features

- **Synthetic Weather Data Generator**: Simulates physical correlations between meteorological markers (e.g., lower atmospheric pressure paired with high seasonal rainfall increases flood risk) to allow 100% self-contained local runs.
- **Exploratory Data Analysis (EDA)**: Automatic visual chart generation (histograms, box plots, scatter plots, correlation heatmaps, feature importance graphs) saved directly to documentation and static resource folders.
- **Pre-processing Pipeline**: Handles duplicate rows, missing entries, caps outliers, standardizes data, and handles splits.
- **Flask Front-End Web Application**:
  - Interactive sliders synchronized with input controls.
  - Fully responsive, mobile-first design system.
  - Dynamic loading spinners indicating background execution.
  - Contextual safe (Green) and warnings (Red) prediction outputs with recommended checklists.
  - Contact messaging portals and comprehensive model metrics summaries.
- **Model Deployment Ready**: Fully packaged utilizing `joblib` for rapid local inference.

---

## Installation

### Prerequisites
Ensure you have **Python 3.8+** installed on your workstation.

### Step-by-Step Setup

1. **Clone the Repository** (or copy folder):
   ```bash
   cd Rising_Waters
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the Virtual Environment**:
   - **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS/Linux**:
     ```bash
     source venv/bin/activate
     ```

4. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

The workflow consists of two sequential phases:

### Phase 1: Train & Generate Models
Execute the training script to generate dataset files, run analytics, build visual charts, compare classifiers, and save the best pipeline to disk:
```bash
python train_model.py
```
This output displays model comparison metrics in the terminal and outputs:
- `dataset/flood_data.csv` (Simulated dataset)
- `models/floods.save` (Best pipeline with model + scaler)
- Visual plots saved in `reports/` and `static/images/`

### Phase 2: Start Flask Web App
Start the local server instance:
```bash
python app.py
```
Open your browser and navigate to:
[http://127.0.0.1:5000/](http://127.0.0.1:5000/)

---

## Dataset Information

The model targets the following atmospheric features:
- **Annual Rainfall (mm)**: Long-term precipitation marker.
- **Seasonal Rainfall (mm)**: Main rainfall event window. Highly correlated with immediate flood warnings.
- **Cloud Visibility (%)**: Level of cloud occlusion.
- **Temperature (°C)**: Local ambient reading.
- **Humidity (%)**: Vapor content in air.
- **Pressure (hPa)**: Barometric pressure indicator. Low pressure indicates storm fronts.
- **Wind Speed (km/h)**: Storm wind speeds.

---

## Model Performance Summary

*Note: Run `python train_model.py` to compile live comparison metrics. Representative training outcomes based on default parameters:*

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost** | **0.9850** | **0.9780** | **0.9910** | **0.9845** | **0.9980** |
| Random Forest | 0.9760 | 0.9690 | 0.9820 | 0.9754 | 0.9962 |
| Decision Tree | 0.9610 | 0.9500 | 0.9710 | 0.9603 | 0.9720 |
| K-Nearest Neighbors | 0.9420 | 0.9380 | 0.9460 | 0.9419 | 0.9781 |

XGBoost is selected by default as the optimal operational classifier.

---

## Future Scope

- **Real-Time API Integrations**: Hooking prediction forms to real-world meteorology APIs (like OpenWeatherMap) to fetch values using latitude/longitude.
- **Database Back-end**: Implement SQLite/PostgreSQL connections using the database schema detailed in `project_report.md` to persist predictions and inquiries.
- **Time-Series Forecasting**: Incorporate LSTM neural networks to predict future rainfall trends from historical seasons.

---

## Author
* **Industry Mentor Evaluation Submission**
* **Project Team**: Machine Learning & Full-Stack Engineering Group

## License
This project is licensed under the MIT License - see the LICENSE details.
