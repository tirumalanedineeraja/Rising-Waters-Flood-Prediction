# Project Report - Rising Waters: A Machine Learning Approach to Flood Prediction

This documentation report outlines the target architecture, diagrams, schemas, and specifications for the Rising Waters project.

---

## 1. System Architecture
The application runs on a three-tier web application architecture:
1. **Presentation Layer (Front-End)**: Responsive Bootstrap 5 layout with glassmorphism styling, synchronized range sliders, dynamic loading spinner, and contextual safe/danger output themes.
2. **Application Layer (Back-End)**: Flask web server hosting routes, input validation rules, and inference triggers.
3. **Analytics & Modeling Layer (ML Engine)**: Pipelines generated via Scikit-Learn and XGBoost, standardizing weather matrices, evaluating metrics, and generating prediction outputs.

### System Architecture Diagram
```mermaid
graph TD
    User([User Browser]) -->|HTTP POST Request| Flask[Flask Web Server]
    Flask -->|Form Input Validation| Validator[Input Validator]
    Validator -->|Clean Parameters| MLEngine[ML Inference Engine]
    MLEngine -->|Load Model weights| SavedModel[(floods.save)]
    MLEngine -->|Standardize Data| Scaler[StandardScaler]
    MLEngine -->|Classify/Predict| Predictor[Ensemble Classifier]
    Predictor -->|Return Probabilities| Flask
    Flask -->|Generate Logs| LogFile[(app.log)]
    Flask -->|Render green/red UI templates| User
```

---

## 2. Process Flowcharts & Diagrams

### Logical System Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Input[User enters Weather Parameters]
    Input --> Validate{Is input valid?}
    Validate -- No --> Error[Render Prediction page with Alert validation message]
    Error --> Input
    Validate -- Yes --> LoadModel[Load floods.save Pipeline]
    LoadModel --> Standardize[Standardize Features using StandardScaler]
    Standardize --> Predict[Run Model Inference]
    Predict --> Evaluate{Is Flood Chance >= 60%?}
    Evaluate -- Yes --> AlertUI[Render Red UI - result_flood.html]
    Evaluate -- No --> SafeUI[Render Green UI - result_noflood.html]
    AlertUI --> End([End])
    SafeUI --> End
```

### Use Case Diagram
```mermaid
left_to_right_direction
actor User as "End User"
actor Dev as "System Administrator / Data Scientist"

rectangle System {
    usecase UC1 as "Browse Home & Project Details"
    usecase UC2 as "Input Meteorological Readings"
    usecase UC3 as "View Flood Chance & Action Plans"
    usecase UC4 as "Send Enquiries via Contact Form"
    usecase UC5 as "Run Model Training Pipeline"
    usecase UC6 as "Review Model Evaluation & Comparison"
}

User --> UC1
User --> UC2
User --> UC3
User --> UC4
User --> UC6

Dev --> UC5
Dev --> UC6
```

### Class Diagram
```mermaid
classDiagram
    class FlaskApp {
        +home() Response
        +predict() Response
        +about() Response
        +contact() Response
        +validate_input(data: dict) dict
    }
    class MLPipeline {
        +model: BaseEstimator
        +model_name: String
        +scaler: StandardScaler
        +features: list
        +metrics: dict
        +comparison: list
        +feature_importances: dict
    }
    class InferenceEngine {
        +load_pipeline() dict
        +predict_flood_chance(input_data: dict) dict
        +get_risk_assessment(probability: float) dict
    }
    FlaskApp --> InferenceEngine : Invokes
    InferenceEngine --> MLPipeline : Loads
```

### Sequence Diagram (Prediction Process)
```mermaid
sequenceDiagram
    autonumber
    actor User as User Browser
    participant Flask as Flask Back-End
    participant Pred as Inference Engine
    participant Model as Pipeline Model

    User->>Flask: POST /predict (Form parameters)
    activate Flask
    Flask->>Flask: Run validate_input()
    alt Validation Failed
        Flask-->>User: Renders predict.html with inline validation warnings
    else Validation Successful
        Flask->>Pred: predict_flood_chance(form_inputs)
        activate Pred
        Pred->>Model: Load floods.save pipeline
        activate Model
        Model-->>Pred: Return Scaler and Best Classifier
        deactivate Model
        Pred->>Pred: Standardize inputs
        Pred->>Pred: Compute Class probabilities
        Pred->>Pred: get_risk_assessment()
        Pred-->>Flask: Return Assessment and probability JSON
        deactivate Pred
        Flask->>Flask: Log interaction to app.log
        alt Flood Predicted (Chance >= 60%)
            Flask-->>User: Render result_flood.html (Red danger UI)
        else Safe/No Flood (Chance < 60%)
            Flask-->>User: Render result_noflood.html (Green safe UI)
        end
    end
    deactivate Flask
```

### Activity Diagram
```mermaid
stateDiagram-v2
    [*] --> FormInput : Access Predict Page
    FormInput --> ValidationState : Click 'Compute Flood Probability'
    state ValidationState <<choice>>
    ValidationState --> FormError : Form Inputs Invalid
    FormError --> FormInput : Correct parameters
    ValidationState --> InferenceProcessing : Form Inputs Valid
    
    state InferenceProcessing {
        [*] --> LoadModelFile
        LoadModelFile --> FeatureScaling
        FeatureScaling --> RunClassification
    }
    
    InferenceProcessing --> SeverityEvaluation
    state SeverityEvaluation <<choice>>
    SeverityEvaluation --> SafeOutput : Probability < 60%
    SeverityEvaluation --> WarningOutput : Probability >= 60%
    
    SafeOutput --> [*] : Display result_noflood.html
    WarningOutput --> [*] : Display result_flood.html
```

---

## 3. Database Design

While the main application reads model parameters on demand, a logging schema is designed to track historical prediction requests, allowing environmental analysts to audit local weather patterns over time.

### Entity-Relationship (ER) Diagram
```mermaid
erDiagram
    METEOROLOGICAL_READING {
        int id PK
        timestamp created_at
        float annual_rainfall
        float seasonal_rainfall
        float cloud_visibility
        float temperature
        float humidity
        float pressure
        float wind_speed
    }
    PREDICTION_LOG {
        int id PK
        int reading_id FK
        float flood_chance_percent
        string risk_level
        boolean flood_predicted
        string model_used
    }
    CONTACT_MESSAGE {
        int id PK
        string name
        string email
        text message
        timestamp submitted_at
    }

    METEOROLOGICAL_READING ||--|| PREDICTION_LOG : "generates"
```

### Database Schema DDL (SQL)
```sql
CREATE TABLE meteorological_reading (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    annual_rainfall REAL NOT NULL,
    seasonal_rainfall REAL NOT NULL,
    cloud_visibility REAL NOT NULL,
    temperature REAL NOT NULL,
    humidity REAL NOT NULL,
    pressure REAL NOT NULL,
    wind_speed REAL NOT NULL
);

CREATE TABLE prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_id INTEGER NOT NULL,
    flood_chance_percent REAL NOT NULL,
    risk_level VARCHAR(30) NOT NULL,
    flood_predicted BOOLEAN NOT NULL,
    model_used VARCHAR(50) NOT NULL,
    FOREIGN KEY (reading_id) REFERENCES meteorological_reading(id) ON DELETE CASCADE
);

CREATE TABLE contact_message (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(100) NOT NULL,
    message TEXT NOT NULL,
    submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```
