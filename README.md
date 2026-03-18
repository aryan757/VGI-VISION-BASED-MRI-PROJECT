# VGI Vision-Based MRI Project: Brain Tumor Classification

A comprehensive machine learning pipeline and REST API for classifying brain tumors using MRI imagery. This project covers the entire ML lifecycle—from exploratory data analysis and modularized pipeline execution to deployment as a highly responsive inference service with integrated critical alerts.

## 🚀 Features

- **Procedural & Object-Oriented ML Pipelines:** Flexible ML implementations utilizing standard procedural scripts (`main.py`) and robust object-oriented designs (`main_oops.py`).
- **Modularized ML Architecture (`/src`):** Clean separation of concerns with dedicated modules for data loading, preprocessing, model selection, training, testing, and saving.
- **RESTful API Service (`api/app.py`):** High-performance image prediction API built with FastAPI to serve models for live inference.
- **Critical Alert System (`api/app_alert.py`):** Background WhatsApp notification system built with `PyWhatKit` to alert medical professionals regarding high-confidence, critical tumor predictions.

## 📁 System Architecture & Structure

```text
.
├── api/
│   ├── app.py                # Standard FastAPI application for ML model inference
│   └── app_alert.py          # Enhanced FastAPI app featuring WhatsApp background alerts
├── data/                     # Raw & processed dataset storage
├── model/                    # Serialized trained models (.pkl, .h5, etc.)
├── notebook/                 # Jupyter notebooks containing EDA and initial model prototypes
├── src/                      # Modularized core ML codebase
│   ├── data_loading/
│   ├── data_preprocessing/
│   ├── data_saving/
│   ├── model_selection/
│   ├── model_training/
│   ├── model_testing/
│   ├── model_saving/
│   └── main.py               # Orchestrator script executing the modular ML pipeline
├── main.py                   # Procedural ML pipeline script
├── main_oops.py              # Object-Oriented ML pipeline script
├── notification_alert.py     # Notification utility/helper logic
└── requirements.txt          # Python project dependencies
```

## 🛠️ Technology Stack

- **Data Science & ML:** Python, Scikit-learn, XGBoost, Pandas, Numpy
- **Deep Learning:** TensorFlow, Keras
- **Data Visualization:** Matplotlib, Seaborn
- **API framework:** FastAPI, Uvicorn, Python-Multipart
- **Utilities:** PyWhatKit (WhatsApp Messaging), Joblib (Model Serialization)

## ⚙️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aryan757/VGI-VISION-BASED-MRI-PROJECT.git
   cd my_ml_project_2
   ```

2. **Establish a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use: venv\Scripts\activate
   ```

3. **Install the project dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 💻 Usage Guide

### 1. Training the Models
Execute the complete machine learning training workflow using your preferred approach:
- **Object-Oriented Pipeline:**
  ```bash
  python main_oops.py
  ```
- **Modular Pipeline:**
  ```bash
  python src/main.py
  ```

### 2. Launching the Standard API
To spin up the standard FastAPI inference server:
```bash
uvicorn api.app:app --reload
```
Navigate to `http://127.0.0.1:8000/docs` to test endpoints via the interactive Swagger UI swagger interface.

### 3. Launching the Alerting API
To start the enhanced FastAPI server equipped with critical WhatsApp alert capabilities:
```bash
uvicorn api.app_alert:app --reload
```
*(Note: To utilize PyWhatKit's WhatsApp integration successfully, ensure WhatsApp Web is authorized and active within your computer's default browser.)*

## 🤝 Contribution & Maintenance
Make sure to create feature branches and track all changes. Ensure that the `.gitignore` correctly exclusions sensitive configuration schemas and large uncompressed datasets prior to performing `git push`.
