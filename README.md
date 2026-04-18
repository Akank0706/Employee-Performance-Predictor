# Employee Performance Predictor using Data Analytics

## 🏢 Project Overview
The **Employee Performance Predictor** is a fully functional data science and machine learning pipeline built to predict employee performance levels based on various HR metrics. It provides an end-to-end structure—from synthetic data generation and data wrangling to model training and deployment via an interactive dashboard.

## 🎯 Problem Statement
Organizations struggle to objectively assess and predict employee performance before it impacts critical business outcomes. This project implements a machine learning system to analyze historical employee data and identify patterns related to high or low performance.

## 💡 Business Value
- **Proactive Management**: HR and management can offer tailored support to low-predicted performers.
- **Fair Assessments**: Reduces human bias in recognizing top talent by utilizing empirical data.
- **Resource Allocation**: Guides training and project allocation depending on current expected performance.

## ⚙️ Tech Stack
- **Python 3**
- **Data Manipulation**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`
- **Model Serialization**: `joblib`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Frontend / Dashboard**: `streamlit`

## 📁 Architecture
```
Employee-Performance-Predictor/
├── data/                       # Generated dataset (employee_data.csv)
├── models/                     # Trained models, encoders, and pipelines
├── src/                        # Core ML logic (modular files)
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── dashboard/                  # Streamlit UI
│   └── dashboard.py
├── outputs/                    # Exported visualizations and plots
│   └── plots/
├── requirements.txt            # Dependencies
├── README.md                   # Documentation
└── main.py                     # Execution pipeline
```

## 🚀 How to Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Pipeline (Data Generation & Model Training)**
   ```bash
   python main.py
   ```

3. **Launch the Dashboard**
   ```bash
   streamlit run dashboard/dashboard.py
   ```

## 📊 Results & Functionality
When `main.py` is executed, it successfully builds an optimal **Random Forest** classification model, validating with appropriate metrics (Accuracy, Confusion Matrix, Classification Report).
- Evaluates metrics like **Attendance Rate**, **Training Hours**, and **Past Performance**.
- Explains the model logic via **Feature Importances**.
- Advanced dynamic UI via Streamlit highlighting individual employee performance tiers.

## 🌱 Future Improvements
- Integrate **SHAP** for deeper local insights into individual employee predictions.
- Add real-time database support (e.g., PostgreSQL or MongoDB) instead of a CSV file.
- Deploy the Streamlit dashboard on a cloud platform (AWS, GCP, or Heroku).
