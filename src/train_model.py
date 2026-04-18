from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def train_models(X_train, y_train):
    """Train multiple models and return the best one."""
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(rf_model, 'models/model.pkl')
    print("Final Model (Random Forest) saved to models/model.pkl")
    
    return lr_model, rf_model
