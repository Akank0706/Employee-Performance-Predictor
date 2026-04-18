import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

def load_data(filepath="data/employee_data.csv"):
    return pd.read_csv(filepath)

def preprocess_data(df, target_col='performance_label', save_preprocessor=True):
    """Preprocess the dataset: handle missing values, encode categoricals, scale features."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Define column types
    categorical_cols = ['gender', 'department']
    numeric_cols = ['age', 'experience_years', 'salary', 'training_hours', 
                    'projects_completed', 'attendance_rate', 'performance_score_previous']
    
    # Preprocessing pipelines for both numeric and categorical data
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Label encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    # Fit & transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names after transformation
    cat_feature_names = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_cols)
    feature_names = numeric_cols + list(cat_feature_names)
    
    if save_preprocessor:
        os.makedirs('models', exist_ok=True)
        joblib.dump(preprocessor, 'models/preprocessor.pkl')
        joblib.dump(le, 'models/label_encoder.pkl')
        joblib.dump(feature_names, 'models/feature_names.pkl')
        print("Preprocessor and label encoder saved to models/")
        
    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, le, feature_names
