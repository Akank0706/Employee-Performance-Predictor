import joblib
import pandas as pd

def predict_performance(input_data_dict):
    """
    Given a dictionary of features, load preprocessor & model and return predicted label & probabilities
    """
    try:
        model = joblib.load('models/model.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        le = joblib.load('models/label_encoder.pkl')
    except Exception as e:
        raise Exception("Models not found. Train the model first.") from e

    # Create DataFrame from input
    df_input = pd.DataFrame([input_data_dict])
    
    # Preprocess
    X_processed = preprocessor.transform(df_input)
    
    # Predict
    pred_encoded = model.predict(X_processed)
    pred_probs = model.predict_proba(X_processed)
    
    pred_label = le.inverse_transform(pred_encoded)[0]
    
    # Get highest confidence score
    confidence = max(pred_probs[0])
    
    return pred_label, confidence, pred_probs[0], le.classes_
