import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

def evaluate_and_plot(model, X_test, y_test, label_encoder, feature_names):
    """Evaluate model and save plots to outputs/plots/"""
    os.makedirs('outputs/plots', exist_ok=True)
    
    y_pred = model.predict(X_test)
    
    # 1. Metrics & Reports
    acc = accuracy_score(y_test, y_pred)
    class_names = label_encoder.classes_
    report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    
    print(f"\nModel Accuracy: {acc:.4f}\n")
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=class_names))
    
    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('outputs/plots/confusion_matrix.png', dpi=300)
    plt.close()
    print("Saved outputs/plots/confusion_matrix.png")
    
    # 3. Feature Importance Plot
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Take top 10 features for cleaner plot
        top_n = min(10, len(feature_names))
        top_indices = indices[:top_n]
        
        plt.figure(figsize=(10, 6))
        plt.title("Top Feature Importances")
        plt.bar(range(top_n), importances[top_indices], align="center", color='skyblue')
        plt.xticks(range(top_n), [feature_names[i] for i in top_indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('outputs/plots/feature_importance.png', dpi=300)
        plt.close()
        print("Saved outputs/plots/feature_importance.png")
