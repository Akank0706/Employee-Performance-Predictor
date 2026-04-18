import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_generator import generate_data
from src.preprocessing import preprocess_data, load_data
from src.train_model import train_models
from src.evaluate_model import evaluate_and_plot

def main():
    print("="*50)
    print("🚀 INIT: Employee Performance Predictor Pipeline")
    print("="*50)

    # Step 1: Generate dataset
    print("\n--- Step 1: Generating Dataset ---")
    data_path = 'data/employee_data.csv'
    generate_data(num_samples=2000, output_path=data_path)

    # Step 1.5: Optional Data Understanding (Distributions, Heatmaps) for outputs/plots/
    print("\n--- Generating Additional EDA Plots ---")
    os.makedirs('outputs/plots', exist_ok=True)
    df = load_data(data_path)
    
    # Customize seaborn style for professional reporting
    sns.set_theme(style="whitegrid")
    
    # Class distribution plot
    plt.figure(figsize=(8, 6))
    sns.countplot(x='performance_label', data=df, order=['Low', 'Medium', 'High'], palette='mako')
    plt.title('Class Distribution')
    plt.xlabel('Performance Label')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('outputs/plots/class_distribution.png', dpi=300)
    plt.close()
    
    # Correlation Map
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=['number'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('outputs/plots/correlation_heatmap.png', dpi=300)
    plt.close()
    print("Saved outputs/plots/class_distribution.png and outputs/plots/correlation_heatmap.png")
    
    # Step 2 & 3: Preprocess & Train Split
    print("\n--- Step 2: Preprocessing Data ---")
    X_train, X_test, y_train, y_test, preprocessor, le, feature_names = preprocess_data(df)
    
    print("\n--- Step 3: Training Models ---")
    lr_model, rf_model = train_models(X_train, y_train)
    
    # Step 4: Evaluate Model & Generate Additional Plots
    print("\n--- Step 4: Evaluating Final Model (Random Forest) ---")
    evaluate_and_plot(rf_model, X_test, y_test, le, feature_names)
    
    print("\n" + "="*50)
    print("✅ PIPELINE EXECUTION COMPLETE!")
    print("You can now launch the dashboard by running:")
    print("    streamlit run dashboard/dashboard.py")
    print("="*50)

if __name__ == "__main__":
    main()
