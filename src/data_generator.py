import pandas as pd
import numpy as np
import os

def generate_data(num_samples=1000, output_path="data/employee_data.csv"):
    """Generates a synthetic employee dataset."""
    np.random.seed(42)
    
    # Independent variables
    age = np.random.randint(22, 60, num_samples)
    gender = np.random.choice(['Male', 'Female', 'Non-Binary'], num_samples, p=[0.48, 0.48, 0.04])
    department = np.random.choice(['IT', 'HR', 'Sales', 'Marketing', 'Finance'], num_samples)
    experience_years = np.clip(age - np.random.randint(20, 24, num_samples), 1, 40)
    salary = np.random.randint(40000, 150000, num_samples)
    training_hours = np.random.randint(10, 100, num_samples)
    projects_completed = np.random.randint(1, 20, num_samples)
    attendance_rate = np.random.uniform(70.0, 100.0, num_samples)
    previous_score = np.random.uniform(1.0, 5.0, num_samples)
    
    # Dependent variable logic (High / Medium / Low)
    # High -> high training, high projects, high attendance, high previous score
    score = (training_hours / 100.0 * 0.2) + (projects_completed / 20.0 * 0.3) + \
            (attendance_rate / 100.0 * 0.3) + (previous_score / 5.0 * 0.2)
            
    # Add some noise
    score += np.random.normal(0, 0.05, num_samples)
    
    performance_label = []
    for s in score:
        if s > 0.75:
            performance_label.append('High')
        elif s < 0.50:
            performance_label.append('Low')
        else:
            performance_label.append('Medium')
            
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'department': department,
        'experience_years': experience_years,
        'salary': salary,
        'training_hours': training_hours,
        'projects_completed': projects_completed,
        'attendance_rate': np.round(attendance_rate, 2),
        'performance_score_previous': np.round(previous_score, 2),
        'performance_label': performance_label
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully at {output_path} with {num_samples} records.")
    return df

if __name__ == "__main__":
    generate_data()
