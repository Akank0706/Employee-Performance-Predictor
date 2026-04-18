import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

# Add src to path so we can import predict module if needed
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.predict import predict_performance

st.set_page_config(page_title="Employee Performance Predictor", page_icon="🏢", layout="wide")

# Custom CSS for Professional UI
st.markdown("""
    <style>
    .main { background-color: #0f172a; color: #f8fafc; }
    h1, h2, h3 { color: #38bdf8 !important; }
    .stButton>button { background-color: #0284c7; color: white; border-radius: 5px; width: 100%; font-weight: bold; border: none; }
    .stButton>button:hover { background-color: #0369a1; border: none;}
    .metric-card { 
        background-color: #1e293b; 
        padding: 20px; 
        border-radius: 10px; 
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3); 
        margin-bottom: 20px;
        text-align: center;
        border: 1px solid #334155;
    }
    .metric-card h3 { color: #94a3b8 !important; font-size: 1rem; margin-bottom: 10px;}
    .metric-card h1 { color: #f8fafc !important; font-size: 2rem; margin: 0;}
    [data-testid="stSidebar"] {
        background-color: #1e293b;
    }
    .stSelectbox label, .stNumberInput label, .stSlider label { color: #cbd5e1 !important; }
    div[data-testid="stForm"] { background-color: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 20px;}
    </style>
""", unsafe_allow_html=True)

# Load data gracefully
@st.cache_data
def load_data():
    try:
        return pd.read_csv("data/employee_data.csv")
    except Exception:
        return pd.DataFrame()

df = load_data()

st.title("🏢 Employee Performance Predictor Dashboard")
st.markdown("A professional application utilizing machine learning to predict and analyze employee performance based on historical HR data.")

# Create tabs for sections
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview & Insights", "📈 Model Performance", "🔑 Feature Importance", "🔮 Prediction Interface"])

with tab1:
    st.header("Section 1 & 2: Overview & Data Insights")
    
    if df.empty:
        st.warning("Data not found. Please run main.py to generate dataset.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown(f"<div class='metric-card'><h3>Total Employees</h3><h1>{len(df):,}</h1></div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='metric-card'><h3>Avg Salary</h3><h1>${df['salary'].mean():,.0f}</h1></div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='metric-card'><h3>Avg Experience</h3><h1>{df['experience_years'].mean():.1f} Yrs</h1></div>", unsafe_allow_html=True)
        col4.markdown(f"<div class='metric-card'><h3>Avg Attendance</h3><h1>{df['attendance_rate'].mean():.1f}%</h1></div>", unsafe_allow_html=True)
        
        st.markdown("### Interactive Plots")
        
        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.histogram(df, x="performance_label", color="performance_label", 
                                title="Performance Label Distribution",
                                color_discrete_map={"Low": "#ef4444", "Medium": "#f59e0b", "High": "#10b981"},
                                category_orders={"performance_label": ["Low", "Medium", "High"]})
            fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#cbd5e1")
            st.plotly_chart(fig1, use_container_width=True)
            
        with c2:
            fig2 = px.box(df, x="performance_label", y="salary", color="gender",
                          title="Salary by Performance Label & Gender",
                          color_discrete_sequence=px.colors.qualitative.Pastel)
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#cbd5e1")
            st.plotly_chart(fig2, use_container_width=True)
            
        st.markdown("### Numeric Correlation Heatmap")
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", title="Feature Correlations", color_continuous_scale="Tealgrn")
        fig_corr.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#cbd5e1")
        st.plotly_chart(fig_corr, use_container_width=True)

with tab2:
    st.header("Section 3: Model Performance")
    colA, colB = st.columns([1.5, 1])
    with colA:
        st.subheader("Confusion Matrix")
        try:
            st.image("outputs/plots/confusion_matrix.png", use_container_width=True)
        except Exception:
            st.info("Run main.py to train model and generate plots.")
            
    with colB:
        st.subheader("Model Insights")
        st.markdown("""
        **Training Overview:**
        - **Algorithm**: Random Forest Classifier
        - **Task**: Multi-class classification (High, Medium, Low)
        - **Data Handling**: Missing value imputation, Feature scaling, Categorical Encoding.
        
        *Refer to the standard console output of main.py for full classification reports.*
        """)
        
with tab3:
    st.header("Section 5: Feature Importance")
    st.markdown("Understanding which features drive employee performance according to the Random Forest model.")
    try:
        st.image("outputs/plots/feature_importance.png", width=800)
    except Exception:
        st.info("Run main.py to train model and generate plots.")
        
with tab4:
    st.header("Section 4: Prediction Interface")
    st.markdown("Input employee data to predict their performance tier.")
    
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.slider("Age", 20, 65, 30)
            gender = st.selectbox("Gender", ["Male", "Female", "Non-Binary"])
            department = st.selectbox("Department", ['IT', 'HR', 'Sales', 'Marketing', 'Finance'])
            
        with col2:
            experience = st.number_input("Experience (Years)", 0, 40, 5)
            salary = st.number_input("Salary ($)", 30000, 200000, 65000, step=1000)
            training = st.slider("Training Hours", 0, 200, 40)
            
        with col3:
            projects = st.number_input("Projects Completed", 0, 50, 5)
            attendance = st.slider("Attendance Rate (%)", 0.0, 100.0, 85.0)
            prev_rating = st.slider("Previous Performance Score", 1.0, 5.0, 3.0)
            
        submit_button = st.form_submit_button("Predict Performance")
        
        if submit_button:
            input_dict = {
                'age': age,
                'gender': gender,
                'department': department,
                'experience_years': experience,
                'salary': salary,
                'training_hours': training,
                'projects_completed': projects,
                'attendance_rate': attendance,
                'performance_score_previous': prev_rating
            }
            
            try:
                label, confidence, probs, classes = predict_performance(input_dict)
                st.success("Prediction Complete!")
                
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    color = "#10b981" if label == "High" else "#f59e0b" if label == "Medium" else "#ef4444"
                    st.markdown(f"<div style='background-color: #0f172a; padding: 20px; border-radius: 10px; border: 1px solid #334155; text-align: center;'><h3 style='color: #cbd5e1 !important;'>Predicted Class</h3><h1 style='color: {color} !important; font-size: 3rem; margin: 10px 0;'>{label}</h1><h4 style='color: #94a3b8 !important;'>Confidence: {confidence*100:.1f}%</h4></div>", unsafe_allow_html=True)
                    
                with res_col2:
                    fig_probs = go.Figure(data=[go.Bar(
                        x=classes, 
                        y=probs, 
                        marker_color=['#10b981' if c == 'High' else '#f59e0b' if c == 'Medium' else '#ef4444' for c in classes]
                    )])
                    fig_probs.update_layout(
                        title="Class Probabilities", 
                        height=250, 
                        margin=dict(l=0, r=0, t=30, b=0),
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#cbd5e1"
                    )
                    st.plotly_chart(fig_probs, use_container_width=True)
            except Exception as e:
                st.error(f"Error making prediction: {e}. Please ensure the model is trained by running main.py.")
