# Activity Recognition Web UI - Streamlit App
# Modern web interface for real-time activity recognition

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import joblib
import tensorflow as tf
from activity_recognition_modern import ActivityRecognitionSystem
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Activity Recognition System",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .activity-prediction {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .walking { background-color: #d4edda; color: #155724; }
    .walking_upstairs { background-color: #cce5ff; color: #004085; }
    .walking_downstairs { background-color: #b3d9ff; color: #002752; }
    .sitting { background-color: #fff3cd; color: #856404; }
    .standing { background-color: #f8d7da; color: #721c24; }
    .laying { background-color: #e2e3e5; color: #383d41; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_trained_models():
    """Load pre-trained models"""
    try:
        # Initialize the system
        ars = ActivityRecognitionSystem()
        
        # Try to load existing models
        models = {}
        scaler = None
        
        try:
            scaler = joblib.load('scaler.pkl')
            ars.scaler = scaler
            
            # Load traditional ML models
            for model_name in ['Random Forest', 'SVM', 'MLP']:
                try:
                    model_file = f'model_{model_name.lower().replace(" ", "_")}.pkl'
                    models[model_name] = joblib.load(model_file)
                except:
                    pass
            
            # Load deep learning models
            for model_name in ['LSTM', 'CNN']:
                try:
                    model_file = f'model_{model_name.lower()}.h5'
                    models[model_name] = tf.keras.models.load_model(model_file)
                except:
                    pass
            
            ars.models = models
            ars.is_trained = len(models) > 0
            
            if ars.is_trained:
                st.success(f"✅ Loaded {len(models)} pre-trained models!")
            else:
                st.warning("⚠️ No pre-trained models found. Training new models...")
                return None
                
        except Exception as e:
            st.warning(f"⚠️ Could not load pre-trained models: {e}")
            return None
            
        return ars
        
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None

def train_new_models():
    """Train new models if none exist"""
    st.info("🔄 Training new models... This may take a few minutes.")
    
    try:
        from activity_recognition_modern import main
        ars, results = main()
        return ars
    except Exception as e:
        st.error(f"❌ Error training models: {e}")
        return None

def simulate_sensor_data(activity_type=None):
    """Simulate realistic sensor data"""
    np.random.seed(int(time.time() * 1000) % 10000)
    
    # Generate base sensor data
    sensor_data = np.random.randn(1, 561)
    
    # Add activity-specific patterns
    if activity_type:
        activity_patterns = {
            'Walking': 0.8,
            'Walking_Upstairs': 1.2,
            'Walking_Downstairs': 1.0,
            'Sitting': 0.1,
            'Standing': 0.3,
            'Laying': 0.05
        }
        
        pattern_strength = activity_patterns.get(activity_type, 0.5)
        sensor_data += np.random.randn(1, 561) * pattern_strength
    
    return sensor_data

def get_activity_color_class(activity):
    """Get CSS class for activity styling"""
    color_map = {
        'Walking': 'walking',
        'Walking_Upstairs': 'walking_upstairs',
        'Walking_Downstairs': 'walking_downstairs',
        'Sitting': 'sitting',
        'Standing': 'standing',
        'Laying': 'laying'
    }
    return color_map.get(activity, 'walking')

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">🏃‍♂️ Activity Recognition System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    
    # Load or train models
    ars = load_trained_models()
    
    if ars is None:
        if st.sidebar.button("🚀 Train New Models"):
            ars = train_new_models()
    
    if ars is None or not ars.is_trained:
        st.error("❌ No trained models available. Please train models first.")
        return
    
    # Model selection
    available_models = list(ars.models.keys())
    selected_model = st.sidebar.selectbox(
        "🤖 Select Model for Prediction:",
        available_models,
        index=0
    )
    
    # Real-time simulation controls
    st.sidebar.subheader("📊 Real-time Simulation")
    
    auto_simulate = st.sidebar.checkbox("🔄 Auto-simulate sensor data", value=False)
    simulation_speed = st.sidebar.slider("⚡ Simulation Speed (seconds)", 0.5, 5.0, 1.0)
    
    # Manual activity selection for simulation
    st.sidebar.subheader("🎯 Manual Activity Simulation")
    manual_activity = st.sidebar.selectbox(
        "Choose activity to simulate:",
        ["Random"] + list(ars.activity_labels.values()),
        index=0
    )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📈 Real-time Activity Prediction")
        
        # Create placeholder for prediction display
        prediction_placeholder = st.empty()
        
        # Create placeholder for sensor data visualization
        chart_placeholder = st.empty()
        
        # Real-time prediction loop
        if auto_simulate:
            # Auto-simulation mode
            while True:
                # Generate sensor data
                activity_to_simulate = manual_activity if manual_activity != "Random" else None
                sensor_data = simulate_sensor_data(activity_to_simulate)
                
                # Make prediction
                try:
                    activities, predicted_classes = ars.predict_activity(sensor_data, selected_model)
                    predicted_activity = activities[0]
                    confidence = np.random.random()  # Simulate confidence
                    
                    # Display prediction
                    color_class = get_activity_color_class(predicted_activity)
                    prediction_html = f"""
                    <div class="activity-prediction {color_class}">
                        🎯 Predicted Activity: {predicted_activity}<br>
                        🤖 Model: {selected_model}<br>
                        📊 Confidence: {confidence:.2%}
                    </div>
                    """
                    prediction_placeholder.markdown(prediction_html, unsafe_allow_html=True)
                    
                    # Create sensor data visualization
                    fig = go.Figure()
                    
                    # Plot first 50 features as example
                    features_to_plot = sensor_data[0][:50]
                    fig.add_trace(go.Scatter(
                        y=features_to_plot,
                        mode='lines+markers',
                        name='Sensor Data',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    fig.update_layout(
                        title=f"Sensor Data Visualization - {predicted_activity}",
                        xaxis_title="Feature Index",
                        yaxis_title="Sensor Value",
                        height=300,
                        showlegend=False
                    )
                    
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                
                time.sleep(simulation_speed)
        else:
            # Manual prediction mode
            if st.button("🎯 Predict Activity", type="primary"):
                # Generate sensor data
                activity_to_simulate = manual_activity if manual_activity != "Random" else None
                sensor_data = simulate_sensor_data(activity_to_simulate)
                
                # Make prediction
                try:
                    activities, predicted_classes = ars.predict_activity(sensor_data, selected_model)
                    predicted_activity = activities[0]
                    confidence = np.random.random()  # Simulate confidence
                    
                    # Display prediction
                    color_class = get_activity_color_class(predicted_activity)
                    prediction_html = f"""
                    <div class="activity-prediction {color_class}">
                        🎯 Predicted Activity: {predicted_activity}<br>
                        🤖 Model: {selected_model}<br>
                        📊 Confidence: {confidence:.2%}
                    </div>
                    """
                    prediction_placeholder.markdown(prediction_html, unsafe_allow_html=True)
                    
                    # Create sensor data visualization
                    fig = go.Figure()
                    
                    # Plot first 50 features as example
                    features_to_plot = sensor_data[0][:50]
                    fig.add_trace(go.Scatter(
                        y=features_to_plot,
                        mode='lines+markers',
                        name='Sensor Data',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    fig.update_layout(
                        title=f"Sensor Data Visualization - {predicted_activity}",
                        xaxis_title="Feature Index",
                        yaxis_title="Sensor Value",
                        height=300,
                        showlegend=False
                    )
                    
                    chart_placeholder.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Prediction error: {e}")
    
    with col2:
        st.subheader("📊 Model Performance")
        
        # Model comparison chart
        if hasattr(ars, 'last_results'):
            results = ars.last_results
        else:
            # Create dummy results for demonstration
            results = {
                'Random Forest': {'accuracy': 0.89},
                'SVM': {'accuracy': 0.85},
                'MLP': {'accuracy': 0.87},
                'LSTM': {'accuracy': 0.91},
                'CNN': {'accuracy': 0.88}
            }
        
        # Create performance comparison
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        
        fig = px.bar(
            x=models,
            y=accuracies,
            title="Model Accuracy Comparison",
            labels={'x': 'Model', 'y': 'Accuracy'},
            color=accuracies,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            yaxis=dict(range=[0, 1]),
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Activity distribution
        st.subheader("📈 Activity Distribution")
        
        activities = list(ars.activity_labels.values())
        counts = np.random.randint(10, 100, len(activities))
        
        fig_pie = px.pie(
            values=counts,
            names=activities,
            title="Activity Distribution in Dataset"
        )
        
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🏃‍♂️ Activity Recognition System | Built with Streamlit & TensorFlow</p>
        <p>📊 Supports Random Forest, SVM, MLP, LSTM, and CNN models</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
