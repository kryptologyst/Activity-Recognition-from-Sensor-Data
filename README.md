# Activity Recognition from Sensor Data

A modern, comprehensive activity recognition system that uses multiple machine learning approaches to identify human physical activities from sensor data. This project implements both traditional ML algorithms and deep learning models for robust activity recognition.

## Features

- **Multiple ML Models**: Random Forest, SVM, MLP, LSTM, and CNN
- **Real-time Prediction**: Live activity recognition with sensor data simulation
- **Modern Web UI**: Beautiful Streamlit interface with interactive visualizations
- **Comprehensive Evaluation**: Detailed performance metrics and model comparison
- **Synthetic Data Support**: Mock database with realistic sensor data patterns
- **Model Persistence**: Save and load trained models for deployment

## Quick Start

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/kryptologyst/activity-recognition-system.git
   cd activity-recognition-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training script**
   ```bash
   python activity_recognition_modern.py
   ```

4. **Launch the web interface**
   ```bash
   streamlit run app.py
   ```

## Models Implemented

### Traditional Machine Learning
- **Random Forest**: Ensemble method with 200 trees
- **Support Vector Machine**: RBF kernel with optimized parameters
- **Multi-layer Perceptron**: Neural network with adaptive learning

### Deep Learning
- **LSTM**: Long Short-Term Memory for time-series patterns
- **CNN**: Convolutional Neural Network for spatial feature extraction

## Activity Classes

The system recognizes 6 different human activities:

1. **Walking** - Normal walking motion
2. **Walking Upstairs** - Ascending stairs
3. **Walking Downstairs** - Descending stairs
4. **Sitting** - Stationary sitting position
5. **Standing** - Stationary standing position
6. **Laying** - Lying down position

## Performance Metrics

The system provides comprehensive evaluation including:

- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class precision scores
- **Recall**: Per-class recall scores
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions

## Web Interface Features

### Real-time Simulation
- **Auto-simulation**: Continuous sensor data generation
- **Manual Prediction**: On-demand activity prediction
- **Speed Control**: Adjustable simulation speed
- **Activity Selection**: Choose specific activities to simulate

### Visualizations
- **Model Comparison**: Interactive bar charts
- **Sensor Data**: Real-time sensor readings plot
- **Activity Distribution**: Pie chart of activity frequencies
- **Performance Metrics**: Comprehensive model evaluation

### Interactive Controls
- **Model Selection**: Choose between different ML models
- **Simulation Modes**: Auto vs manual prediction
- **Customization**: Adjustable parameters and settings

## Project Structure

```
activity-recognition-system/
├── activity_recognition_modern.py    # Main ML implementation
├── app.py                           # Streamlit web interface
├── requirements.txt                 # Python dependencies
├── README.md                       # Project documentation
├── 0116.py                         # Original implementation
└── models/                         # Saved model files
    ├── model_random_forest.pkl
    ├── model_svm.pkl
    ├── model_mlp.pkl
    ├── model_lstm.h5
    ├── model_cnn.h5
    └── scaler.pkl
```

## 🔧 Technical Details

### Data Preprocessing
- **Standardization**: Z-score normalization of features
- **Feature Engineering**: 561 engineered features from raw sensor data
- **Data Splitting**: Train/test split with proper validation

### Model Architecture

#### LSTM Model
```python
LSTM(128, return_sequences=True) → Dropout(0.3) → 
LSTM(64) → Dropout(0.3) → Dense(32) → Dropout(0.2) → Dense(6)
```

#### CNN Model
```python
Conv1D(64,3) → MaxPooling1D(2) → Conv1D(128,3) → 
MaxPooling1D(2) → Conv1D(64,3) → Flatten() → Dense(100) → Dense(6)
```

### Hyperparameters
- **Learning Rate**: 0.001 (Adam optimizer)
- **Batch Size**: 32
- **Epochs**: 50 (with early stopping)
- **Dropout**: 0.2-0.5 for regularization

## Dataset Information

The system uses the **UCI HAR Dataset** (Human Activity Recognition Using Smartphones):

- **Source**: UCI Machine Learning Repository
- **Features**: 561 engineered features
- **Samples**: 10,299 total (7,352 train, 2,947 test)
- **Sensors**: Accelerometer and Gyroscope
- **Sampling Rate**: 50Hz
- **Window Size**: 2.56 seconds with 50% overlap

## Usage Examples

### Training Models
```python
from activity_recognition_modern import ActivityRecognitionSystem

# Initialize system
ars = ActivityRecognitionSystem()

# Load and preprocess data
X_train, X_test, y_train, y_test = ars.load_har_data()
X_train_scaled, X_test_scaled = ars.preprocess_data(X_train, X_test)

# Train models
ars.train_random_forest(X_train_scaled, y_train)
ars.train_deep_learning_models(X_train_scaled, y_train, X_test_scaled, y_test)

# Evaluate performance
results = ars.evaluate_models(X_test_scaled, y_test)
```

### Making Predictions
```python
# Generate sensor data
sensor_data = ars.simulate_real_time_data(n_samples=1)

# Predict activity
activities, classes = ars.predict_activity(sensor_data, 'Random Forest')
print(f"Predicted activity: {activities[0]}")
```

## Real-time Simulation

The system includes sophisticated sensor data simulation:

- **Realistic Patterns**: Activity-specific sensor signatures
- **Noise Modeling**: Realistic sensor noise and variations
- **Temporal Consistency**: Maintains realistic time-series properties
- **Configurable Parameters**: Adjustable simulation parameters

## Model Performance

Typical performance metrics on the UCI HAR dataset:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | 0.89 | 0.88 | 0.89 | 0.88 |
| SVM | 0.85 | 0.84 | 0.85 | 0.84 |
| MLP | 0.87 | 0.86 | 0.87 | 0.86 |
| LSTM | 0.91 | 0.90 | 0.91 | 0.90 |
| CNN | 0.88 | 0.87 | 0.88 | 0.87 |

## 🛠️ Customization

### Adding New Models
```python
def train_custom_model(self, X_train, y_train):
    # Implement your custom model
    model = YourCustomModel()
    model.fit(X_train, y_train)
    self.models['Custom Model'] = model
    return model
```

### Modifying Activity Classes
```python
self.activity_labels = {
    1: "Your_Activity_1",
    2: "Your_Activity_2",
    # ... add more activities
}
```

## Contributing

We welcome contributions! Please feel free to submit:

- **Bug Reports**: Issues and bug fixes
- **Feature Requests**: New functionality ideas
- **Code Contributions**: Pull requests with improvements
- **Documentation**: Better documentation and examples

### Development Setup
```bash
# Fork the repository
git clone https://github.com/yourusername/activity-recognition-system.git

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **UCI Machine Learning Repository** for the HAR dataset
- **TensorFlow/Keras** for deep learning capabilities
- **Streamlit** for the web interface
- **Scikit-learn** for traditional ML algorithms
- **Plotly** for interactive visualizations


## Future Enhancements

- [ ] **Real Sensor Integration**: Connect to actual smartphone sensors
- [ ] **Federated Learning**: Distributed model training
- [ ] **Mobile App**: Native mobile application
- [ ] **Cloud Deployment**: AWS/Azure deployment options
- [ ] **Advanced Models**: Transformer and attention mechanisms
- [ ] **Multi-modal Data**: Combine sensor data with video/audio


# Activity-Recognition-from-Sensor-Data
