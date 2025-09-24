# Test script for Activity Recognition System
# Quick verification that all components work correctly

import sys
import os
import numpy as np
import pandas as pd

def test_imports():
    """Test that all required packages can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        import plotly.express as px
        import streamlit as st
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from sklearn.neural_network import MLPClassifier
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
        import joblib
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_activity_recognition_system():
    """Test the ActivityRecognitionSystem class"""
    print("\n🔍 Testing ActivityRecognitionSystem...")
    
    try:
        from activity_recognition_modern import ActivityRecognitionSystem
        
        # Initialize system
        ars = ActivityRecognitionSystem()
        print("✅ System initialized successfully!")
        
        # Test synthetic data generation
        X_train, X_test, y_train, y_test = ars.generate_synthetic_data()
        print(f"✅ Synthetic data generated: Train {X_train.shape}, Test {X_test.shape}")
        
        # Test data preprocessing
        X_train_scaled, X_test_scaled = ars.preprocess_data(X_train, X_test)
        print(f"✅ Data preprocessed: Scaled shapes {X_train_scaled.shape}, {X_test_scaled.shape}")
        
        # Test model training (quick test with small data)
        X_train_small = X_train_scaled[:100]
        y_train_small = y_train[:100]
        
        ars.train_random_forest(X_train_small, y_train_small)
        print("✅ Random Forest trained successfully!")
        
        ars.train_svm(X_train_small, y_train_small)
        print("✅ SVM trained successfully!")
        
        ars.train_mlp(X_train_small, y_train_small)
        print("✅ MLP trained successfully!")
        
        # Test prediction
        test_data = ars.simulate_real_time_data(n_samples=1)
        ars.is_trained = True
        
        activities, classes = ars.predict_activity(test_data, 'Random Forest')
        print(f"✅ Prediction successful: {activities[0]}")
        
        return True
        
    except Exception as e:
        print(f"❌ ActivityRecognitionSystem test failed: {e}")
        return False

def test_streamlit_app():
    """Test that the Streamlit app can be imported"""
    print("\n🔍 Testing Streamlit app...")
    
    try:
        # Test if app.py can be imported
        import importlib.util
        spec = importlib.util.spec_from_file_location("app", "app.py")
        app_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(app_module)
        print("✅ Streamlit app imports successfully!")
        return True
    except Exception as e:
        print(f"❌ Streamlit app test failed: {e}")
        return False

def test_file_structure():
    """Test that all required files exist"""
    print("\n🔍 Testing file structure...")
    
    required_files = [
        'activity_recognition_modern.py',
        'app.py',
        'requirements.txt',
        'README.md',
        '0116.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All required files present!")
        return True

def main():
    """Run all tests"""
    print("🚀 Starting Activity Recognition System Tests\n")
    
    tests = [
        ("File Structure", test_file_structure),
        ("Imports", test_imports),
        ("Activity Recognition System", test_activity_recognition_system),
        ("Streamlit App", test_streamlit_app)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running {test_name} Test")
        print('='*50)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Run: python activity_recognition_modern.py (to train models)")
        print("2. Run: streamlit run app.py (to launch web interface)")
    else:
        print(f"\n⚠️ {total - passed} test(s) failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
