import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(test_size=0.3, random_state=42):
    iris = load_iris()
    X = iris.data
    y = iris.target
    target_names = iris.target_names
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'X_train_original': X_train,
        'X_test_original': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'target_names': target_names,
        'scaler': scaler,
        'feature_names': iris.feature_names
    }
