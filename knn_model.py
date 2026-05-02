import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix

def find_best_k(X_train, y_train, k_range=range(1, 21), cv=5):
    k_scores = []
    
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train, y_train, cv=cv, scoring='accuracy')
        k_scores.append(scores.mean())
    
    best_k = k_range[np.argmax(k_scores)]
    best_score = max(k_scores)
    
    return {
        'k_values': list(k_range),
        'mean_scores': k_scores,
        'best_k': best_k,
        'best_score': best_score
    }

def train_evaluate_model(X_train, X_test, y_train, y_test, k):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    y_pred = knn.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    return {
        'model': knn,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix
    }
