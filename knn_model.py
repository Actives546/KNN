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

def train_evaluate_model(X_train, X_test, y_train, y_test, k, target_names=None, scaler=None, X_test_original=None):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    y_pred = knn.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    misclassified_indices = np.where(y_test != y_pred)[0]
    misclassified_info = []
    
    for idx in misclassified_indices:
        true_label = y_test[idx]
        pred_label = y_pred[idx]
        
        if target_names is not None:
            true_name = target_names[true_label]
            pred_name = target_names[pred_label]
        else:
            true_name = str(true_label)
            pred_name = str(pred_label)
        
        sample_info = {
            'index': idx,
            'true_label': true_label,
            'pred_label': pred_label,
            'true_name': true_name,
            'pred_name': pred_name
        }
        
        if X_test_original is not None:
            sample_info['original_features'] = X_test_original[idx].tolist()
        elif scaler is not None:
            original_features = scaler.inverse_transform(X_test[idx].reshape(1, -1))
            sample_info['original_features'] = original_features[0].tolist()
        
        misclassified_info.append(sample_info)
    
    return {
        'model': knn,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'confusion_matrix': conf_matrix,
        'misclassified_indices': misclassified_indices,
        'misclassified_info': misclassified_info,
        'total_misclassified': len(misclassified_indices)
    }
