import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Local imports
from utils.data_loader import get_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_evaluate_disease(disease_name, target_col):
    """
    Trains all four ML models (Logistic Regression, SVM, Random Forest, XGBoost),
    evaluates them, and saves the best model + scaler + metadata as a joblib artifact.
    """
    print(f"\n==================================================")
    print(f"Training models for: {disease_name.upper()}")
    print(f"==================================================")
    
    # 1. Load data
    df = get_dataset(disease_name)
    
    # Split features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    features = list(X.columns)
    
    # 2. Preprocessing Pipeline
    # Impute missing values (median)
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Define models and hyperparameters for GridSearch
    models_config = {
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'penalty': ['l2']
            }
        },
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['rbf', 'linear']
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [4, 6, 8, None],
                'min_samples_split': [2, 5]
            }
        },
        'XGBoost': {
            'model': XGBClassifier(random_state=42, eval_metric='logloss'),
            'params': {
                'n_estimators': [50, 100, 150],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        }
    }
    
    results = {}
    trained_estimators = {}
    
    for name, config in models_config.items():
        print(f"Tuning hyper-parameters for {name}...")
        grid = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        grid.fit(X_train, y_train)
        
        best_model = grid.best_estimator_
        trained_estimators[name] = best_model
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_prob)
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # ROC curve points (convert np.arrays to lists for JSON/joblib serialization consistency)
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        roc_data = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist()
        }
        
        results[name] = {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1_score': float(f1),
            'roc_auc': float(roc),
            'confusion_matrix': cm,
            'roc_curve': roc_data,
            'best_params': grid.best_params_
        }
        
        print(f"  -> Best params: {grid.best_params_}")
        print(f"  -> Accuracy: {acc:.4f} | ROC-AUC: {roc:.4f}")
        
    # Select the best model based on Accuracy (with F1-score as fallback check)
    best_model_name = max(results, key=lambda k: results[k]['accuracy'])
    best_estimator = trained_estimators[best_model_name]
    best_metrics = results[best_model_name]
    
    print(f"\n[*] Best model for {disease_name.upper()}: {best_model_name} (Acc: {best_metrics['accuracy']:.4f})")
    
    # Retrieve feature importances/coefficients if possible
    feature_importances = {}
    try:
        if hasattr(best_estimator, 'feature_importances_'):
            importances = best_estimator.feature_importances_
            feature_importances = dict(zip(features, [float(x) for x in importances]))
        elif hasattr(best_estimator, 'coef_'):
            coefs = best_estimator.coef_[0]
            feature_importances = dict(zip(features, [float(abs(x)) for x in coefs]))
            # Normalize to sum up to 1.0 to look like importance
            total = sum(feature_importances.values())
            if total > 0:
                feature_importances = {k: v/total for k, v in feature_importances.items()}
        else:
            # Fallback for SVC Linear if not exposed directly or SVC rbf (doesn't expose coefs)
            # Use random forest as a baseline for feature importances of this dataset
            rf = trained_estimators.get('Random Forest')
            if rf is not None and hasattr(rf, 'feature_importances_'):
                importances = rf.feature_importances_
                feature_importances = dict(zip(features, [float(x) for x in importances]))
            else:
                feature_importances = {f: 1.0/len(features) for f in features}
    except Exception as e:
        print(f"Could not compute feature importances: {str(e)}")
        feature_importances = {f: 1.0/len(features) for f in features}
        
    # Package model artifacts
    model_artifact = {
        'disease_name': disease_name,
        'features': features,
        'imputer': imputer,
        'scaler': scaler,
        'model_name': best_model_name,
        'model': best_estimator,
        'metrics': best_metrics,
        'feature_importances': feature_importances,
        'all_models_metrics': results
    }
    
    # Save best model
    output_filepath = os.path.join(MODELS_DIR, f"{disease_name}_model.joblib")
    joblib.dump(model_artifact, output_filepath)
    print(f"Saved best model package to: {output_filepath}")
    
    return model_artifact

if __name__ == "__main__":
    train_and_evaluate_disease("diabetes", "Outcome")
    train_and_evaluate_disease("heart", "Heart_Disease")
    train_and_evaluate_disease("breast_cancer", "Diagnosis")
    print("\n All models trained and saved successfully!")
