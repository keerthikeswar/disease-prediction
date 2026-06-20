import pandas as pd
import numpy as np
import os
import urllib.request

# Directory configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
os.makedirs(DATASETS_DIR, exist_ok=True)

# URL Configuration for original datasets
URLS = {
    "diabetes": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
    "heart": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "breast_cancer": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
}

def generate_synthetic_diabetes(num_samples=1000, seed=42):
    """Generates realistic synthetic Pima Indians Diabetes dataset."""
    np.random.seed(seed)
    # Class probability (diabetic ~ 35%)
    outcome = np.random.choice([0, 1], size=num_samples, p=[0.65, 0.35])
    
    # Generate age (range 21 to 81)
    age = np.random.randint(21, 81, size=num_samples)
    
    # Generate pregnancies (correlated with age)
    pregnancies = np.random.poisson(lam=(age - 18) / 10 + outcome * 1.5)
    pregnancies = np.clip(pregnancies, 0, 17)
    
    # Glucose (high correlation with outcome)
    glucose = np.random.normal(loc=110 + outcome * 45, scale=20 + outcome * 5, size=num_samples).astype(int)
    glucose = np.clip(glucose, 40, 200)
    
    # Blood Pressure (weak correlation)
    blood_pressure = np.random.normal(loc=68 + outcome * 6, scale=11, size=num_samples).astype(int)
    blood_pressure = np.clip(blood_pressure, 30, 122)
    
    # Skin Thickness
    skin_thickness = np.random.normal(loc=20 + outcome * 10, scale=8, size=num_samples).astype(int)
    skin_thickness = np.clip(skin_thickness, 0, 99)
    
    # Insulin (correlated with glucose)
    insulin = np.random.normal(loc=80 + outcome * 100, scale=60, size=num_samples).astype(int)
    insulin = np.clip(insulin, 0, 846)
    
    # BMI (correlated with outcome)
    bmi = np.random.normal(loc=30 + outcome * 6, scale=6, size=num_samples)
    bmi = np.clip(np.round(bmi, 1), 15.0, 67.1)
    
    # Diabetes Pedigree Function (correlated with outcome)
    dpf = np.random.lognormal(mean=-0.9 + outcome * 0.4, sigma=0.4, size=num_samples)
    dpf = np.clip(np.round(dpf, 3), 0.078, 2.42)
    
    df = pd.DataFrame({
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age,
        'Outcome': outcome
    })
    return df

def generate_synthetic_heart(num_samples=1000, seed=42):
    """Generates realistic synthetic Cleveland Heart Disease dataset."""
    np.random.seed(seed)
    heart_disease = np.random.choice([0, 1], size=num_samples, p=[0.55, 0.45])
    
    age = np.random.randint(29, 78, size=num_samples)
    sex = np.random.choice([0, 1], size=num_samples, p=[0.32, 0.68]) # 0=female, 1=male
    
    # Chest pain type: 0: typical, 1: atypical, 2: non-anginal, 3: asymptomatic
    cp_probs_no = [0.15, 0.25, 0.35, 0.25]
    cp_probs_yes = [0.05, 0.05, 0.15, 0.75]
    cp = np.array([np.random.choice([0, 1, 2, 3], p=cp_probs_yes if hd else cp_probs_no) for hd in heart_disease])
    
    # Resting blood pressure
    trestbps = np.random.normal(loc=128 + heart_disease * 8, scale=16, size=num_samples).astype(int)
    trestbps = np.clip(trestbps, 94, 200)
    
    # Cholesterol
    chol = np.random.normal(loc=235 + heart_disease * 20, scale=45, size=num_samples).astype(int)
    chol = np.clip(chol, 126, 564)
    
    # Fasting blood sugar (> 120 mg/dl, 1=true; 0=false)
    fbs = np.random.choice([0, 1], size=num_samples, p=[0.85, 0.15])
    
    # ECG results: 0: normal, 1: ST-T wave abnormality, 2: left ventricular hypertrophy
    restecg = np.random.choice([0, 1, 2], size=num_samples, p=[0.5, 0.05, 0.45])
    
    # Max heart rate (typically decreases with age, lower in heart disease)
    thalach = np.random.normal(loc=160 - (age - 40)*0.7 - heart_disease * 22, scale=18, size=num_samples).astype(int)
    thalach = np.clip(thalach, 71, 202)
    
    # Exercise induced angina (1=yes; 0=no)
    exang_prob = np.clip(0.1 + heart_disease * 0.5, 0.0, 1.0)
    exang = np.array([np.random.choice([0, 1], p=[1-p, p]) for p in exang_prob])
    
    df = pd.DataFrame({
        'Age': age,
        'Sex': sex,
        'Chest_Pain_Type': cp,
        'Resting_Blood_Pressure': trestbps,
        'Cholesterol': chol,
        'Fasting_Blood_Sugar': fbs,
        'ECG_Results': restecg,
        'Max_Heart_Rate': thalach,
        'Exercise_Induced_Angina': exang,
        'Heart_Disease': heart_disease
    })
    return df

def generate_synthetic_breast_cancer(num_samples=1000, seed=42):
    """Generates realistic synthetic Breast Cancer diagnostic dataset."""
    np.random.seed(seed)
    diagnosis = np.random.choice([0, 1], size=num_samples, p=[0.63, 0.37]) # 0=benign, 1=malignant
    
    radius_mean = np.random.normal(loc=12.1 + diagnosis * 5.3, scale=1.8 + diagnosis * 1.2, size=num_samples)
    radius_mean = np.clip(np.round(radius_mean, 3), 6.9, 28.1)
    
    texture_mean = np.random.normal(loc=17.9 + diagnosis * 3.7, scale=3.8 + diagnosis * 0.5, size=num_samples)
    texture_mean = np.clip(np.round(texture_mean, 3), 9.7, 39.2)
    
    # Perimeter is highly correlated with radius (perimeter ~ 2 * pi * radius)
    perimeter_mean = radius_mean * 6.28 + np.random.normal(0, 3, size=num_samples)
    perimeter_mean = np.clip(np.round(perimeter_mean, 2), 43.79, 188.5)
    
    # Area is highly correlated with radius (area ~ pi * radius^2)
    area_mean = 3.14 * (radius_mean ** 2) + np.random.normal(0, 50, size=num_samples)
    area_mean = np.clip(np.round(area_mean, 1), 143.5, 2501.0)
    
    smoothness_mean = np.random.normal(loc=0.092 + diagnosis * 0.011, scale=0.011, size=num_samples)
    smoothness_mean = np.clip(np.round(smoothness_mean, 5), 0.052, 0.163)
    
    compactness_mean = np.random.normal(loc=0.080 + diagnosis * 0.065, scale=0.035, size=num_samples)
    compactness_mean = np.clip(np.round(compactness_mean, 5), 0.019, 0.345)
    
    df = pd.DataFrame({
        'Radius_Mean': radius_mean,
        'Texture_Mean': texture_mean,
        'Perimeter_Mean': perimeter_mean,
        'Area_Mean': area_mean,
        'Smoothness_Mean': smoothness_mean,
        'Compactness_Mean': compactness_mean,
        'Diagnosis': diagnosis
    })
    return df

def get_dataset(name):
    """
    Retrieves the dataset, trying to load locally first, then download from UCI, 
    and falling back to generating a realistic synthetic version if both fail.
    """
    filename = f"{name}.csv"
    filepath = os.path.join(DATASETS_DIR, filename)
    
    if os.path.exists(filepath):
        print(f"Loading local dataset: {filepath}")
        return pd.read_csv(filepath)
    
    # Try downloading and parsing
    try:
        print(f"Attempting to download {name} dataset from UCI URL...")
        temp_path = os.path.join(DATASETS_DIR, f"temp_{filename}")
        urllib.request.urlretrieve(URLS[name], temp_path)
        
        if name == "diabetes":
            # 9 columns
            columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
            df = pd.read_csv(temp_path, header=None, names=columns)
            # Remove row if headers are strings
            if df.iloc[0]['Pregnancies'] == 'Pregnancies' or str(df.iloc[0]['Pregnancies']).isalpha():
                df = df.iloc[1:].reset_index(drop=True)
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col])
            
        elif name == "heart":
            # 14 columns
            columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
            df = pd.read_csv(temp_path, header=None, names=columns, na_values="?")
            # Drop missing rows
            df = df.dropna().reset_index(drop=True)
            # Map columns
            df = pd.DataFrame({
                'Age': df['age'].astype(int),
                'Sex': df['sex'].astype(int),
                'Chest_Pain_Type': df['cp'].astype(int),
                'Resting_Blood_Pressure': df['trestbps'].astype(int),
                'Cholesterol': df['chol'].astype(int),
                'Fasting_Blood_Sugar': df['fbs'].astype(int),
                'ECG_Results': df['restecg'].astype(int),
                'Max_Heart_Rate': df['thalach'].astype(int),
                'Exercise_Induced_Angina': df['exang'].astype(int),
                'Heart_Disease': (df['num'] > 0).astype(int) # binary classification
            })
            
        elif name == "breast_cancer":
            # WDBC dataset
            df_raw = pd.read_csv(temp_path, header=None)
            # col 0: ID, col 1: diagnosis (M/B), col 2..7: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, compactness_mean
            df = pd.DataFrame({
                'Radius_Mean': df_raw[2].astype(float),
                'Texture_Mean': df_raw[3].astype(float),
                'Perimeter_Mean': df_raw[4].astype(float),
                'Area_Mean': df_raw[5].astype(float),
                'Smoothness_Mean': df_raw[6].astype(float),
                'Compactness_Mean': df_raw[7].astype(float),
                'Diagnosis': df_raw[1].map({'M': 1, 'B': 0}).astype(int)
            })
            
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Save locally
        df.to_csv(filepath, index=False)
        print(f"Successfully downloaded and saved {name} dataset.")
        return df
        
    except Exception as e:
        print(f"Failed to download {name} dataset: {str(e)}. Generating synthetic data fallback...")
        if name == "diabetes":
            df = generate_synthetic_diabetes()
        elif name == "heart":
            df = generate_synthetic_heart()
        elif name == "breast_cancer":
            df = generate_synthetic_breast_cancer()
            
        # Save synthetic data locally
        df.to_csv(filepath, index=False)
        print(f"Successfully generated and saved synthetic {name} dataset.")
        return df
