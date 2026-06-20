def get_health_advice(disease_name, inputs, prediction, confidence):
    """
    Analyzes patient inputs and provides personalized lifestyle advice, 
    risk level, warning symptoms, and emergency warnings.
    """
    advice_list = []
    warnings = []
    
    # 1. Determine Risk Level
    # Combine model verdict (prediction) and confidence to form a risk category
    if prediction == 1:
        if confidence >= 0.75:
            risk_level = "High Risk"
        else:
            risk_level = "Medium Risk"
    else:
        if confidence >= 0.85:
            risk_level = "Low Risk"
        else:
            risk_level = "Borderline / Mild Risk"
            
    # 2. Generate detailed suggestions based on input metrics
    if disease_name == "heart":
        age = inputs.get('Age', 0)
        sex = inputs.get('Sex', 0)
        cp = inputs.get('Chest_Pain_Type', 0)
        bp = inputs.get('Resting_Blood_Pressure', 0)
        chol = inputs.get('Cholesterol', 0)
        fbs = inputs.get('Fasting_Blood_Sugar', 0)
        thalach = inputs.get('Max_Heart_Rate', 0)
        exang = inputs.get('Exercise_Induced_Angina', 0)
        
        # Advice based on BP
        if bp >= 140:
            advice_list.append("🔴 **Hypertension Alert:** Your resting blood pressure exceeds 140 mmHg. Reduce sodium intake, perform moderate exercise, and consult a doctor about anti-hypertensive medication.")
        elif bp >= 120:
            advice_list.append("🟡 **Pre-Hypertension:** Your blood pressure is elevated. Monitor your sodium levels and limit caffeine.")
        else:
            advice_list.append("🟢 **Healthy Blood Pressure:** Your resting blood pressure is within normal ranges.")
            
        # Advice based on Cholesterol
        if chol >= 240:
            advice_list.append("🔴 **High Cholesterol:** Total cholesterol is above 240 mg/dL. Limit saturated fats, increase dietary fiber (oats, legumes), and incorporate Omega-3 fatty acids.")
        elif chol >= 200:
            advice_list.append("🟡 **Borderline High Cholesterol:** Your cholesterol is elevated. Maintain active exercise and avoid trans-fats.")
        else:
            advice_list.append("🟢 **Healthy Lipid Profile:** Your cholesterol levels are within a normal, safe range.")
            
        # Advice based on blood sugar
        if fbs == 1:
            advice_list.append("🟡 **Elevated Fasting Blood Sugar:** Fasting blood sugar indicates potential pre-diabetic state. Limit refined carbohydrates and high-glycemic foods.")
            
        # General lifestyle advice
        if prediction == 1:
            warnings.append("🚨 **Emergency Signs:** Seek immediate medical care if you experience chest tightness, pain radiating down your left arm or jaw, sudden shortness of breath, or dizziness.")
            advice_list.append("🏃‍♂️ **Exercise Caution:** Since you are categorized in a high-risk group, engage in light cardio (walking) rather than heavy lifting or intense high-interval cardiovascular training.")
            advice_list.append("🚭 **Tobacco & Alcohol Cessation:** Eliminate nicotine use entirely and limit alcohol to prevent heart muscle degradation.")
        else:
            advice_list.append("🥗 **Cardio Health Maintenance:** Keep eating a Mediterranean-style diet (olive oil, fish, vegetables) and maintain 150 minutes of moderate aerobic exercise weekly.")
            
    elif disease_name == "diabetes":
        glucose = inputs.get('Glucose', 0)
        bp = inputs.get('BloodPressure', 0)
        bmi = inputs.get('BMI', 0.0)
        age = inputs.get('Age', 0)
        dpf = inputs.get('DiabetesPedigreeFunction', 0.0)
        
        # Glucose analysis
        if glucose >= 200:
            advice_list.append("🔴 **Severe Hyperglycemia:** Glucose level is dangerously high (above 200 mg/dL). Immediate medical evaluation is recommended to check for diabetes.")
        elif glucose >= 140:
            advice_list.append("🔴 **Impaired Glucose Tolerance:** Post-meal/random glucose is elevated. Switch to low-glycemic indexing foods and track blood sugar daily.")
        elif glucose < 70:
            advice_list.append("⚠️ **Hypoglycemia Risk:** Fasting levels are low. Ensure you eat balanced meals at regular intervals.")
        else:
            advice_list.append("🟢 **Normal Glucose Level:** Your blood glucose levels are in a healthy, stable range.")
            
        # BMI analysis
        if bmi >= 30:
            advice_list.append("🔴 **Obesity Class Alert:** Your BMI is in the obese category (>= 30). Focus on a calorie-controlled diet, portion tracking, and steady weight loss (0.5–1kg per week).")
        elif bmi >= 25:
            advice_list.append("🟡 **Overweight Category:** Your BMI indicates you are overweight. Increasing physical activity can help balance your metabolic rates.")
        else:
            advice_list.append("🟢 **Healthy Weight:** Your BMI is within the healthy range (18.5 - 24.9).")
            
        # Blood pressure
        if bp >= 90:
            advice_list.append("🔴 **Diastolic Hypertension:** Diastolic pressure is elevated. Elevated BP combined with high glucose increases cardiovascular and renal stress significantly.")
            
        # General advice
        if prediction == 1:
            warnings.append("🚨 **Emergency Signs:** Monitor for symptoms of Diabetic Ketoacidosis (DKA): extreme thirst, frequent urination, nausea/vomiting, fruity-scented breath, or confusion.")
            advice_list.append("📋 **Metabolic Testing:** Request an HbA1c blood test from a physician to check average blood sugar over the last 3 months.")
            advice_list.append("🥗 **Dietary Adjustment:** Restrict white rice, flour, and sugary juices. Increase leafy greens, protein, and dietary fiber.")
        else:
            advice_list.append("🏃‍♀️ **Preventive Habits:** Active exercise improves insulin sensitivity. Keep moving and stay hydrated.")
            
    elif disease_name == "breast_cancer":
        radius = inputs.get('Radius_Mean', 0.0)
        perimeter = inputs.get('Perimeter_Mean', 0.0)
        area = inputs.get('Area_Mean', 0.0)
        compactness = inputs.get('Compactness_Mean', 0.0)
        
        if prediction == 1:
            warnings.append("🚨 **Urgent Action:** A high probability of malignancy is detected. Schedule an appointment with an oncologist for a core needle biopsy or diagnostic mammogram.")
            warnings.append("🔍 **Self-Exams:** Check for localized breast skin changes: dimpling (peau d'orange), nipple inversion, discharge, or hard, immovable lumps in the breast or underarm.")
            advice_list.append("🧬 **Clinical Diagnostic Pipeline:** Mammogram screening -> Ultrasound -> Biopsy. Do not delay these clinical check-ups.")
        else:
            advice_list.append("📅 **Routine Screenings:** Women over 40 should receive annual screening mammograms. Regular breast self-examinations are vital for early detection.")
            advice_list.append("🥗 **Preventive Lifestyle:** Maintain a healthy weight, limit alcohol intake, and engage in active exercise to lower systemic estrogen production.")
            
    return {
        "risk_level": risk_level,
        "suggestions": advice_list,
        "warnings": warnings
    }
