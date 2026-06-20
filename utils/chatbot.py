import re

RESPONSES = {
    "greetings": """👋 Hello! I am your AI Health Assistant. I can help answer general questions about:
- **Cardiovascular Health** (Heart disease prevention, symptoms)
- **Metabolic Wellness** (Diabetes management, blood sugar control)
- **Oncology Guidelines** (Breast cancer screenings, self-exams)
- **General Fitness & Clinical Diets**

*How can I help you today? Please type a question or query related to these areas.*
""",
    "heart": """❤️ **Cardiovascular Risk & Prevention Tips:**
- **Symptoms to Watch:** Chest discomfort, shortness of breath, pain radiating down left arm/jaw, or dizziness. Seek immediate care for these.
- **Heart-Healthy Diet:** Follow a Mediterranean diet. Limit sodium (<1,500mg daily) and trans-fats. Load up on whole grains, olive oil, leafy greens, and fatty fish (salmon).
- **Physical Activity:** Aim for at least 150 minutes of moderate-intensity aerobic exercise (like brisk walking) per week.
- **Monitoring:** Check your blood pressure regularly (aim for <120/80 mmHg) and obtain annual lipid panels (cholesterol).
""",
    "diabetes": """🩸 **Diabetes Management & Prevention:**
- **Key Indicators:** Watch for excessive thirst, frequent urination, fatigue, blurred vision, or slow-healing wounds.
- **Testing:** Request an HbA1c blood test. A reading <5.7% is normal, 5.7%-6.4% is pre-diabetic, and >=6.5% indicates diabetes.
- **Dietary Control:** Prioritize fiber-rich vegetables, lean proteins, and complex carbohydrates. Minimize sugary beverages, white bread, and refined sugars.
- **Physical Activity:** Regular strength training combined with cardio increases insulin sensitivity and helps clear glucose from your bloodstream.
""",
    "breast_cancer": """🎗️ **Breast Cancer Awareness & Early Detection:**
- **Early Signs:** Watch for changes in breast shape/size, a painless hard lump, skin dimpling/puckering, nipple inversion, or discharge.
- **Self-Examinations:** Perform a monthly breast self-exam 3 to 5 days after your period ends to note any new structural changes.
- **Screening Guidelines:** Women aged 40–74 should discuss receiving screening mammograms every 1–2 years.
- **Prevention:** Limit alcohol intake, stay physically active, and maintain a healthy weight to reduce estrogen-related risk factors.
""",
    "diet": """🥗 **Clinical Dietary Recommendations:**
- **For Cardiovascular Health:** Adopt the DASH or Mediterranean diet. High fiber, lots of potassium, and low sodium.
- **For Glycemic/Diabetes Control:** Focus on the glycemic index (GI). Foods like lentils, beans, oats, and non-starchy vegetables have low GI and do not cause sudden glucose spikes.
- **For General Cellular Health:** Maximize antioxidant intake by eating colorful fruits/vegetables and avoiding processed meats and charbroiled foods.
""",
    "exercise": """🏃‍♂️ **Physical Activity Guidelines:**
- **Cardio (Aerobic):** 150 minutes of moderate-intensity work (e.g., brisk walking, cycling) or 75 minutes of vigorous work per week.
- **Strength Training:** Perform major muscle group training at least 2 days a week to boost resting metabolic rate.
- **Caution:** If you have active chest pain, heart flutter, or uncontrolled high blood pressure, consult a physician before starting any training.
""",
    "symptoms": """🩺 **Symptom Assessment Guidelines:**
- If you are experiencing symptoms, navigate to the **Disease Prediction** page of this app and input your specific clinical measures.
- **Crucial Warning:** This AI is an educational tool. If you feel severe chest pressure, sudden numbness/paralysis on one side of your face/body, or severe breathing difficulties, please call emergency services immediately.
""",
    "thanks": """😊 You're very welcome! If you have any other questions about heart health, diabetes, cancer screenings, or clinical diets, feel free to ask. Stay healthy!"""
}

def get_chatbot_response(message):
    """Answers user queries by mapping clinical keyword contexts to responses."""
    msg = message.lower().strip()
    
    # 1. Handle Greetings
    if re.search(r'\b(hi|hello|hey|greetings|good morning|hola)\b', msg):
        return RESPONSES["greetings"]
        
    # 2. Match Specific Topics
    if re.search(r'\b(heart|cardio|chest|blood pressure|cholesterol|angina|bp)\b', msg):
        return RESPONSES["heart"]
        
    if re.search(r'\b(diabetes|diabetic|sugar|glucose|insulin|hba1c|pima)\b', msg):
        return RESPONSES["diabetes"]
        
    if re.search(r'\b(cancer|tumor|breast|mammogram|biopsy|malignant|benign)\b', msg):
        return RESPONSES["breast_cancer"]
        
    if re.search(r'\b(diet|food|eat|nutrition|meal|glycemic|sodium|salt|sugar)\b', msg):
        return RESPONSES["diet"]
        
    if re.search(r'\b(exercise|workout|run|walk|gym|fitness|training|activity)\b', msg):
        return RESPONSES["exercise"]
        
    if re.search(r'\b(symptom|pain|illness|disease|ache|warning|danger)\b', msg):
        return RESPONSES["symptoms"]
        
    if re.search(r'\b(thank|thanks|helpful|cool|awesome|bye|goodbye)\b', msg):
        return RESPONSES["thanks"]
        
    # 3. Fallback Response
    return """💡 **I'm not quite sure about that specific topic.** 

I am trained to assist with clinical questions about **Heart Disease**, **Diabetes**, **Breast Cancer**, **diets**, and **exercise**. 

Try asking me questions like:
- *"What are the symptoms of heart disease?"*
- *"How can I prevent diabetes?"*
- *"When should I get a mammogram?"*
- *"Tell me about a diabetic diet."*
"""
