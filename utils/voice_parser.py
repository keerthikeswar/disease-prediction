import re

def parse_natural_language_symptoms(text):
    """
    Parses natural language symptoms (voice transcript or typed text)
    and extracts key clinical values where possible.
    """
    extracted = {}
    text_lower = text.lower()
    
    # 1. Age extraction
    age_match = re.search(r'\b(\d{1,2})\s*(years\s*old|yrs|years\s*of\s*age|age)\b', text_lower)
    if not age_match:
        age_match = re.search(r'\b(age|aged)\s*(\d{1,2})\b', text_lower)
    if not age_match:
        # Fallback to look for standalone 2-digit numbers
        ages = re.findall(r'\b([2-7]\d)\b', text_lower)
        if ages:
            extracted['Age'] = int(ages[0])
    else:
        extracted['Age'] = int(age_match.group(1) if age_match.group(1).isdigit() else age_match.group(2))
        
    # 2. Gender extraction
    if 'female' in text_lower or 'woman' in text_lower or 'lady' in text_lower:
        extracted['Sex'] = 0 # Female (Cleveland map)
    elif 'male' in text_lower or 'man' in text_lower or 'gentleman' in text_lower:
        extracted['Sex'] = 1 # Male
        
    # 3. Blood Pressure
    bp_match = re.search(r'\b(blood\s*pressure|bp|resting\s*bp)\s*(?:of|is)?\s*(\d{2,3})\b', text_lower)
    if bp_match:
        extracted['Resting_Blood_Pressure'] = int(bp_match.group(2))
        extracted['BloodPressure'] = int(bp_match.group(2))
        
    # 4. Cholesterol
    chol_match = re.search(r'\b(cholesterol|chol)\s*(?:of|is)?\s*(\d{3})\b', text_lower)
    if chol_match:
        extracted['Cholesterol'] = int(chol_match.group(2))
        
    # 5. Glucose / Blood Sugar
    glucose_match = re.search(r'\b(glucose|sugar|blood\s*sugar)\s*(?:of|is)?\s*(\d{2,3})\b', text_lower)
    if glucose_match:
        extracted['Glucose'] = int(glucose_match.group(2))
        
    # 6. BMI
    bmi_match = re.search(r'\b(bmi|body\s*mass\s*index)\s*(?:of|is)?\s*(\d{2}(?:\.\d)?)\b', text_lower)
    if bmi_match:
        extracted['BMI'] = float(bmi_match.group(2))
        
    # 7. Chest Pain Type (cp) - typical (0), atypical (1), non-anginal (2), asymptomatic (3)
    if 'chest pain' in text_lower or 'chest pressure' in text_lower or 'angina' in text_lower:
        if 'typical' in text_lower or 'crushing' in text_lower or 'severe' in text_lower:
            extracted['Chest_Pain_Type'] = 0 # typical
        elif 'atypical' in text_lower or 'sharp' in text_lower:
            extracted['Chest_Pain_Type'] = 1 # atypical
        else:
            extracted['Chest_Pain_Type'] = 2 # non-anginal (heart)
        extracted['Exercise_Induced_Angina'] = 1 # exang true
        
    # 8. Active symptoms / signs
    if 'pregnant' in text_lower or 'pregnancy' in text_lower:
        preg_match = re.search(r'\b(\d{1,2})\s*(?:pregnancies|times\s*pregnant)\b', text_lower)
        if preg_match:
            extracted['Pregnancies'] = int(preg_match.group(1))
        else:
            extracted['Pregnancies'] = 1
            
    return extracted
