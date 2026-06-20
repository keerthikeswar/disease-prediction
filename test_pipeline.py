import unittest
import os
import pandas as pd
import numpy as np

# Adjust path and import utilities
from utils.data_loader import get_dataset, generate_synthetic_diabetes, generate_synthetic_heart, generate_synthetic_breast_cancer
from utils.health_advisor import get_health_advice
from utils.voice_parser import parse_natural_language_symptoms
from utils.chatbot import get_chatbot_response
from utils.report_generator import generate_pdf_report

class TestDiseasePredictionSystem(unittest.TestCase):
    
    def test_synthetic_data_generators(self):
        # Diabetes
        df_diab = generate_synthetic_diabetes(num_samples=100)
        self.assertEqual(len(df_diab), 100)
        self.assertIn('Outcome', df_diab.columns)
        self.assertIn('Glucose', df_diab.columns)
        
        # Heart
        df_heart = generate_synthetic_heart(num_samples=100)
        self.assertEqual(len(df_heart), 100)
        self.assertIn('Heart_Disease', df_heart.columns)
        
        # Breast Cancer
        df_bc = generate_synthetic_breast_cancer(num_samples=100)
        self.assertEqual(len(df_bc), 100)
        self.assertIn('Diagnosis', df_bc.columns)
        self.assertIn('Radius_Mean', df_bc.columns)
        
    def test_health_advice_engine(self):
        inputs = {'Age': 55, 'Resting_Blood_Pressure': 150, 'Cholesterol': 260}
        advice = get_health_advice('heart', inputs, prediction=1, confidence=0.82)
        
        self.assertEqual(advice['risk_level'], 'High Risk')
        self.assertTrue(any("Hypertension" in s for s in advice['suggestions']))
        self.assertTrue(any("Cholesterol" in s for s in advice['suggestions']))
        self.assertTrue(len(advice['warnings']) > 0)
        
    def test_voice_parser(self):
        symptoms_text = "I am a 52 year old female with chest pain, blood pressure of 135 and glucose 150"
        parsed = parse_natural_language_symptoms(symptoms_text)
        
        self.assertEqual(parsed.get('Age'), 52)
        self.assertEqual(parsed.get('Sex'), 0) # Female
        self.assertEqual(parsed.get('Resting_Blood_Pressure'), 135)
        self.assertEqual(parsed.get('Glucose'), 150)
        self.assertEqual(parsed.get('Chest_Pain_Type'), 2)
        self.assertEqual(parsed.get('Exercise_Induced_Angina'), 1)
        
    def test_chatbot_response(self):
        # Diabetes
        resp_diab = get_chatbot_response("Tell me about diabetes and glucose monitoring")
        self.assertTrue("diabetes" in resp_diab.lower() or "hba1c" in resp_diab.lower())
        
        # Heart
        resp_heart = get_chatbot_response("What are the symptoms of a heart attack?")
        self.assertTrue("heart" in resp_heart.lower() or "chest" in resp_heart.lower())
        
        # Fallback
        resp_fallback = get_chatbot_response("xyzabc123")
        self.assertTrue("not quite sure" in resp_fallback.lower())
        
    def test_pdf_report_generator(self):
        inputs = {'Age': 45, 'Glucose': 120, 'BMI': 28.2}
        suggestions = ["Avoid sugary drinks", "Engage in cardio exercise"]
        
        pdf_bytes = generate_pdf_report(
            disease_name="diabetes",
            inputs=inputs,
            risk_level="Medium Risk",
            confidence=0.74,
            suggestions=suggestions,
            patient_name="Jane Doe",
            age=45,
            sex="Female"
        )
        
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertTrue(len(pdf_bytes) > 0)

if __name__ == '__main__':
    unittest.main()
