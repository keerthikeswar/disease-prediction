# 🩺 Disease Prediction System

[![Streamlit App](https://static.streamlit.io/badge-hosted-white.svg)](https://share.streamlit.io)
[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete, production-grade **Clinical AI Disease Prediction & Analytics System** built using Python, Streamlit, and Scikit-Learn. The system predicts Heart Disease, Diabetes, and Breast Cancer using state-of-the-art machine learning models (Logistic Regression, Support Vector Machines, Random Forests, and XGBoost) and explains predictions using SHAP-inspired Explainable AI (XAI).

---

## 🌟 Key Features

1. **🏠 Home Console**: Modern glassmorphic healthcare dashboard with statistics cards, clinical capabilities, and disease card navigation.
2. **🩺 Disease Diagnostics**: Inputs are formatted in clean clinical forms. Includes:
   - **🎙️ Voice symptom transcription**: Speak or type symptom summaries in natural language, and the system extracts and pre-populates forms automatically.
   - **📉 Interactive risk gauge**: View diagnosis risk level (Low, Medium, High) and model confidence scoring.
   - **💡 Actions & Blueprint**: Automated clinical suggestions, lifestyle guides, and emergency warning signs.
   - **📥 PDF Report Generator**: Export professional printable PDF reports containing patient vitals, diagnosis, confidence, and advice.
3. **📊 Analytics Studio**: Track and compare grid-search accuracy across Logistic Regression, SVM, Random Forest, and XGBoost. Interactively inspect confusion matrices and ROC curves.
4. **🧠 Explainable AI (XAI)**: View global feature importances alongside patient-specific waterfall contribution graphs explaining *why* the AI made a decision.
5. **📜 Prediction Session Logs**: Maintain and clear records of all diagnoses conducted within the current browser session.
6. **💬 AI Health Assistant**: Ask general inquiries about nutrition, cardio guidelines, diabetes testing, and oncology screening.

---

## 🛠️ Technology Stack

- **Core Framework**: Python 3.9+, Streamlit
- **Machine Learning**: Scikit-Learn, XGBoost, Joblib
- **Data Manipulation**: Pandas, NumPy
- **Visualizations**: Plotly, Matplotlib, Seaborn
- **Diagnostics Reporting**: ReportLab (PDF Builder)
- **Explainability**: Custom Local Linear/Tree SHAP-equivalent waterfall charts

---

## 🚀 Installation & Local Execution

### Prerequisites
- Python 3.9 or higher

### Steps

1. **Clone the Repository**:
   ```bash
   git clone <your-repository-url>
   cd Disease-Prediction-System
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Train and Pre-Train Classification Models**:
   Run the CLI training script to download UCI datasets (or generate synthetic fallbacks) and train all classifiers:
   ```bash
   python model_training.py
   ```

5. **Run Streamlit App**:
   ```bash
   streamlit run app.py
   ```
   The browser should automatically open `http://localhost:8501`.

---

## 📊 ML Pipeline Details

The training engine configures grid-search parameter tuning across:
- **Logistic Regression**: Linear classifier calculating feature odds ratios.
- **Support Vector Classifier (SVC)**: Optimized using standard linear/radial kernels.
- **Random Forest**: Ensemble of randomized trees reducing output variance.
- **XGBoost Classifier**: Gradient-boosted trees minimizing training residuals.

The app automatically selects the best-performing model based on validation **Accuracy** and caches it to `models/` for downstream inference.

---

## ☁️ Deployment to Streamlit Community Cloud

Deploying is fully automated and free on the Streamlit Cloud:

1. Push your code repository to **GitHub**. Make sure `app.py`, `utils/`, and `requirements.txt` are at the repository root folder.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) using your GitHub account.
3. Click **New App**, select your repo, branch (`main`), and set main file path to `app.py`.
4. Click **Deploy!** The app will auto-provision python packages from `requirements.txt` and load on the web in minutes.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.

---

## 🤝 Contributing
Contributions make the open-source community an amazing place to learn, inspire, and create.
1. Fork the Project.
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`).
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the Branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.
