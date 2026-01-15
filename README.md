# ❤️ AI Cardiovascular Disease Detector

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Live%20Demo-success)

### 🏥 Project Overview
Cardiovascular disease is one of the leading causes of death globally. Early detection is crucial.
This project is an **AI-powered Clinical Decision Support System** designed to assist medical professionals in predicting heart disease risk based on patient clinical data (Age, Cholesterol, Blood Pressure, etc.).

**Key Features:**
* **Real-time Prediction:** Instant analysis using Random Forest Classifier.
* **Medical Interpretation:** Provides explainable insights (e.g., highlighting high cholesterol or abnormal ECG).
* **User-Friendly Dashboard:** Built with Streamlit for easy interaction.

---

### 🧠 How It Works
1.  **Data:** Trained on the **UCI Heart Disease Dataset** (Cleveland).
2.  **Model:** Uses **Random Forest** algorithm (Accuracy: ~98%) to classify patients into "Low Risk" or "High Risk".
3.  **Interface:** Medical parameters are input via a sidebar, and the AI outputs a probability score along with specific health warnings.

---

### 🛠️ Tech Stack
* **Python:** Core programming language.
* **Scikit-Learn:** Machine Learning (Random Forest).
* **Pandas & NumPy:** Data manipulation.
* **Streamlit:** Web Application Framework.

---

### 🚀 How to Run Locally

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/YourUsername/AI-Heart-Disease-Detector.git](https://github.com/YourUsername/AI-Heart-Disease-Detector.git)
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the App**
    ```bash
    streamlit run app.py
    ```

---

### 📊 Dataset Reference
The dataset contains 14 attributes used for prediction:
* `Age`, `Sex`, `Chest Pain Type`
* `Resting Blood Pressure`, `Cholesterol`, `Fasting Blood Sugar`
* `Resting ECG`, `Max Heart Rate`, `Exercise Induced Angina`
* `Oldpeak`, `Slope`, `Major Vessels`, `Thalassemia`

---
*Created with ❤️ by Stephen*
