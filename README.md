# 🏦 Smart Lender - AI Powered Loan Approval Prediction System

## 📌 Project Overview

Smart Lender is a Machine Learning-powered web application developed to predict the creditworthiness of loan applicants. The system helps banks and financial institutions make faster, more accurate, and data-driven loan approval decisions by analyzing applicant details and predicting whether a loan should be approved or rejected.

The application uses multiple machine learning algorithms including Decision Tree, Random Forest, K-Nearest Neighbors (KNN), and XGBoost. After comparing all models, the best-performing model is integrated into a Flask web application for real-time loan prediction.

---

## 🎯 Objectives

- Predict loan approval using Machine Learning.
- Reduce manual effort in loan evaluation.
- Improve decision accuracy for financial institutions.
- Provide an easy-to-use web interface for prediction.

---

## ✨ Features

- User-friendly web interface
- Real-time loan approval prediction
- Multiple machine learning models
- High prediction accuracy using XGBoost
- Attractive banking-themed UI
- Fast and secure prediction process

---

## 🛠 Technologies Used

### Programming Language
- Python

### Web Framework
- Flask

### Machine Learning
- Scikit-learn
- XGBoost

### Data Processing
- Pandas
- NumPy

### Frontend
- HTML5
- CSS3
- Font Awesome
- Google Fonts

### Model Storage
- Joblib

---

## 📂 Project Structure

```
SmartLender/
│
├── Dataset/
│   └── loan_prediction.csv
│
├── Training/
│   └── train_model.py
│
├── Flask/
│   ├── app.py
│   ├── model.pkl
│   ├── scaler.pkl
│   │
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css
│   │   │
│   │   └── images/
│   │       └── ai.png
│   │
│   └── templates/
│       ├── home.html
│       ├── input.html
│       └── output.html
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📊 Dataset Information

The project uses the Loan Prediction dataset containing **614 loan application records**.

### Dataset Attributes

- Gender
- Married
- Dependents
- Education
- Self Employed
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area
- Loan Status (Target)

---

## 🤖 Machine Learning Models

The following classification algorithms were implemented:

- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- XGBoost

After evaluating all models, **XGBoost** was selected as the final model because it achieved the best prediction performance.

---

## 📈 Model Performance

| Model | Training Accuracy | Testing Accuracy |
|--------|------------------:|-----------------:|
| Decision Tree | 100% | 70% |
| Random Forest | 100% | 79% |
| KNN | 82% | 76% |
| XGBoost | 94.7% | 81.1% |

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone <repository_link>
```

### 2. Open Project Folder

```bash
cd SmartLender
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows

```bash
.\venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Flask Application

```bash
cd Flask
python app.py
```

### 7. Open Browser

```
http://127.0.0.1:5000
```

---

## 💻 Web Pages

- Home Page
- Loan Application Form
- Prediction Result Page

---

## 📌 Future Enhancements

- User Login and Authentication
- Database Integration
- Loan History Management
- Credit Score API Integration
- Cloud Deployment
- Email Notification System
- PDF Report Generation

---

## 👩‍💻 Developed By

**Project Name:** Smart Lender

**Domain:** Artificial Intelligence & Machine Learning

**Technology Stack:** Python, Flask, Machine Learning

---

## 📜 License

This project is developed for educational and academic purposes.