import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
# Get the project root folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Read dataset
dataset_path = os.path.join(BASE_DIR, "Dataset", "loan_prediction.csv")
df = pd.read_csv(dataset_path)

print("Dataset Loaded Successfully\n")

# Dataset information
print(df.info())

print("\nMissing Values Before Filling:")
print(df.isnull().sum())

# Fill missing values
df.ffill(inplace=True)

# If any missing LoanAmount remains, fill with median
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

print("\nMissing Values After Filling:")
print(df.isnull().sum())

# Remove Loan_ID column
df.drop("Loan_ID", axis=1, inplace=True)

# Encode categorical columns
label_encoder = LabelEncoder()

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col].astype(str))

print("\nEncoded Dataset:")
print(df.head())

# Separate Features and Target
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

print("\nFeature Shape :", X.shape)
print("Target Shape :", y.shape)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples :", X_test.shape[0])

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save Scaler
flask_folder = os.path.join(BASE_DIR, "Flask")
if not os.path.exists(flask_folder):
    os.makedirs(flask_folder)
joblib.dump(scaler, os.path.join(flask_folder, "scaler.pkl"))
print("\nScaler saved successfully inside Flask folder.")
print("\nPreprocessing Completed Successfully!")

# ==============================
# Model Training
# ==============================

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

dt_train_acc = dt_model.score(X_train, y_train)
dt_test_acc = dt_model.score(X_test, y_test)

print("\nDecision Tree")
print("Training Accuracy :", round(dt_train_acc * 100, 2), "%")
print("Testing Accuracy  :", round(dt_test_acc * 100, 2), "%")


# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

rf_train_acc = rf_model.score(X_train, y_train)
rf_test_acc = rf_model.score(X_test, y_test)

print("\nRandom Forest")
print("Training Accuracy :", round(rf_train_acc * 100, 2), "%")
print("Testing Accuracy  :", round(rf_test_acc * 100, 2), "%")


# KNN
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

knn_train_acc = knn_model.score(X_train, y_train)
knn_test_acc = knn_model.score(X_test, y_test)

print("\nKNN")
print("Training Accuracy :", round(knn_train_acc * 100, 2), "%")
print("Testing Accuracy  :", round(knn_test_acc * 100, 2), "%")


# XGBoost
xgb_model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

xgb_model.fit(X_train, y_train)

xgb_train_acc = xgb_model.score(X_train, y_train)
xgb_test_acc = xgb_model.score(X_test, y_test)

print("\nXGBoost")
print("Training Accuracy :", round(xgb_train_acc * 100, 2), "%")
print("Testing Accuracy  :", round(xgb_test_acc * 100, 2), "%")

# ==============================
# Save Best Model
# ==============================

joblib.dump(
    xgb_model,
    os.path.join(flask_folder, "model.pkl")
)

print("\nBest Model (XGBoost) saved successfully!")