import pandas as pd
import numpy as np
import warnings
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

# Suppress warnings for cleaner terminal output
warnings.filterwarnings('ignore')

print("Starting Machine Learning Pipeline...")

# ==========================================
# 1. DATA INGESTION & CLEANING
# ==========================================
file_path = r"C:\Users\abhis\OneDrive\Desktop\archive\heart.csv"
try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    print(f"Error: Could not find the file at {file_path}")
    print("Please double check your file path.")
    exit()

print(f"Original dataset shape: {df.shape}")

# Drop duplicates to prevent data leakage
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}")

# ==========================================
# 2. PREPROCESSING
# ==========================================
categorical_cols = ['cp', 'restecg', 'slope', 'thal']
continuous_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# One-hot encode categorical features
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Separate features (X) and target (y)
X = df_encoded.drop('target', axis=1)
y = df_encoded['target']

# Train/Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale continuous features
scaler = StandardScaler()
X_train[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
X_test[continuous_cols] = scaler.transform(X_test[continuous_cols])

# ==========================================
# 3. MODEL TRAINING
# ==========================================
print("\nTraining Random Forest Model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# ==========================================
# 4. EVALUATION & VISUALIZATION
# ==========================================
print("\nEvaluating Model...")
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nReal Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nGenerating Visualizations. Please close each window to view the next one.")

# Graph A: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['Predicted Healthy', 'Predicted Sick'], 
            yticklabels=['Actual Healthy', 'Actual Sick'])
plt.title('Medical Diagnostic Accuracy: Confusion Matrix')
plt.tight_layout()
plt.show()

# Graph B: Feature Importance
importances = rf_model.feature_importances_
features = X.columns
indices = np.argsort(importances)[::-1]
sorted_features = [features[i] for i in indices]
sorted_importances = [importances[i] for i in indices]

fig, ax = plt.subplots(figsize=(10, 8))
sns.barplot(x=sorted_importances, y=sorted_features, ax=ax, palette='viridis')
ax.set_title('Random Forest Feature Importance')
ax.set_xlabel('Relative Importance (Gini Index)')
ax.set_ylabel('Features')
plt.tight_layout()
plt.show()

# Graph C: ROC Curve
y_prob = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel('False Positive Rate (Fall-Out)')
ax2.set_ylabel('True Positive Rate (Recall)')
ax2.set_title('Receiver Operating Characteristic (ROC) Curve')
ax2.legend(loc="lower right")
plt.tight_layout()
plt.show()

# ==========================================
# 5. INTERACTIVE PREDICTION SYSTEM
# ==========================================
print("\n" + "="*50)
print("     HEART DISEASE PREDICTION SYSTEM")
print("="*50)
print("Enter the patient's vitals when prompted.\n")

def get_user_input():
    try:
        age = float(input("Age (e.g., 55): "))
        sex = float(input("Sex (1 = Male, 0 = Female): "))
        cp = float(input("Chest Pain Type (0 to 3): "))
        trestbps = float(input("Resting Blood Pressure (e.g., 130): "))
        chol = float(input("Cholesterol in mg/dl (e.g., 240): "))
        fbs = float(input("Fasting Blood Sugar > 120 mg/dl (1 = true, 0 = false): "))
        restecg = float(input("Resting ECG results (0 to 2): "))
        thalach = float(input("Maximum Heart Rate achieved (e.g., 150): "))
        exang = float(input("Exercise induced angina (1 = yes, 0 = no): "))
        oldpeak = float(input("ST depression induced by exercise (e.g., 1.5): "))
        slope = float(input("Slope of the peak exercise ST segment (0 to 2): "))
        ca = float(input("Number of major vessels colored by flourosopy (0 to 4): "))
        thal = float(input("Thal (0 = normal; 1 = fixed defect; 2 = reversable defect; 3 = other): "))
        
        user_data = pd.DataFrame({
            'age': [age], 'sex': [sex], 'cp': [cp], 'trestbps': [trestbps], 
            'chol': [chol], 'fbs': [fbs], 'restecg': [restecg], 'thalach': [thalach], 
            'exang': [exang], 'oldpeak': [oldpeak], 'slope': [slope], 
            'ca': [ca], 'thal': [thal]
        })
        return user_data
    except ValueError:
        print("\nInvalid input. You must enter numbers only.")
        return None

user_df = get_user_input()

if user_df is not None:
    # Process user data using the exact same logic as training
    user_encoded = pd.get_dummies(user_df, columns=categorical_cols, drop_first=True)
    user_encoded = user_encoded.reindex(columns=X.columns, fill_value=0)
    user_encoded[continuous_cols] = scaler.transform(user_encoded[continuous_cols])

    # Make the final prediction
    prediction = rf_model.predict(user_encoded)
    probability = rf_model.predict_proba(user_encoded)[0] 
    
    # Calculate the exact tree votes out of the 100 trees in our forest
    votes_healthy = int(round(probability[0] * 100))
    votes_sick = int(round(probability[1] * 100))

    print("\n" + "="*50)
    print("                DIAGNOSIS")
    print("="*50)
    
    if prediction[0] == 1:
        print("!!! HIGH RISK OF HEART DISEASE DETECTED !!!\n")
        print(f"Overall Model Accuracy: {accuracy * 100:.2f}%")
        print(f"Specific Prediction Confidence: {probability[1] * 100:.1f}%\n")
        print("How the algorithm voted:")
        print(f"* {votes_sick} trees voted Sick")
        print(f"* {votes_healthy} trees voted Healthy\n")
        print("Note: This is a statistical prediction, not medical advice.")
    else:
        print("--- LOW RISK DETECTED ---\n")
        print(f"Overall Model Accuracy: {accuracy * 100:.2f}%")
        print(f"Specific Prediction Confidence: {probability[0] * 100:.1f}%\n")
        print("How the algorithm voted:")
        print(f"* {votes_healthy} trees voted Healthy")
        print(f"* {votes_sick} trees voted Sick\n")
        print("Vitals align with the healthy profile in the training data.")
        
    print("="*50 + "\n")
