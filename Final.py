import pandas as pd
import numpy as np
import warnings
import seaborn as sns
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox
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
print("The Tkinter GUI will open after you close the final graph.")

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
# 5. TKINTER INTERACTIVE PREDICTION SYSTEM
# ==========================================
print("\nLaunching Tkinter GUI. Please check your taskbar if the window does not pop up.")

def run_prediction():
    try:
        # Retrieve and convert inputs from the UI
        # We handle potential empty strings by forcing a conversion to float
        user_data = pd.DataFrame({
            'age': [float(entry_age.get())],
            'sex': [float(entry_sex.get())],
            'cp': [float(entry_cp.get())],
            'trestbps': [float(entry_trestbps.get())],
            'chol': [float(entry_chol.get())],
            'fbs': [float(entry_fbs.get())],
            'restecg': [float(entry_restecg.get())],
            'thalach': [float(entry_thalach.get())],
            'exang': [float(entry_exang.get())],
            'oldpeak': [float(entry_oldpeak.get())],
            'slope': [float(entry_slope.get())],
            'ca': [float(entry_ca.get())],
            'thal': [float(entry_thal.get())]
        })

        # Process user data using the exact same logic as training
        user_encoded = pd.get_dummies(user_data, columns=categorical_cols, drop_first=True)
        user_encoded = user_encoded.reindex(columns=X.columns, fill_value=0)
        user_encoded[continuous_cols] = scaler.transform(user_encoded[continuous_cols])

        # Make the final prediction
        prediction = rf_model.predict(user_encoded)
        probability = rf_model.predict_proba(user_encoded)[0]

        votes_healthy = int(round(probability[0] * 100))
        votes_sick = int(round(probability[1] * 100))

        # Format the output message
        if prediction[0] == 1:
            title = "High Risk Detected"
            msg = (f"!!! HIGH RISK OF HEART DISEASE !!!\n\n"
                   f"Confidence: {probability[1] * 100:.1f}%\n"
                   f"Trees voting Sick: {votes_sick}\n"
                   f"Trees voting Healthy: {votes_healthy}\n\n"
                   f"Note: This is a statistical prediction, not medical advice.")
            messagebox.showwarning(title, msg)
        else:
            title = "Low Risk Detected"
            msg = (f"--- LOW RISK DETECTED ---\n\n"
                   f"Confidence: {probability[0] * 100:.1f}%\n"
                   f"Trees voting Healthy: {votes_healthy}\n"
                   f"Trees voting Sick: {votes_sick}\n\n"
                   f"Vitals align with the healthy profile in the training data.")
            messagebox.showinfo(title, msg)

    except ValueError:
        messagebox.showerror("Input Error", "Please ensure all fields are filled with valid numbers and no text.")

# Setup the main window
root = tk.Tk()
root.title("Heart Disease Predictor")
root.geometry("400x550")
root.configure(padx=20, pady=20)

tk.Label(root, text="Enter Patient Vitals", font=("Arial", 14, "bold")).grid(row=0, column=0, columnspan=2, pady=10)

# Define fields and create layout
fields = [
    ("Age", "e.g., 55"),
    ("Sex (1=M, 0=F)", "0 or 1"),
    ("Chest Pain Type (0-3)", "0 to 3"),
    ("Resting BP", "e.g., 130"),
    ("Cholesterol (mg/dl)", "e.g., 240"),
    ("Fasting Blood Sugar > 120 (1/0)", "0 or 1"),
    ("Resting ECG (0-2)", "0 to 2"),
    ("Max Heart Rate", "e.g., 150"),
    ("Exercise Angina (1=Y, 0=N)", "0 or 1"),
    ("ST Depression", "e.g., 1.5"),
    ("Slope (0-2)", "0 to 2"),
    ("Major Vessels (0-4)", "0 to 4"),
    ("Thal (0-3)", "0 to 3")
]

entries = []

# Generate the labels and entry boxes dynamically
for i, (label_text, placeholder) in enumerate(fields, start=1):
    tk.Label(root, text=label_text).grid(row=i, column=0, sticky="w", pady=2)
    entry = tk.Entry(root, width=15)
    entry.grid(row=i, column=1, pady=2)
    entries.append(entry)

# Assign entries to specific variables for the predict function
(entry_age, entry_sex, entry_cp, entry_trestbps, entry_chol, entry_fbs, 
 entry_restecg, entry_thalach, entry_exang, entry_oldpeak, entry_slope, 
 entry_ca, entry_thal) = entries

# Prediction Button
predict_btn = tk.Button(root, text="Analyze Vitals", command=run_prediction, bg="lightblue", font=("Arial", 12))
predict_btn.grid(row=len(fields)+1, column=0, columnspan=2, pady=20)

# Keep the window running
root.mainloop()
