import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')

print("Step 1: Loading and Cleaning Data...")
file_path = r"C:\Users\abhis\OneDrive\Desktop\archive\heart.csv"
df = pd.read_csv(file_path).drop_duplicates()

categorical_cols = ['cp', 'restecg', 'slope', 'thal']
continuous_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
X = df_encoded.drop('target', axis=1)
y = df_encoded['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
X_test[continuous_cols] = scaler.transform(X_test[continuous_cols])

print("Step 2: Running 5-Fold Cross Validation on Baseline Model...")
baseline_rf = RandomForestClassifier(random_state=42)
cv_scores = cross_val_score(baseline_rf, X_train, y_train, cv=5)
print(f"Cross Validation Scores: {cv_scores}")
print(f"Average Baseline Accuracy: {cv_scores.mean() * 100:.2f}%")

print("\nStep 3: Tuning Hyperparameters with Grid Search...")
# We tell the computer to test all these combinations to find the best one
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print(f"Best parameters found: {grid_search.best_params_}")
print(f"Optimized Model Test Accuracy: {best_rf.score(X_test, y_test) * 100:.2f}%")

print("\nStep 4: Saving the Model and Scaler...")
# We save the model, the scaler, and the exact column names needed for the web app
joblib.dump(best_rf, 'heart_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(list(X.columns), 'model_columns.pkl')

print("Training complete. Artifacts saved to disk.")
