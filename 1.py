import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load Data and Engineer Target
# (Make sure this path matches your machine)
df = pd.read_csv(r"C:\Users\abhis\OneDrive\Desktop\archive\StudentsPerformance.csv")
df['Average Score'] = (df['math score'] + df['reading score'] + df['writing score']) / 3

print("--- Initial Dataset Information ---")
print(f"Total students: {df.shape[0]}")
print("-----------------------------------\n")

# 2. Handle Outliers using IQR
# Calculate 25th and 75th percentiles
Q1 = df['Average Score'].quantile(0.25)
Q3 = df['Average Score'].quantile(0.75)
IQR = Q3 - Q1

# Define boundaries
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Filter out extreme scores
df_clean = df[(df['Average Score'] >= lower_bound) & (df['Average Score'] <= upper_bound)]

print("--- Outlier Removal ---")
print(f"Removed {df.shape[0] - df_clean.shape[0]} outlier students.")
print(f"Remaining students: {df_clean.shape[0]}")
print("-----------------------\n")

# 3. Separate Features and Target (Using df_clean!)
X = df_clean.drop(columns=['math score', 'reading score', 'writing score', 'Average Score'])
y = df_clean['Average Score']

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build Preprocessor and Linear Regression Model
categorical_features = X.columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(drop='first'), categorical_features)]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 6. Train Model
model.fit(X_train, y_train)

# 7. Evaluate Model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("--- Final Model Evaluation ---")
print(f"Mean Absolute Error (MAE): {mae:.2f} marks")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} marks")
print(f"R-squared (R2): {r2:.4f}")

# 8. Visualize Results using Matplotlib
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='blue', edgecolor='k')

# Draw the red dashed line representing perfect predictions
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction Line')

plt.xlabel('Actual Average Score')
plt.ylabel('Predicted Average Score')
plt.title('Linear Regression: Actual vs Predicted Scores (Outliers Removed)')
plt.legend()
plt.tight_layout()

# Show the plot
plt.show()

# 9. User Input Function
def predict_new_student(trained_model):
    print("\n--- Student Performance Predictor ---")
    print("Please enter the student's details exactly as formatted in the prompts.\n")
    
    gender = input("Gender (male/female): ").strip().lower()
    race = input("Race/Ethnicity (group A / group B / group C / group D / group E): ").strip()
    parent_edu = input("Parental education (some high school / high school / some college / associate's degree / bachelor's degree / master's degree): ").strip().lower()
    lunch = input("Lunch type (standard / free/reduced): ").strip().lower()
    test_prep = input("Test prep course (none / completed): ").strip().lower()
    
    user_data = pd.DataFrame({
        'gender': [gender],
        'race/ethnicity': [race],
        'parental level of education': [parent_edu],
        'lunch': [lunch],
        'test preparation course': [test_prep]
    })
    
    print("\nCalculating prediction...")
    
    try:
        predicted_score = trained_model.predict(user_data)
        print(f"Predicted Average Score: {predicted_score[0]:.2f} out of 100")
    except ValueError as e:
        print("\nPrediction failed. This usually happens if an input didn't perfectly match the allowed categories.")
        print(f"Error details: {e}")

# 10. Run the predictor
predict_new_student(model)
