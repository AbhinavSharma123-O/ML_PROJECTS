import os
import fastf1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 1. Setup Cache and Load Session
cache_dir = 'cache'
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

fastf1.Cache.enable_cache(cache_dir)
print("Connecting to FastF1 API...")
session = fastf1.get_session(2024, 'Bahrain', 'R')
session.load(telemetry=False, weather=True)

# 2. Refactored Strategy Engine Function
def analyze_driver_degradation(session, driver_code, compound='SOFT'):
    laps = session.laps.pick_drivers(driver_code)
    features = laps[['LapNumber', 'LapTime', 'Compound', 'TyreLife', 'TrackStatus', 'IsAccurate']].copy()
    
    # Preprocessing and Domain Knowledge Filter
    features = features.dropna(subset=['LapTime'])
    features = features[features['LapNumber'] > 1.0].copy()
    features = features[features['IsAccurate'] == True].copy()
    features['LapTime_Seconds'] = features['LapTime'].dt.total_seconds()
    
    # Isolate target compound early so DBSCAN only evaluates relevant laps
    target_laps = features[features['Compound'] == compound].copy()
    if target_laps.empty:
        return None
        
    # DBSCAN Anomaly Detection
    X = target_laps[['LapTime_Seconds']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    dbscan = DBSCAN(eps=0.5, min_samples=3)
    target_laps['Cluster'] = dbscan.fit_predict(X_scaled)
    clean_laps = target_laps[target_laps['Cluster'] != -1].copy()
    
    # Multiple Linear Regression
    X_reg = clean_laps[['TyreLife', 'LapNumber']]
    y_reg = clean_laps['LapTime_Seconds']
    
    model = LinearRegression()
    model.fit(X_reg, y_reg)
    
    deg_penalty = model.coef_[0]  
    fuel_gain = model.coef_[1]    
    
    return {
        'driver': driver_code,
        'deg_penalty': deg_penalty,
        'fuel_gain': fuel_gain,
        'clean_laps': clean_laps,
        'model': model
    }

# 3. Execution and Comparison Pipeline
drivers_to_test = ['VER', 'NOR', 'HAM']
colors = {'VER': '#0600ef', 'NOR': '#ff8700', 'HAM': '#00d2be'}

plt.figure(figsize=(12, 6))

for driver in drivers_to_test:
    data = analyze_driver_degradation(session, driver, 'SOFT')
    
    if data:
        clean_laps = data['clean_laps']
        model = data['model']
        
        # Output the mathematical coefficients
        print(f"\n--- {driver} (SOFT TIRE) ---")
        print(f"Degradation Penalty: +{data['deg_penalty']:.3f}s per lap")
        print(f"Fuel Weight Gain: {data['fuel_gain']:.3f}s per lap")
        
        # Plotting the Regression Line
        # We hold LapNumber constant at the driver's average to isolate the tire wear slope visually
        avg_lap = clean_laps['LapNumber'].mean()
        x_plot = np.linspace(clean_laps['TyreLife'].min(), clean_laps['TyreLife'].max(), 100)
        X_predict = pd.DataFrame({'TyreLife': x_plot, 'LapNumber': avg_lap})
        y_plot = model.predict(X_predict)
        
        # Draw the trendline and scatter the raw clean laps faintly in the background
        plt.plot(x_plot, y_plot, color=colors[driver], linewidth=3, label=f"{driver} Trend")
        plt.scatter(clean_laps['TyreLife'], clean_laps['LapTime_Seconds'], color=colors[driver], alpha=0.3)

# 4. Finalizing the Unified Graph
plt.title("Soft Tire Degradation Comparison (Fuel Corrected)", fontsize=14, fontweight='bold')
plt.xlabel("Tire Age (Laps)", fontsize=12)
plt.ylabel("Expected Lap Time (Seconds)", fontsize=12)
plt.gca().set_facecolor('#333333')
plt.gcf().set_facecolor('#e6e6e6')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.show()
