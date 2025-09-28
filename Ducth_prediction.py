import os 
import fastf1 
import pandas as pd 
import numpy as np 
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

os.makedirs('fast_f1', exist_ok=True)
fastf1.Cache.enable_cache("fast_f1")

ses_2024 = fastf1.get_session (2024, "Netherlands", "R")
ses_2024.load()

laps_2024 = ses_2024.laps[['Driver','LapTime','Sector1Time', 'Sector2Time', 'Sector3Time']].copy()
laps_2024.dropna(inplace= True)

#convert time cols to secs
time_cols = ['LapTime','Sector1Time', 'Sector2Time', 'Sector3Time']
for col in time_cols: 
    laps_2024[f"{col} (s)"] = laps_2024[col].dt.total_seconds()

ses_2024_avg = laps_2024.groupby("Driver")[["Sector1Time (s)", "Sector2Time (s)", "Sector3Time (s)"]].mean().reset_index()

#extract current quali results 
quali_2025 = fastf1.get_session(2025, "Netherlands", "Q")
quali_2025.load()
quali_results = quali_2025.results.copy() 
quali_results['QualifyingTime'] = quali_results['Q3'].fillna(quali_results['Q2']).fillna(quali_results["Q1"]).fillna(pd.Timedelta(0))
quali_results['QualifyingTime (s)'] = quali_results['QualifyingTime'].dt.total_seconds()

#preapre quali results 
f_quali = quali_results[['Abbreviation', 'QualifyingTime (s)']].copy()
f_quali.rename(columns={'Abbreviation': 'Driver'}, inplace=True)

#merge data 
merged_data = f_quali.merge(ses_2024_avg, on = "Driver", how = 'left')

for col in ['Sector1Time (s)', 'Sector2Time (s)', 'Sector3Time (s)']:
    merged_data[col] = merged_data[col].fillna(0)

X = merged_data [['QualifyingTime (s)', 'Sector1Time (s)', 'Sector2Time (s)', 'Sector3Time (s)']]
y = laps_2024.groupby("Driver")["LapTime (s)"].mean()

#align X and y (use drivers with historical data only)
hist_drivers = set(merged_data["Driver"]) & set(y.index)
merged_data_filt = merged_data[merged_data['Driver'].isin(hist_drivers)]

X_filtered = merged_data_filt[['QualifyingTime (s)', 'Sector1Time (s)', 'Sector2Time (s)', 'Sector3Time (s)']]
y_filtered = y[y.index.isin(hist_drivers)]

X_train, X_test, y_train, y_test = train_test_split(X_filtered, y_filtered, test_size=0.2, random_state=42)
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.2, random_state= 42)
model.fit(X_train, y_train)

predicted_race_time = model.predict(X)
merged_data["Predicted Time"] = predicted_race_time

final_predictions = merged_data.sort_values(by='Predicted Time')
final_predictions = merged_data.copy()

print(f""" 
Dutch GP 2025 Top 3:
1. {final_predictions.iloc[0]['Driver']}
2. {final_predictions.iloc[1]['Driver']}
3. {final_predictions.iloc[2]['Driver']}
""")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"the MAE: {mae:.2f}")