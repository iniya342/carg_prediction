import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from faker import Faker
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import gradio as gr
import random

fake = Faker()
random.seed(42)
np.random.seed(42)

# ── STEP 1: Generate Dataset ──
data = []
for i in range(500):
    weather = random.choice(["Clear", "Rainy", "Foggy", "Stormy"])
    vehicle = random.choice(["Truck", "Van", "Bike"])
    distance = random.randint(10, 500)
    traffic  = random.choice(["Low", "Medium", "High"])
    past_delays = random.randint(0, 5)
    route = random.choice(["Route_A", "Route_B", "Route_C"])

    # Delay logic
    delayed = 0
    if weather in ["Rainy", "Stormy"]: delayed += 1
    if traffic == "High":              delayed += 1
    if distance > 300:                 delayed += 1
    if past_delays > 3:                delayed += 1
    if route == "Route_C":             delayed += 1

    data.append({
        "route": route,
        "weather": weather,
        "vehicle": vehicle,
        "distance_km": distance,
        "traffic": traffic,
        "past_delays": past_delays,
        "delayed": 1 if delayed >= 2 else 0
    })

df = pd.DataFrame(data)
print("Dataset created!")
print(df.head())
print(f"\nDelayed: {df['delayed'].sum()} | On Time: {(df['delayed']==0).sum()}")

# ── STEP 2: Encode & Split ──
df_encoded = pd.get_dummies(df, columns=["weather","vehicle","traffic","route"])

X = df_encoded.drop("delayed", axis=1)
y = df_encoded["delayed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── STEP 3: Train Model ──
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── STEP 4: Confusion Matrix ──
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["On Time","Delayed"],
            yticklabels=["On Time","Delayed"])
plt.title("Confusion Matrix — Cargo Delay Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()
print("Confusion matrix saved!")

# ── STEP 5: Feature Importance ──
importances = model.feature_importances_
feat_names  = X.columns
indices     = np.argsort(importances)[::-1]

plt.figure(figsize=(12,6))
sns.barplot(x=importances[indices], y=feat_names[indices], palette="viridis")
plt.title("Feature Importance — What Causes Delays?")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()
print("Feature importance saved!")

# ── STEP 6: Gradio Dashboard ──
def predict_delay(route, weather, vehicle, distance, traffic, past_delays):
    input_data = {
        "distance_km": distance,
        "past_delays": past_delays,
        "weather_Clear":   1 if weather == "Clear"   else 0,
        "weather_Foggy":   1 if weather == "Foggy"   else 0,
        "weather_Rainy":   1 if weather == "Rainy"   else 0,
        "weather_Stormy":  1 if weather == "Stormy"  else 0,
        "vehicle_Bike":    1 if vehicle == "Bike"    else 0,
        "vehicle_Truck":   1 if vehicle == "Truck"   else 0,
        "vehicle_Van":     1 if vehicle == "Van"     else 0,
        "traffic_High":    1 if traffic == "High"    else 0,
        "traffic_Low":     1 if traffic == "Low"     else 0,
        "traffic_Medium":  1 if traffic == "Medium"  else 0,
        "route_Route_A":   1 if route == "Route_A"   else 0,
        "route_Route_B":   1 if route == "Route_B"   else 0,
        "route_Route_C":   1 if route == "Route_C"   else 0,
    }

    input_df   = pd.DataFrame([input_data])
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] * 100

    if prediction == 1:
        alert  = "🚨 HIGH RISK ALERT!"
        result = f"⚠️ DELAYED\n\n{alert}\nDelay Probability: {probability:.1f}%\n\nRecommendation: Consider alternative route or reschedule."
    else:
        result = f"✅ ON TIME\n\nDelay Probability: {probability:.1f}%\n\nRecommendation: Shipment looks good to go!"

    return result

# ── STEP 7: Launch Dashboard ──
demo = gr.Interface(
    fn=predict_delay,
    inputs=[
        gr.Dropdown(["Route_A","Route_B","Route_C"],
                    label="🗺️ Route"),
        gr.Dropdown(["Clear","Rainy","Foggy","Stormy"],
                    label="🌤️ Weather"),
        gr.Dropdown(["Truck","Van","Bike"],
                    label="🚗 Vehicle Type"),
        gr.Slider(10, 500, value=100,
                    label="📏 Distance (km)"),
        gr.Dropdown(["Low","Medium","High"],
                    label="🚦 Traffic Level"),
        gr.Slider(0, 5, value=1, step=1,
                    label="📋 Past Delays Count")
    ],
    outputs=gr.Textbox(label="🔍 Prediction & Alert"),
    title="📦 Cargo Delivery Delay Prediction System",
    description="Enter shipment details to predict delay risk and get alerts."
)

demo.launch(share=True)