import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("sales_data.csv")

print("\nFirst 5 Records:")
print(df.head())

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

df = df.drop_duplicates()

# -----------------------------
# Feature Engineering
# -----------------------------
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

df.drop("Date", axis=1, inplace=True)

# -----------------------------
# Encode Product Column
# -----------------------------
encoder = LabelEncoder()

df["Product"] = encoder.fit_transform(df["Product"])

# -----------------------------
# Features and Target
# -----------------------------
X = df.drop("Sales", axis=1)
y = df["Sales"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-" * 40)
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

# -----------------------------
# Feature Importance
# -----------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

# -----------------------------
# Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)

with open("models/sales_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("models/product_encoder.pkl", "wb") as file:
    pickle.dump(encoder, file)

print("\nModel Saved Successfully!")
print("Location : models/sales_model.pkl")
print("Encoder Saved : models/product_encoder.pkl")
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("sales_data.csv")

print("\nFirst 5 Records:")
print(df.head())

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

df = df.drop_duplicates()

# -----------------------------
# Feature Engineering
# -----------------------------
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

df.drop("Date", axis=1, inplace=True)

# -----------------------------
# Encode Product Column
# -----------------------------
encoder = LabelEncoder()

df["Product"] = encoder.fit_transform(df["Product"])

# -----------------------------
# Features and Target
# -----------------------------
X = df.drop("Sales", axis=1)
y = df["Sales"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
predictions = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-" * 40)
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

# -----------------------------
# Feature Importance
# -----------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

# -----------------------------
# Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)

with open("models/sales_model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("models/product_encoder.pkl", "wb") as file:
    pickle.dump(encoder, file)

print("\nModel Saved Successfully!")
print("Location : models/sales_model.pkl")
print("Encoder Saved : models/product_encoder.pkl")