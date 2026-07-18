import pickle
import pandas as pd

# -----------------------------
# Load Saved Model
# -----------------------------
with open("models/sales_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/product_encoder.pkl", "rb") as file:
    encoder = pickle.load(file)

# -----------------------------
# Available Products
# -----------------------------
print("\nAvailable Products:")
for product in encoder.classes_:
    print("-", product)

print("\nEnter Product Name exactly as shown above.")

# -----------------------------
# User Input
# -----------------------------
store = int(input("\nStore ID (1-5): "))
product = input("Product Name: ")
units = int(input("Units Sold: "))
price = float(input("Price per Unit: "))
discount = float(input("Discount (%): "))
year = int(input("Year (e.g., 2025): "))
month = int(input("Month (1-12): "))
day = int(input("Day (1-31): "))

# -----------------------------
# Validate Product
# -----------------------------
if product not in encoder.classes_:
    print("\n❌ Invalid Product Name!")
    print("Choose from the available products.")
    exit()

product_encoded = encoder.transform([product])[0]

# -----------------------------
# Create Input DataFrame
# -----------------------------
input_data = pd.DataFrame({
    "Store": [store],
    "Product": [product_encoded],
    "Units_Sold": [units],
    "Price": [price],
    "Discount": [discount],
    "Year": [year],
    "Month": [month],
    "Day": [day]
})

# -----------------------------
# Predict Sales
# -----------------------------
prediction = model.predict(input_data)[0]

print("\n" + "=" * 40)
print("      SALES PREDICTION RESULT")
print("=" * 40)
print(f"Store ID       : {store}")
print(f"Product        : {product}")
print(f"Units Sold     : {units}")
print(f"Price          : ₹{price:,.2f}")
print(f"Discount       : {discount}%")
print("-" * 40)
print(f"Predicted Sales: ₹{prediction:,.2f}")
print("=" * 40)