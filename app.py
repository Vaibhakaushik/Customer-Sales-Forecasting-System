import streamlit as st
import pickle
import pandas as pd
import os

# -----------------------------------------
# Page Configuration
# -----------------------------------------
st.set_page_config(
    page_title="Customer Sales Forecasting",
    page_icon="📈",
    layout="wide"
)

# -----------------------------------------
# Load Model
# -----------------------------------------
MODEL_PATH = "models/sales_model.pkl"
ENCODER_PATH = "models/product_encoder.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
    st.error("❌ Model not found!")
    st.info("Run train_model.py first.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(ENCODER_PATH, "rb") as f:
    encoder = pickle.load(f)

# -----------------------------------------
# Header
# -----------------------------------------
st.title("📈 Customer Sales Forecasting System")

st.markdown("""
Predict the expected sales using a Machine Learning model trained on historical sales data.
""")

st.divider()

# -----------------------------------------
# Sidebar
# -----------------------------------------
st.sidebar.header("Project Information")

st.sidebar.write("**Algorithm:** Random Forest Regressor")

st.sidebar.write("**Libraries Used**")
st.sidebar.write("""
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
""")

# -----------------------------------------
# Input Columns
# -----------------------------------------
col1, col2 = st.columns(2)

with col1:

    store = st.selectbox(
        "Store ID",
        [1,2,3,4,5]
    )

    product = st.selectbox(
        "Product",
        list(encoder.classes_)
    )

    units = st.number_input(
        "Units Sold",
        min_value=1,
        max_value=500,
        value=10
    )

    price = st.number_input(
        "Price (₹)",
        min_value=100,
        max_value=100000,
        value=5000
    )

with col2:

    discount = st.slider(
        "Discount (%)",
        0,
        50,
        10
    )

    year = st.selectbox(
        "Year",
        [2024,2025,2026,2027]
    )

    month = st.selectbox(
        "Month",
        list(range(1,13))
    )

    day = st.selectbox(
        "Day",
        list(range(1,32))
    )

# -----------------------------------------
# Prediction Button
# -----------------------------------------
if st.button("Predict Sales", use_container_width=True):

    product_encoded = encoder.transform([product])[0]

    input_df = pd.DataFrame({

        "Store":[store],
        "Product":[product_encoded],
        "Units_Sold":[units],
        "Price":[price],
        "Discount":[discount],
        "Year":[year],
        "Month":[month],
        "Day":[day]

    })

    prediction = model.predict(input_df)[0]

    st.success("Prediction Completed Successfully!")

    st.metric(
        "Predicted Sales",
        f"₹ {prediction:,.2f}"
    )

    expected = units * price * (100-discount)/100

    st.metric(
        "Actual Formula Sales",
        f"₹ {expected:,.2f}"
    )

    difference = prediction - expected

    if difference > 0:
        st.info(
            f"Model predicts **₹ {difference:,.2f}** higher sales than the simple calculation."
        )
    else:
        st.warning(
            f"Model predicts **₹ {abs(difference):,.2f}** lower sales than the simple calculation."
        )

# -----------------------------------------
# Footer
# -----------------------------------------
st.divider()

st.caption("Developed using Python | Scikit-learn | Streamlit")