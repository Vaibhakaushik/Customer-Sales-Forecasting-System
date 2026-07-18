import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

products = [
    "Laptop",
    "Mobile",
    "Tablet",
    "Headphones",
    "Keyboard",
    "Monitor",
    "Printer",
    "Camera"
]

stores = [1,2,3,4,5]

start_date = datetime(2023,1,1)

rows = []

for i in range(5000):

    date = start_date + timedelta(days=np.random.randint(0,730))

    store = np.random.choice(stores)

    product = np.random.choice(products)

    units = np.random.randint(1,60)

    price = np.random.randint(500,80000)

    discount = np.random.randint(0,31)

    sales = units * price * (100-discount)/100

    rows.append([
        date.strftime("%Y-%m-%d"),
        store,
        product,
        units,
        price,
        discount,
        round(sales,2)
    ])

df = pd.DataFrame(rows,columns=[
    "Date",
    "Store",
    "Product",
    "Units_Sold",
    "Price",
    "Discount",
    "Sales"
])

df.to_csv("sales_data.csv",index=False)

print("Dataset Generated Successfully")
print(df.head())