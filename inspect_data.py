
import pandas as pd
from data_service import get_order_status

customers = pd.read_csv("dataset/olist_customers_dataset.csv")
orders = pd.read_csv("dataset/olist_orders_dataset.csv")

# Get a real order and its actual customer
sample_order = orders.iloc[0]

customer = customers[
    customers["customer_id"] == sample_order["customer_id"]
].iloc[0]

order_id = sample_order["order_id"]
correct_customer = customer["customer_unique_id"]

print("\nTest 1: Correct customer")
print(get_order_status(order_id, correct_customer))

print("\nTest 2: Wrong customer")
print(get_order_status(order_id, "wrong_customer_id"))

print("\nTest 3: Non-existing order")
print(get_order_status("invalid_order_id", correct_customer))
