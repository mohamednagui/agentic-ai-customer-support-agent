
import sqlite3
import uuid
from contextlib import closing

import pandas as pd


# ==========================================
# 1. Load Dataset
# ==========================================

orders = pd.read_csv("dataset/olist_orders_dataset.csv")
customers = pd.read_csv("dataset/olist_customers_dataset.csv")


# ==========================================
# 2. Connect Orders With Customers
# ==========================================

data = orders.merge(
    customers[["customer_id", "customer_unique_id"]],
    on="customer_id",
    how="left"
)


# ==========================================
# 3. Database Configuration
# ==========================================

DATABASE_PATH = "order_actions.db"


def initialize_action_database():

    with closing(sqlite3.connect(DATABASE_PATH)) as connection:

        with connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS order_actions (
                    action_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    customer_unique_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    action_status TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                idx_unique_pending_action
                ON order_actions (
                    order_id,
                    customer_unique_id,
                    action_type
                )
                WHERE action_status = 'requested'
            """)


# ==========================================
# 4. Helpers
# ==========================================

def clean_value(value):

    if pd.isna(value):
        return None

    return str(value)


def format_order_details(order):

    return {
        "order_id": clean_value(order["order_id"]),
        "status": clean_value(order["order_status"]),
        "purchase_date": clean_value(
            order.get("order_purchase_timestamp")
        ),
        "approved_date": clean_value(
            order.get("order_approved_at")
        ),
        "shipped_date": clean_value(
            order.get("order_delivered_carrier_date")
        ),
        "delivered_date": clean_value(
            order.get("order_delivered_customer_date")
        ),
        "estimated_delivery_date": clean_value(
            order.get("order_estimated_delivery_date")
        )
    }


# ==========================================
# 5. Order Lookup and Ownership Verification
# ==========================================

def find_customer_order(order_id, customer_unique_id):

    order = data[data["order_id"] == order_id]

    if order.empty:
        return None, {
            "success": False,
            "message": "Order not found."
        }

    order = order.iloc[0]

    if order["customer_unique_id"] != customer_unique_id:
        return None, {
            "success": False,
            "message": "Order not found for this customer."
        }

    return order, None


# ==========================================
# 6. Get Order Status
# ==========================================

def get_order_status(order_id, customer_unique_id):

    order, error = find_customer_order(
        order_id,
        customer_unique_id
    )

    if error:
        return error

    details = format_order_details(order)

    return {
        "success": True,
        **details,
        "message": (
            f"Your order status is: {details['status']}."
        )
    }


# ==========================================
# 7. Get All Customer IDs
# ==========================================

def get_customer_ids():

    return sorted(
        data["customer_unique_id"]
        .dropna()
        .unique()
        .tolist()
    )


# ==========================================
# 8. Get Customer Orders
# ==========================================

def get_customer_orders(customer_unique_id):

    customer_orders = data[
        data["customer_unique_id"] == customer_unique_id
    ].copy()

    if customer_orders.empty:
        return []

    customer_orders = customer_orders.sort_values(
        by="order_purchase_timestamp",
        ascending=False,
        na_position="last"
    )

    return [
        format_order_details(row)
        for _, row in customer_orders.iterrows()
    ]


# ==========================================
# 9. Get Order Tracking Details
# ==========================================

def get_order_tracking(order_id, customer_unique_id):

    order, error = find_customer_order(
        order_id,
        customer_unique_id
    )

    if error:
        return error

    details = format_order_details(order)

    tracking_steps = [
        {
            "step": "Order Placed",
            "date": details["purchase_date"],
            "completed": bool(details["purchase_date"])
        },
        {
            "step": "Order Approved",
            "date": details["approved_date"],
            "completed": bool(details["approved_date"])
        },
        {
            "step": "Shipped to Carrier",
            "date": details["shipped_date"],
            "completed": bool(details["shipped_date"])
        },
        {
            "step": "Delivered",
            "date": details["delivered_date"],
            "completed": bool(details["delivered_date"])
        }
    ]

    return {
        "success": True,
        **details,
        "tracking_steps": tracking_steps,
        "message": (
            f"Tracking information retrieved for order {order_id}."
        )
    }


# ==========================================
# 10. Record Customer Action
# ==========================================

def record_customer_action(
    order_id,
    customer_unique_id,
    action_type
):

    if action_type not in ("cancellation", "refund"):
        return {
            "success": False,
            "message": "Unsupported action type."
        }

    try:

        initialize_action_database()

        with closing(sqlite3.connect(DATABASE_PATH)) as connection:

            with connection:

                existing_request = connection.execute("""
                    SELECT action_id, action_status
                    FROM order_actions
                    WHERE order_id = ?
                      AND customer_unique_id = ?
                      AND action_type = ?
                      AND action_status = 'requested'
                """, (
                    order_id,
                    customer_unique_id,
                    action_type
                )).fetchone()

                if existing_request:

                    return {
                        "success": True,
                        "already_exists": True,
                        "action_id": existing_request[0],
                        "order_id": order_id,
                        "action_type": action_type,
                        "action_status": existing_request[1],
                        "message": (
                            f"A {action_type} request for order "
                            f"{order_id} has already been recorded. "
                            f"Current request status: "
                            f"{existing_request[1]}. "
                            "No duplicate request was created."
                        )
                    }

                action_id = str(uuid.uuid4())

                connection.execute("""
                    INSERT INTO order_actions (
                        action_id,
                        order_id,
                        customer_unique_id,
                        action_type,
                        action_status
                    )
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    action_id,
                    order_id,
                    customer_unique_id,
                    action_type,
                    "requested"
                ))

                return {
                    "success": True,
                    "already_exists": False,
                    "action_id": action_id,
                    "order_id": order_id,
                    "action_type": action_type,
                    "action_status": "requested",
                    "message": (
                        f"{action_type.capitalize()} request "
                        f"for order {order_id} was successfully recorded. "
                        "The original order status has not been changed."
                    )
                }

    except sqlite3.IntegrityError:

        return {
            "success": False,
            "message": (
                "This action could not be recorded because "
                "a conflicting request already exists."
            )
        }

    except sqlite3.Error:

        return {
            "success": False,
            "message": (
                "A database error occurred while recording "
                "your request. Please try again later."
            )
        }


# ==========================================
# 11. Request Order Cancellation
# ==========================================

def request_order_cancellation(order_id, customer_unique_id):

    order, error = find_customer_order(
        order_id,
        customer_unique_id
    )

    if error:
        return error

    current_status = order["order_status"]

    if current_status in [
        "delivered",
        "canceled",
        "unavailable"
    ]:

        return {
            "success": False,
            "message": (
                "Cancellation cannot be requested "
                f"for an order with status: {current_status}."
            )
        }

    return record_customer_action(
        order_id=order_id,
        customer_unique_id=customer_unique_id,
        action_type="cancellation"
    )


# ==========================================
# 12. Request Refund
# ==========================================

def request_refund(order_id, customer_unique_id):

    order, error = find_customer_order(
        order_id,
        customer_unique_id
    )

    if error:
        return error

    current_status = order["order_status"]

    if current_status != "delivered":

        return {
            "success": False,
            "message": (
                "Refund can only be requested "
                "for delivered orders."
            )
        }

    return record_customer_action(
        order_id=order_id,
        customer_unique_id=customer_unique_id,
        action_type="refund"
    )
