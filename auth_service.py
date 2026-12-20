
import sqlite3
import hashlib
import secrets
import random

from data_service import get_customer_ids


DATABASE_NAME = "customers.db"

# Fixed Olist customer identity for our test account
TEST_CUSTOMER_ID = "7c396fd4830fd04220f754e42b4e5bff"


# ==========================================
# 1. Database Initialization
# ==========================================

def initialize_auth_database():

    with sqlite3.connect(DATABASE_NAME) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE COLLATE NOCASE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                customer_unique_id TEXT UNIQUE NOT NULL
            )
        """)

        connection.commit()


# ==========================================
# 2. Password Hashing
# ==========================================

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        310000
    )

    return password_hash.hex(), salt


# ==========================================
# 3. Register New Customer
# ==========================================

def register_user(email, password):

    email = email.strip().lower()

    if not email or "@" not in email:
        return {
            "success": False,
            "message": "Please enter a valid email address."
        }

    if len(password) < 8:
        return {
            "success": False,
            "message": "Password must be at least 8 characters."
        }

    initialize_auth_database()

    try:

        with sqlite3.connect(DATABASE_NAME) as connection:

            existing_user = connection.execute(
                "SELECT id FROM users WHERE email = ?",
                (email,)
            ).fetchone()

            if existing_user:
                return {
                    "success": False,
                    "message": "An account with this email already exists."
                }

            all_customer_ids = get_customer_ids()

            used_customer_ids = {
                row[0]
                for row in connection.execute(
                    "SELECT customer_unique_id FROM users"
                ).fetchall()
            }

            # First account gets the fixed test customer identity.
            if not used_customer_ids:

                if TEST_CUSTOMER_ID not in all_customer_ids:
                    return {
                        "success": False,
                        "message": "Test customer identity was not found in the dataset."
                    }

                customer_unique_id = TEST_CUSTOMER_ID

            else:

                available_customer_ids = [
                    customer_id
                    for customer_id in all_customer_ids
                    if customer_id not in used_customer_ids
                ]

                if not available_customer_ids:
                    return {
                        "success": False,
                        "message": "No available demo customer identities."
                    }

                customer_unique_id = random.choice(
                    available_customer_ids
                )

            password_hash, salt = hash_password(password)

            connection.execute(
                """
                INSERT INTO users (
                    email,
                    password_hash,
                    salt,
                    customer_unique_id
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    email,
                    password_hash,
                    salt,
                    customer_unique_id
                )
            )

            connection.commit()

            return {
                "success": True,
                "message": "Account created successfully!"
            }

    except sqlite3.Error:

        return {
            "success": False,
            "message": "A database error occurred."
        }


# ==========================================
# 4. Login Customer
# ==========================================

def login_user(email, password):

    email = email.strip().lower()

    initialize_auth_database()

    with sqlite3.connect(DATABASE_NAME) as connection:

        user = connection.execute(
            """
            SELECT
                id,
                email,
                password_hash,
                salt,
                customer_unique_id
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

    if not user:
        return None

    user_id, user_email, stored_hash, salt, customer_id = user

    entered_hash, _ = hash_password(password, salt)

    if not secrets.compare_digest(
        entered_hash,
        stored_hash
    ):
        return None

    return {
        "id": user_id,
        "email": user_email,
        "customer_unique_id": customer_id
    }


# ==========================================
# 5. Initialize Database
# ==========================================

initialize_auth_database()
