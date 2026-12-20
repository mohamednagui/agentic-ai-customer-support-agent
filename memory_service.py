
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# Database Configuration
# ==========================================

DB_PATH = Path(__file__).resolve().parent / "agent_memory.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def get_current_time():
    return datetime.now(timezone.utc).isoformat()


def copy_default_memory(default_memory):
    return json.loads(json.dumps(default_memory, default=str))


# ==========================================
# Initialize Database + Migration
# ==========================================

def initialize_memory_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS customer_memory (
                customer_unique_id TEXT PRIMARY KEY,
                memory_json TEXT NOT NULL,
                pending_action_json TEXT,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_unique_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New Chat',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_unique_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                details_json TEXT,
                created_at TEXT NOT NULL
            )
        """)

        columns = connection.execute("""
            PRAGMA table_info(chat_messages)
        """).fetchall()

        column_names = {column["name"] for column in columns}

        if "conversation_id" not in column_names:
            connection.execute("""
                ALTER TABLE chat_messages
                ADD COLUMN conversation_id INTEGER
            """)

        # Move old messages into a legacy conversation.
        customers_with_old_messages = connection.execute("""
            SELECT DISTINCT customer_unique_id
            FROM chat_messages
            WHERE conversation_id IS NULL
        """).fetchall()

        for customer in customers_with_old_messages:

            customer_id = customer["customer_unique_id"]

            conversation = connection.execute("""
                SELECT id
                FROM conversations
                WHERE customer_unique_id = ?
                  AND title = 'Previous Conversation'
                ORDER BY id ASC
                LIMIT 1
            """, (customer_id,)).fetchone()

            if conversation is None:

                now = get_current_time()

                cursor = connection.execute("""
                    INSERT INTO conversations (
                        customer_unique_id,
                        title,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?)
                """, (
                    customer_id,
                    "Previous Conversation",
                    now,
                    now
                ))

                conversation_id = cursor.lastrowid

            else:
                conversation_id = conversation["id"]

            connection.execute("""
                UPDATE chat_messages
                SET conversation_id = ?
                WHERE customer_unique_id = ?
                  AND conversation_id IS NULL
            """, (conversation_id, customer_id))

            latest_message = connection.execute("""
                SELECT created_at
                FROM chat_messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT 1
            """, (conversation_id,)).fetchone()

            if latest_message:
                connection.execute("""
                    UPDATE conversations
                    SET updated_at = ?
                    WHERE id = ?
                """, (
                    latest_message["created_at"],
                    conversation_id
                ))

        # New table: memory belongs to an individual conversation.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversation_memory (
                conversation_id INTEGER PRIMARY KEY,
                customer_unique_id TEXT NOT NULL,
                memory_json TEXT NOT NULL,
                pending_action_json TEXT,
                updated_at TEXT NOT NULL
            )
        """)

        # Preserve old customer memory by moving it into the
        # customer's most recently updated conversation.
        old_memories = connection.execute("""
            SELECT customer_unique_id, memory_json,
                   pending_action_json, updated_at
            FROM customer_memory
        """).fetchall()

        for old_memory in old_memories:

            customer_id = old_memory["customer_unique_id"]

            existing_state = connection.execute("""
                SELECT conversation_id
                FROM conversation_memory
                WHERE customer_unique_id = ?
                LIMIT 1
            """, (customer_id,)).fetchone()

            if existing_state:
                continue

            latest_conversation = connection.execute("""
                SELECT id
                FROM conversations
                WHERE customer_unique_id = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
            """, (customer_id,)).fetchone()

            if latest_conversation:

                connection.execute("""
                    INSERT OR IGNORE INTO conversation_memory (
                        conversation_id,
                        customer_unique_id,
                        memory_json,
                        pending_action_json,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    latest_conversation["id"],
                    customer_id,
                    old_memory["memory_json"],
                    old_memory["pending_action_json"],
                    old_memory["updated_at"]
                ))

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_customer_messages
            ON chat_messages(customer_unique_id, conversation_id, id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_customer_conversations
            ON conversations(customer_unique_id, updated_at)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_memory_customer
            ON conversation_memory(customer_unique_id)
        """)


# ==========================================
# Conversation Memory
# ==========================================

def load_conversation_state(
    customer_unique_id,
    conversation_id,
    default_memory
):

    initialize_memory_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT memory_json, pending_action_json
            FROM conversation_memory
            WHERE customer_unique_id = ?
              AND conversation_id = ?
        """, (
            customer_unique_id,
            conversation_id
        )).fetchone()

    if row is None:
        return copy_default_memory(default_memory), None

    try:
        memory = json.loads(row["memory_json"])
    except (json.JSONDecodeError, TypeError):
        memory = copy_default_memory(default_memory)

    try:
        pending_action = (
            json.loads(row["pending_action_json"])
            if row["pending_action_json"]
            else None
        )
    except (json.JSONDecodeError, TypeError):
        pending_action = None

    return memory, pending_action


def save_conversation_state(
    customer_unique_id,
    conversation_id,
    memory,
    pending_action=None
):

    initialize_memory_database()

    memory_json = json.dumps(memory, default=str)

    pending_action_json = (
        json.dumps(pending_action, default=str)
        if pending_action is not None
        else None
    )

    now = get_current_time()

    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id
            FROM conversations
            WHERE id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        )).fetchone()

        if conversation is None:
            raise ValueError("Conversation not found for this customer.")

        connection.execute("""
            INSERT INTO conversation_memory (
                conversation_id,
                customer_unique_id,
                memory_json,
                pending_action_json,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(conversation_id)
            DO UPDATE SET
                memory_json = excluded.memory_json,
                pending_action_json = excluded.pending_action_json,
                updated_at = excluded.updated_at
        """, (
            conversation_id,
            customer_unique_id,
            memory_json,
            pending_action_json,
            now
        ))


# ==========================================
# Legacy Customer Memory Compatibility
# ==========================================

def load_customer_memory(customer_unique_id, default_memory):

    initialize_memory_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT memory_json, pending_action_json
            FROM customer_memory
            WHERE customer_unique_id = ?
        """, (customer_unique_id,)).fetchone()

    if row is None:
        return copy_default_memory(default_memory), None

    try:
        memory = json.loads(row["memory_json"])
    except (json.JSONDecodeError, TypeError):
        memory = copy_default_memory(default_memory)

    try:
        pending_action = (
            json.loads(row["pending_action_json"])
            if row["pending_action_json"]
            else None
        )
    except (json.JSONDecodeError, TypeError):
        pending_action = None

    return memory, pending_action


def save_customer_memory(
    customer_unique_id,
    memory,
    pending_action=None
):

    initialize_memory_database()

    memory_json = json.dumps(memory, default=str)

    pending_action_json = (
        json.dumps(pending_action, default=str)
        if pending_action is not None
        else None
    )

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO customer_memory (
                customer_unique_id,
                memory_json,
                pending_action_json,
                updated_at
            )
            VALUES (?, ?, ?, ?)

            ON CONFLICT(customer_unique_id)
            DO UPDATE SET
                memory_json = excluded.memory_json,
                pending_action_json = excluded.pending_action_json,
                updated_at = excluded.updated_at
        """, (
            customer_unique_id,
            memory_json,
            pending_action_json,
            get_current_time()
        ))


# ==========================================
# Create New Conversation
# ==========================================

def create_chat_conversation(
    customer_unique_id,
    title="New Chat"
):

    initialize_memory_database()

    now = get_current_time()

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO conversations (
                customer_unique_id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            customer_unique_id,
            title,
            now,
            now
        ))

        return cursor.lastrowid


# ==========================================
# List Customer Conversations
# ==========================================

def list_chat_conversations(customer_unique_id):

    initialize_memory_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                c.id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN chat_messages m
                ON m.conversation_id = c.id
            WHERE c.customer_unique_id = ?
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.id DESC
        """, (customer_unique_id,)).fetchall()

    return [dict(row) for row in rows]


# ==========================================
# Update Conversation Title
# ==========================================

def update_chat_conversation_title(
    customer_unique_id,
    conversation_id,
    title
):

    initialize_memory_database()

    with get_connection() as connection:

        connection.execute("""
            UPDATE conversations
            SET title = ?
            WHERE id = ?
              AND customer_unique_id = ?
        """, (
            title[:60],
            conversation_id,
            customer_unique_id
        ))


# ==========================================
# Save Chat Message
# ==========================================

def save_chat_message(
    customer_unique_id,
    message,
    conversation_id=None
):

    initialize_memory_database()

    role = message.get("role")
    content = str(message.get("content", ""))

    if role not in ("user", "assistant"):
        raise ValueError("Invalid chat message role.")

    details = {
        key: value
        for key, value in message.items()
        if key not in ("role", "content")
    }

    details_json = json.dumps(details, default=str)
    now = get_current_time()

    with get_connection() as connection:

        if conversation_id is None:

            latest = connection.execute("""
                SELECT id
                FROM conversations
                WHERE customer_unique_id = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
            """, (customer_unique_id,)).fetchone()

            if latest:
                conversation_id = latest["id"]

            else:

                cursor = connection.execute("""
                    INSERT INTO conversations (
                        customer_unique_id,
                        title,
                        created_at,
                        updated_at
                    )
                    VALUES (?, 'New Chat', ?, ?)
                """, (customer_unique_id, now, now))

                conversation_id = cursor.lastrowid

        conversation = connection.execute("""
            SELECT id, title
            FROM conversations
            WHERE id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        )).fetchone()

        if conversation is None:
            raise ValueError("Conversation not found for this customer.")

        connection.execute("""
            INSERT INTO chat_messages (
                customer_unique_id,
                conversation_id,
                role,
                content,
                details_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            customer_unique_id,
            conversation_id,
            role,
            content,
            details_json,
            now
        ))

        if role == "user" and conversation["title"] == "New Chat":

            title = content.strip().replace("\n", " ")

            if title:

                connection.execute("""
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                      AND customer_unique_id = ?
                """, (
                    title[:60],
                    now,
                    conversation_id,
                    customer_unique_id
                ))

            else:

                connection.execute("""
                    UPDATE conversations
                    SET updated_at = ?
                    WHERE id = ?
                      AND customer_unique_id = ?
                """, (
                    now,
                    conversation_id,
                    customer_unique_id
                ))

        else:

            connection.execute("""
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
                  AND customer_unique_id = ?
            """, (
                now,
                conversation_id,
                customer_unique_id
            ))

    return conversation_id


# ==========================================
# Load Messages From One Conversation
# ==========================================

def load_chat_history(
    customer_unique_id,
    limit=100,
    conversation_id=None
):

    initialize_memory_database()

    with get_connection() as connection:

        if conversation_id is None:

            conversation = connection.execute("""
                SELECT id
                FROM conversations
                WHERE customer_unique_id = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
            """, (customer_unique_id,)).fetchone()

            if conversation is None:
                return []

            conversation_id = conversation["id"]

        rows = connection.execute("""
            SELECT role, content, details_json
            FROM chat_messages
            WHERE customer_unique_id = ?
              AND conversation_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (
            customer_unique_id,
            conversation_id,
            limit
        )).fetchall()

    messages = []

    for row in reversed(rows):

        message = {
            "role": row["role"],
            "content": row["content"]
        }

        if row["details_json"]:

            try:
                details = json.loads(row["details_json"])
                message.update(details)
            except (json.JSONDecodeError, TypeError):
                pass

        messages.append(message)

    return messages


# ==========================================
# Delete One Conversation
# ==========================================

def delete_chat_conversation(
    customer_unique_id,
    conversation_id
):

    initialize_memory_database()

    with get_connection() as connection:

        conversation = connection.execute("""
            SELECT id
            FROM conversations
            WHERE id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        )).fetchone()

        if conversation is None:
            return False

        connection.execute("""
            DELETE FROM chat_messages
            WHERE conversation_id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        ))

        connection.execute("""
            DELETE FROM conversation_memory
            WHERE conversation_id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        ))

        connection.execute("""
            DELETE FROM conversations
            WHERE id = ?
              AND customer_unique_id = ?
        """, (
            conversation_id,
            customer_unique_id
        ))

    return True


# ==========================================
# Clear All Customer Chat History
# ==========================================

def clear_chat_history(customer_unique_id):

    initialize_memory_database()

    with get_connection() as connection:

        connection.execute("""
            DELETE FROM chat_messages
            WHERE customer_unique_id = ?
        """, (customer_unique_id,))

        connection.execute("""
            DELETE FROM conversation_memory
            WHERE customer_unique_id = ?
        """, (customer_unique_id,))

        connection.execute("""
            DELETE FROM conversations
            WHERE customer_unique_id = ?
        """, (customer_unique_id,))
