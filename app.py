
import re
import streamlit as st

from main import (
    CONVERSATION_CONTEXT_MAX_MESSAGES,
    is_valid_order_id,
    process_customer_message,
)
from auth_service import register_user, login_user
from execution_service import is_valid_execution_state

from memory_service import (
    ensure_memory_database_initialized,
    load_conversation_state,
    save_conversation_state,
    save_chat_message,
    save_assistant_message_and_state,
    load_chat_history,
    create_chat_conversation,
    list_chat_conversations,
    delete_chat_conversation,
)


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="AI Customer Support",
    page_icon="🤖",
    layout="centered"
)

ensure_memory_database_initialized()

st.title("🤖 AI Customer Support")
st.caption("Your intelligent customer support assistant")
st.divider()


# ==========================================
# 2. Customer Memory
# ==========================================

def initialize_customer_memory():
    return {
        "orders": [],
        "current_order_id": None,
        "current_intent": None,
        "missing_information": [],
        "awaiting_order_id": False,
        "available_order_ids": [],
        "execution_state": None
    }


def normalize_customer_memory(memory):
    defaults = initialize_customer_memory()
    if not isinstance(memory, dict):
        return defaults

    normalized = dict(defaults)
    orders = memory.get("orders", [])
    if isinstance(orders, list):
        normalized["orders"] = [
            order_id for order_id in orders
            if is_valid_order_id(order_id)
        ]

    current_order_id = memory.get("current_order_id")
    if is_valid_order_id(current_order_id):
        normalized["current_order_id"] = current_order_id

    allowed_intents = {
        "complaint",
        "order_status",
        "refund",
        "cancellation",
        "other",
    }
    current_intent = memory.get("current_intent")
    if isinstance(current_intent, str) and current_intent in allowed_intents:
        normalized["current_intent"] = current_intent

    missing_information = memory.get("missing_information", [])
    if isinstance(missing_information, list):
        normalized["missing_information"] = [
            item for item in missing_information
            if isinstance(item, str)
        ]

    awaiting_order_id = memory.get("awaiting_order_id")
    if isinstance(awaiting_order_id, bool):
        normalized["awaiting_order_id"] = awaiting_order_id

    available_order_ids = memory.get("available_order_ids", [])
    if isinstance(available_order_ids, list):
        normalized["available_order_ids"] = [
            order_id for order_id in available_order_ids
            if is_valid_order_id(order_id)
        ]

    execution_state = memory.get("execution_state")
    if execution_state is None or is_valid_execution_state(execution_state):
        normalized["execution_state"] = execution_state

    return normalized


# ==========================================
# 3. Session State
# ==========================================

DEFAULTS = {
    "auth_user": None,
    "messages": [],
    "customer_memory": initialize_customer_memory(),
    "pending_action": None,
    "loaded_customer_id": None,
    "current_conversation_id": None,
    "conversation_options": {}
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# 4. Conversation Helpers
# ==========================================

def refresh_conversation_list():
    customer_id = st.session_state.auth_user["customer_unique_id"]
    conversations = list_chat_conversations(customer_id)

    st.session_state.conversation_options = {
        item["id"]: item["title"]
        for item in conversations
    }


def save_current_conversation_state():
    if st.session_state.auth_user is None:
        return

    conversation_id = st.session_state.current_conversation_id

    if conversation_id is None:
        return

    customer_id = st.session_state.auth_user["customer_unique_id"]

    save_conversation_state(
        customer_id,
        conversation_id,
        st.session_state.customer_memory,
        st.session_state.pending_action
    )


def start_new_chat():
    customer_id = st.session_state.auth_user["customer_unique_id"]

    conversation_id = create_chat_conversation(
        customer_id,
        "New Chat"
    )

    st.session_state.current_conversation_id = conversation_id
    st.session_state.messages = []
    st.session_state.customer_memory = initialize_customer_memory()
    st.session_state.pending_action = None

    save_current_conversation_state()
    refresh_conversation_list()


def open_chat(conversation_id):
    customer_id = st.session_state.auth_user["customer_unique_id"]

    messages = load_chat_history(
        customer_id,
        limit=500,
        conversation_id=conversation_id
    )

    memory, pending_action = load_conversation_state(
        customer_id,
        conversation_id,
        initialize_customer_memory()
    )

    memory = normalize_customer_memory(memory)

    st.session_state.current_conversation_id = conversation_id
    st.session_state.messages = messages
    st.session_state.customer_memory = memory
    st.session_state.pending_action = pending_action


def restore_customer_session(user):
    customer_id = user["customer_unique_id"]
    conversations = list_chat_conversations(customer_id)

    if not conversations:
        conversation_id = create_chat_conversation(
            customer_id,
            "New Chat"
        )
    else:
        conversation_id = conversations[0]["id"]

    st.session_state.auth_user = user
    st.session_state.loaded_customer_id = customer_id

    open_chat(conversation_id)
    refresh_conversation_list()


def persist_message(message):
    if st.session_state.auth_user is None:
        return

    customer_id = st.session_state.auth_user["customer_unique_id"]
    conversation_id = st.session_state.current_conversation_id

    if conversation_id is None:
        return

    save_chat_message(
        customer_id,
        message,
        conversation_id=conversation_id
    )

    refresh_conversation_list()


def persist_agent_response(message):
    if st.session_state.auth_user is None:
        return

    customer_id = st.session_state.auth_user["customer_unique_id"]
    conversation_id = st.session_state.current_conversation_id
    if conversation_id is None:
        return

    save_assistant_message_and_state(
        customer_id,
        conversation_id,
        message,
        st.session_state.customer_memory,
        st.session_state.pending_action,
    )
    refresh_conversation_list()


def apply_memory_updates(memory_updates):
    if not isinstance(memory_updates, dict):
        return

    allowed_fields = {
        "orders",
        "current_order_id",
        "current_intent",
        "missing_information",
        "awaiting_order_id",
        "available_order_ids"
    }

    memory = st.session_state.customer_memory

    for key, value in memory_updates.items():
        if key in allowed_fields:
            memory[key] = value

    st.session_state.customer_memory = memory


def process_agent_message(message, customer_id):
    memory = st.session_state.customer_memory
    conversation_id = st.session_state.current_conversation_id
    conversation_history = []

    if conversation_id is not None:
        conversation_history = load_chat_history(
            customer_id,
            limit=CONVERSATION_CONTEXT_MAX_MESSAGES + 1,
            conversation_id=conversation_id,
        )

        # The current customer turn has already been persisted by the UI and
        # is passed separately (or embedded in the pending-order prompt).
        if (
            conversation_history
            and conversation_history[-1].get("role") == "user"
        ):
            conversation_history = conversation_history[:-1]

    result = process_customer_message(
        customer_message=message,
        customer_unique_id=customer_id,
        pending_action=st.session_state.pending_action,
        customer_memory=memory,
        execution_state=memory.get("execution_state"),
        conversation_history=conversation_history,
    )

    if "execution_state" in result:
        memory["execution_state"] = result["execution_state"]

    st.session_state.customer_memory = memory

    return result


# ==========================================
# 5. Authentication
# ==========================================

if st.session_state.auth_user is None:

    login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

    with login_tab:
        st.subheader("Welcome Back")

        with st.form("login_form"):
            email = st.text_input(
                "Email",
                autocomplete="username"
            )

            password = st.text_input(
                "Password",
                type="password",
                autocomplete="current-password"
            )

            login_button = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_button:
            user = login_user(email, password)

            if user:
                restore_customer_session(user)
                st.rerun()
            else:
                st.error("Invalid email or password.")

    with signup_tab:
        st.subheader("Create Your Account")

        with st.form("signup_form"):
            new_email = st.text_input(
                "Email Address",
                autocomplete="email"
            )

            new_password = st.text_input(
                "Password",
                type="password",
                autocomplete="new-password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                autocomplete="new-password"
            )

            signup_button = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

        if signup_button:
            if new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                registration_result = register_user(
                    new_email,
                    new_password
                )

                if registration_result["success"]:
                    user = login_user(new_email, new_password)

                    if user:
                        restore_customer_session(user)
                        st.rerun()
                    else:
                        st.error(
                            "Account created, but automatic login failed."
                        )
                else:
                    st.error(registration_result["message"])


# ==========================================
# 6. Customer Support Chat
# ==========================================

else:

    customer_id = st.session_state.auth_user["customer_unique_id"]

    if st.session_state.loaded_customer_id != customer_id:
        restore_customer_session(st.session_state.auth_user)
        st.rerun()

    # --------------------------------------
    # Sidebar: Account
    # --------------------------------------

    st.sidebar.success(
        f"Signed in as: {st.session_state.auth_user['email']}"
    )

    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.auth_user = None
        st.session_state.messages = []
        st.session_state.customer_memory = initialize_customer_memory()
        st.session_state.pending_action = None
        st.session_state.loaded_customer_id = None
        st.session_state.current_conversation_id = None
        st.session_state.conversation_options = {}

        st.rerun()

    st.sidebar.divider()

    # --------------------------------------
    # Sidebar: Conversation History
    # --------------------------------------

    st.sidebar.subheader("💬 Conversations")

    refresh_conversation_list()
    conversations = st.session_state.conversation_options

    if conversations:
        conversation_ids = list(conversations.keys())
        current_id = st.session_state.current_conversation_id

        if current_id not in conversation_ids:
            current_id = conversation_ids[0]

        selected_id = st.sidebar.selectbox(
            "Previous Conversations",
            options=conversation_ids,
            index=conversation_ids.index(current_id),
            format_func=lambda item: conversations.get(
                item,
                "Conversation"
            ),
            key="conversation_selector"
        )

        if selected_id != st.session_state.current_conversation_id:
            open_chat(selected_id)
            st.rerun()

        if st.sidebar.button(
            "🗑️ Delete Current Chat",
            use_container_width=True
        ):
            deleted = delete_chat_conversation(
                customer_id,
                st.session_state.current_conversation_id
            )

            if deleted:
                start_new_chat()
                st.rerun()
            else:
                st.sidebar.error("Conversation could not be deleted.")

    else:
        st.sidebar.caption("No previous conversations yet.")

    st.sidebar.divider()

    # ==========================================
    # 7. Extract Order ID
    # ==========================================

    def extract_order_id(message):
        uuid_match = re.search(
            r"\b[a-fA-F0-9]{32}\b",
            message
        )

        if uuid_match:
            return uuid_match.group(0)

        pattern = (
            r"\border\b"
            r"(?:\s*(?:id|number|no\.?))?"
            r"\s*[:#-]?\s*"
            r"([A-Za-z0-9-]*\d[A-Za-z0-9-]*)\b"
        )

        match = re.search(
            pattern,
            message,
            re.IGNORECASE
        )

        return match.group(1) if match else None

    # ==========================================
    # 8. Display Message Details
    # ==========================================

    def display_message_details(message):
        if message.get("classification"):
            with st.expander("📋 Classification Details"):
                st.json(message["classification"])

        if message.get("decision"):
            with st.expander("🧠 Agent Decision"):
                st.json(message["decision"])

        if message.get("execution_summary"):
            with st.expander("🗂️ Execution Plan Summary"):
                st.json(message["execution_summary"])

        if message.get("tool_result") is not None:
            with st.expander("⚙️ Backend Tool Result"):
                st.json(message["tool_result"])

        if message.get("confirmed_action") is not None:
            with st.expander("✅ Confirmed Action"):
                st.json(message["confirmed_action"])

    # ==========================================
    # 9. Current Conversation
    # ==========================================

    if st.button(
        "＋ New Chat",
        key="new_chat_top",
        type="primary",
        use_container_width=True
    ):
        start_new_chat()
        st.rerun()

    current_title = conversations.get(
        st.session_state.current_conversation_id,
        "New Chat"
    )

    st.caption(f"Current conversation: {current_title}")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                display_message_details(message)

    # ==========================================
    # 10. Customer Input
    # ==========================================

    customer_message = st.chat_input(
        "How can I help you today?"
    )

    if customer_message:

        with st.chat_message("user"):
            st.markdown(customer_message)

        user_message = {
            "role": "user",
            "content": customer_message
        }

        st.session_state.messages.append(user_message)
        persist_message(user_message)

        memory = st.session_state.customer_memory
        pending_action = st.session_state.pending_action

        # ==========================================
        # 11. Handle Pending Order Selection
        # ==========================================

        if memory.get("awaiting_order_id", False):

            selected_order_id = customer_message.strip()
            extracted_id = extract_order_id(customer_message)

            if extracted_id:
                selected_order_id = extracted_id

            available_order_ids = memory.get(
                "available_order_ids",
                []
            )

            if selected_order_id not in available_order_ids:

                assistant_response = (
                    "Please provide a valid order ID from your "
                    "orders so I can check its status."
                )

                with st.chat_message("assistant"):
                    st.markdown(assistant_response)

                assistant_message = {
                    "role": "assistant",
                    "content": assistant_response
                }

                st.session_state.messages.append(assistant_message)
                persist_agent_response(assistant_message)

            else:

                memory["current_order_id"] = selected_order_id
                memory["awaiting_order_id"] = False

                agent_message = f"""
The customer wants to know the status of this specific order.

Customer-provided order ID: {selected_order_id}

Use get_order_status to retrieve this order.
Do not retrieve all customer orders.
"""

                with st.chat_message("assistant"):

                    with st.spinner("Checking your order..."):

                        try:
                            result = process_agent_message(
                                agent_message,
                                customer_id,
                            )

                            final_response = result["final_response"]

                            classification = result.get("classification")
                            decision = result.get("decision")
                            tool_result = result.get("tool_result")
                            confirmed_action = result.get("confirmed_action")

                            st.session_state.pending_action = (
                                result.get("pending_action")
                            )

                            apply_memory_updates(
                                result.get("memory_updates")
                            )

                            memory = st.session_state.customer_memory
                            memory["current_order_id"] = selected_order_id
                            memory["awaiting_order_id"] = False
                            memory["available_order_ids"] = []

                            if classification:
                                memory["current_intent"] = (
                                    classification["category"]
                                )
                                memory["missing_information"] = (
                                    classification.get(
                                        "missing_information",
                                        []
                                    )
                                )

                            st.markdown(final_response)

                            assistant_message = {
                                "role": "assistant",
                                "content": final_response,
                                "classification": classification,
                                "decision": decision,
                                "tool_result": tool_result,
                                "confirmed_action": confirmed_action,
                                "execution_summary": result.get(
                                    "execution_summary"
                                )
                            }

                            display_message_details(assistant_message)

                            st.session_state.messages.append(assistant_message)
                            persist_agent_response(assistant_message)

                        except Exception as error:
                            error_message = f"Something went wrong: {error}"
                            st.error(error_message)

                            assistant_message = {
                                "role": "assistant",
                                "content": error_message
                            }

                            st.session_state.messages.append(assistant_message)
                            persist_agent_response(assistant_message)

        # ==========================================
        # 12. Normal Customer Message
        # ==========================================

        else:

            extracted_order_id = extract_order_id(customer_message)

            if extracted_order_id:
                memory["current_order_id"] = extracted_order_id

                if extracted_order_id not in memory["orders"]:
                    memory["orders"].append(extracted_order_id)

            with st.chat_message("assistant"):

                with st.spinner("AI is thinking..."):

                    try:
                        result = process_agent_message(
                            customer_message,
                            customer_id,
                        )

                        final_response = result["final_response"]

                        classification = result.get("classification")
                        decision = result.get("decision")
                        tool_result = result.get("tool_result")
                        confirmed_action = result.get("confirmed_action")

                        st.session_state.pending_action = (
                            result.get("pending_action")
                        )

                        apply_memory_updates(
                            result.get("memory_updates")
                        )

                        memory = st.session_state.customer_memory

                        if classification:
                            memory["current_intent"] = (
                                classification["category"]
                            )
                            memory["missing_information"] = (
                                classification.get(
                                    "missing_information",
                                    []
                                )
                            )

                        # ----------------------------------
                        tool_data = (
                            tool_result.get("data")
                            if isinstance(tool_result, dict)
                            and tool_result.get("success")
                            else tool_result
                        )

                        multiple_orders = (
                            classification is not None
                            and classification["category"] == "order_status"
                            and isinstance(tool_data, list)
                            and len(tool_data) > 1
                        )

                        if multiple_orders:
                            available_order_ids = [
                                order["order_id"]
                                for order in tool_data
                                if isinstance(order, dict)
                                and order.get("order_id")
                            ]

                            memory["orders"] = available_order_ids
                            memory["available_order_ids"] = available_order_ids
                            memory["awaiting_order_id"] = True
                            memory["current_order_id"] = None

                            final_response = (
                                f"I found {len(available_order_ids)} orders "
                                "in your account. Please provide the order ID "
                                "you want me to check."
                            )

                            tool_result_to_display = None

                        else:
                            tool_result_to_display = tool_result

                            if (
                                classification is not None
                                and classification["category"] == "order_status"
                            ):
                                memory["awaiting_order_id"] = False
                                memory["available_order_ids"] = []

                                if (
                                    isinstance(tool_data, list)
                                    and len(tool_data) == 1
                                ):
                                    selected_order_id = tool_data[0]["order_id"]
                                    memory["orders"] = [selected_order_id]
                                    memory["current_order_id"] = selected_order_id

                        st.markdown(final_response)

                        assistant_message = {
                            "role": "assistant",
                            "content": final_response,
                            "classification": classification,
                            "decision": decision,
                            "tool_result": tool_result_to_display,
                            "confirmed_action": confirmed_action,
                            "execution_summary": result.get(
                                "execution_summary"
                            )
                        }

                        display_message_details(assistant_message)

                        st.session_state.messages.append(assistant_message)
                        persist_agent_response(assistant_message)

                    except Exception as error:
                        error_message = f"Something went wrong: {error}"
                        st.error(error_message)

                        assistant_message = {
                            "role": "assistant",
                            "content": error_message
                        }

                        st.session_state.messages.append(assistant_message)
                        persist_agent_response(assistant_message)


    # ==========================================
    # 13. Customer Memory
    # ==========================================

    with st.expander("🧠 Customer Memory"):
        st.json(st.session_state.customer_memory)

    # ==========================================
    # 14. Execution State
    # ==========================================

    execution_state = st.session_state.customer_memory.get(
        "execution_state"
    )

    if execution_state:
        with st.expander("🚀 Agent Execution State"):
            st.json(execution_state)

    # ==========================================
    # 15. Pending Action Status
    # ==========================================

    if st.session_state.pending_action:
        st.warning("You have an action waiting for confirmation.")

        st.write(
            "Action:",
            st.session_state.pending_action["action"]
        )

        st.write(
            "Order ID:",
            st.session_state.pending_action["order_id"]
        )

    # ==========================================
    # 16. Clear Current Conversation
    # ==========================================

    if st.session_state.messages:
        if st.button(
            "🗑️ Clear Current Chat",
            use_container_width=True
        ):
            delete_chat_conversation(
                customer_id,
                st.session_state.current_conversation_id
            )

            start_new_chat()
            st.rerun()
