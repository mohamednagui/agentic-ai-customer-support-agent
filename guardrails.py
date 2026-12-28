import re


# ==========================================
# 1. Allowed Tools
# ==========================================

ALLOWED_TOOLS = {
    "get_order_status",
    "get_customer_orders",
    "get_order_tracking",
    "request_order_cancellation",
    "request_refund"
}

READ_ONLY_TOOLS = {
    "get_order_status",
    "get_customer_orders",
    "get_order_tracking"
}

ACTION_TOOLS = {
    "request_order_cancellation",
    "request_refund"
}


# ==========================================
# 2. Extract Order ID
# ==========================================

def extract_order_id(message):

    uuid_match = re.search(
        r"\b[a-fA-F0-9]{32}\b",
        message
    )

    if uuid_match:
        return uuid_match.group(0)

    order_match = re.search(
        r"\border\b"
        r"(?:\s*(?:id|number|no\.?))?"
        r"\s*[:#-]?\s*"
        r"([A-Za-z0-9-]*\d[A-Za-z0-9-]*)\b",
        message,
        re.IGNORECASE
    )

    if order_match:
        return order_match.group(1)

    return None


# ==========================================
# 3. Detect Tracking Requests
# ==========================================

def is_tracking_request(message):

    normalized = message.lower()

    tracking_patterns = [
        r"\btrack\b",
        r"\btracking\b",
        r"\bshipment\b",
        r"\bshipping\b",
        r"\bdelivery\b",
        r"\bdeliver\b",
        r"\bwhere is my package\b",
        r"\bwhere is my order\b",
        r"\bhas it shipped\b",
        r"\bwhen will it arrive\b",
        r"\bwhen will it be delivered\b"
    ]

    return any(
        re.search(pattern, normalized)
        for pattern in tracking_patterns
    )


# ==========================================
# 4. Validate Agent Decision
# ==========================================

def validate_agent_decision(message, classification, decision):

    category = classification.category
    order_id = extract_order_id(message)

    # --------------------------------------
    # Other / Greetings
    # --------------------------------------

    if category == "other":

        decision.action = "respond"
        decision.tool_name = None
        decision.confirmation_required = False
        decision.required_information = []

        return decision

    # --------------------------------------
    # Order Status / Tracking
    # --------------------------------------

    if category == "order_status":

        decision.action = "call_tool"
        decision.confirmation_required = False
        decision.required_information = []

        if order_id and is_tracking_request(message):

            decision.tool_name = "get_order_tracking"

        elif order_id:

            decision.tool_name = "get_order_status"

        else:

            decision.tool_name = "get_customer_orders"

        return decision

    # --------------------------------------
    # Cancellation / Refund
    # --------------------------------------

    if category in ("cancellation", "refund"):

        decision.tool_name = None
        decision.confirmation_required = True

        if not order_id:

            decision.action = "ask_user"
            decision.required_information = ["order ID"]

        else:

            decision.action = "confirm_action"
            decision.required_information = []

        return decision

    # --------------------------------------
    # Complaints
    # --------------------------------------

    if category == "complaint":

        decision.tool_name = None
        decision.confirmation_required = False

        if decision.action in ("call_tool", "confirm_action"):
            decision.action = "ask_user"

        return decision

    # --------------------------------------
    # Unknown Category
    # --------------------------------------

    decision.action = "ask_user"
    decision.tool_name = None
    decision.confirmation_required = False
    decision.required_information = []

    return decision


# ==========================================
# 5. Validate Tool Execution
# ==========================================

def validate_tool_execution(
    tool_name,
    tool_arguments,
    confirmed=False
):

    if tool_name not in ALLOWED_TOOLS:

        raise ValueError(
            "Security blocked an unsupported tool."
        )

    if tool_name in READ_ONLY_TOOLS:
        return True

    if tool_name in ACTION_TOOLS:

        order_id = tool_arguments.get("order_id")

        if not order_id:

            raise ValueError(
                "Security blocked an action without an order ID."
            )

        if not confirmed:

            raise PermissionError(
                "Security blocked an action without customer confirmation."
            )

        return True

    raise ValueError(
        "Security blocked an invalid tool execution."
    )