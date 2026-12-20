
import json
import os
import re
import time
import logging
from logging.handlers import RotatingFileHandler
from typing import Literal

from groq import Groq
from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict

from data_service import (
    get_order_status,
    get_customer_orders,
    get_order_tracking,
    request_order_cancellation,
    request_refund
)

from guardrails import (
    validate_agent_decision,
    validate_tool_execution,
    extract_order_id
)

from planning_service import create_execution_plan

from execution_service import (
    initialize_execution_state,
    update_step_status,
    get_task_summary
)


# ==========================================
# 1. Logging Configuration
# ==========================================

logger = logging.getLogger("customer_support_agent")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    file_handler = RotatingFileHandler(
        "agent.log",
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8"
    )

    console_handler = logging.StreamHandler()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)


# ==========================================
# 2. Pydantic Models
# ==========================================

class CustomerClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "complaint",
        "order_status",
        "refund",
        "cancellation",
        "other"
    ]

    reason: str
    missing_information: list[str]


class AgentDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "call_tool",
        "ask_user",
        "confirm_action",
        "respond"
    ]

    reason: str
    required_information: list[str]
    tool_name: str | None
    confirmation_required: bool


# ==========================================
# 3. API Connections
# ==========================================

gemini_api_key = os.getenv("GEMINI_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is missing!")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing!")

client = genai.Client(api_key=gemini_api_key)
groq_client = Groq(api_key=groq_api_key)

logger.info("AI clients initialized successfully.")

GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "openai/gpt-oss-20b"

MAX_RETRIES = 3
RETRY_BASE_DELAY = 1
RETRY_MAX_DELAY = 4


# ==========================================
# 4. System Prompts
# ==========================================

CLASSIFICATION_PROMPT = """
You are a customer support classification assistant.

Classify the customer's message into one category:
complaint, order_status, refund, cancellation, other.

Rules:
- Identify the customer's actual intent.
- Explain the reason behind the classification.
- Identify missing information when necessary.
- Never invent information.
- If the customer provides an order ID, consider it available.
- Do not mark order ID as missing for order status requests.
- The backend can retrieve all authenticated customer orders.
- Tracking, shipping, delivery, and package-location questions
  must be classified as order_status.
- Greetings, thanks, and goodbyes are other.
- If the message is unclear, use other.
- Understand contextual requests about previously mentioned orders.
"""

GROQ_CLASSIFICATION_PROMPT = CLASSIFICATION_PROMPT + """
Return valid JSON with exactly these keys:
{
    "category": "complaint, order_status, refund, cancellation, or other",
    "reason": "string",
    "missing_information": ["string"]
}
Return JSON only.
"""

DECISION_PROMPT = """
You are an AI Agent Decision Maker for a customer support system.

Available actions:
- call_tool
- ask_user
- confirm_action
- respond

Available tools:
- get_order_status
- get_customer_orders
- get_order_tracking
- request_order_cancellation
- request_refund

Rules:
1. Greetings, thanks, and goodbyes use respond.
2. Order status:
   - With an ID, use get_order_status.
   - Without an ID, use get_customer_orders.
3. Tracking requests use get_order_tracking.
4. Cancellation and refund:
   - Never execute directly.
   - Ask for missing information first.
   - If order ID is available, choose confirm_action.
5. If unclear, choose ask_user.
6. Never invent information or ask for internal customer ID.
7. Set confirmation_required to true only when needed.
8. tool_name must be null unless action is call_tool.
"""

FINAL_RESPONSE_PROMPT = """
You are a professional customer support assistant.

Use the customer's message and backend result to write a
clear, polite response.

Rules:
- Never invent information.
- Use only the backend result.
- If multiple orders are returned, ask which order to check.
- If an order is not found, explain clearly.
- Explain available tracking milestones.
- If a tracking date is missing, say it is unavailable.
- Dataset milestones are not live GPS tracking.
- Never claim live tracking information.
- Keep the response concise and helpful.
"""


# ==========================================
# 5. Gemini Schemas
# ==========================================

classification_schema = types.Schema(
    type="OBJECT",
    properties={
        "category": types.Schema(
            type="STRING",
            enum=[
                "complaint",
                "order_status",
                "refund",
                "cancellation",
                "other"
            ]
        ),
        "reason": types.Schema(type="STRING"),
        "missing_information": types.Schema(
            type="ARRAY",
            items=types.Schema(type="STRING")
        )
    },
    required=[
        "category",
        "reason",
        "missing_information"
    ]
)

decision_schema = types.Schema(
    type="OBJECT",
    properties={
        "action": types.Schema(
            type="STRING",
            enum=[
                "call_tool",
                "ask_user",
                "confirm_action",
                "respond"
            ]
        ),
        "reason": types.Schema(type="STRING"),
        "required_information": types.Schema(
            type="ARRAY",
            items=types.Schema(type="STRING")
        ),
        "tool_name": types.Schema(
            type="STRING",
            nullable=True
        ),
        "confirmation_required": types.Schema(type="BOOLEAN")
    },
    required=[
        "action",
        "reason",
        "required_information",
        "tool_name",
        "confirmation_required"
    ]
)


# ==========================================
# 6. Error Handling and Retry System
# ==========================================

def is_temporary_error(error):
    error_code = getattr(error, "code", None)

    if error_code is None:
        error_code = getattr(error, "status_code", None)

    if error_code is None:
        error_code = getattr(error, "status", None)

    try:
        if error_code is not None:
            if int(error_code) in (408, 429, 500, 502, 503, 504):
                return True
    except (TypeError, ValueError):
        pass

    temporary_names = {
        "TimeoutError",
        "ConnectionError",
        "APITimeoutError",
        "APIConnectionError",
        "ConnectError",
        "ReadTimeout",
        "ConnectTimeout",
        "Timeout"
    }

    return type(error).__name__ in temporary_names


def run_with_retries(
    operation,
    provider,
    stage,
    max_attempts=MAX_RETRIES
):
    for attempt in range(1, max_attempts + 1):
        try:
            result = operation()

            if attempt > 1:
                logger.info(
                    "%s recovered during %s. Attempt=%s",
                    provider,
                    stage,
                    attempt
                )

            return result

        except Exception as error:
            temporary = is_temporary_error(error)

            if not temporary or attempt >= max_attempts:
                logger.exception(
                    "%s failed during %s. Attempt=%s",
                    provider,
                    stage,
                    attempt
                )
                raise

            delay = min(
                RETRY_BASE_DELAY * (2 ** (attempt - 1)),
                RETRY_MAX_DELAY
            )

            logger.warning(
                "%s temporary error during %s. "
                "Attempt %s/%s. Retrying in %s seconds.",
                provider,
                stage,
                attempt,
                max_attempts,
                delay
            )

            time.sleep(delay)

    raise RuntimeError(f"{provider} failed during {stage}.")


# ==========================================
# 7. Memory and Context Helpers
# ==========================================

def is_valid_order_id(order_id):
    if not isinstance(order_id, str):
        return False

    return bool(
        re.fullmatch(r"[a-fA-F0-9]{32}", order_id.strip())
    )


def message_references_previous_order(message):
    normalized = message.lower().strip()

    patterns = [
        r"\bit\b",
        r"\bthis order\b",
        r"\bthat order\b",
        r"\bthe same order\b",
        r"\bsame order\b",
        r"\bprevious order\b",
        r"\blast order\b",
        r"\bthat one\b",
        r"\bthis one\b",
        r"\bcheck it again\b",
        r"\bcheck again\b",
        r"\bcancel it\b",
        r"\bcancel that\b",
        r"\brefund it\b",
        r"\brefund that\b",
        r"\btrack it\b",
        r"\btrack that\b"
    ]

    return any(
        re.search(pattern, normalized)
        for pattern in patterns
    )


def resolve_contextual_order_id(customer_message, customer_memory):
    if not isinstance(customer_memory, dict):
        return None

    current_order_id = customer_memory.get("current_order_id")

    if not is_valid_order_id(current_order_id):
        return None

    explicit_order_id = extract_order_id(customer_message)

    if explicit_order_id:
        return explicit_order_id

    if message_references_previous_order(customer_message):
        return current_order_id

    return None


def build_contextual_message(customer_message, order_id):
    if not order_id:
        return customer_message

    return f"""
Customer's original message:
{customer_message}

Authenticated conversation context:
Previously selected order ID: {order_id}

Treat this ID as the order referenced by the current message.
Do not ask for the ID again.

The customer's original intent determines the action.
Never execute cancellation or refund without explicit confirmation.
"""


def build_memory_updates(
    customer_memory,
    order_id=None,
    intent=None,
    missing_information=None
):
    updates = {}

    if order_id and is_valid_order_id(order_id):
        updates["current_order_id"] = order_id

        existing_orders = []

        if isinstance(customer_memory, dict):
            existing_orders = customer_memory.get("orders", [])

        if not isinstance(existing_orders, list):
            existing_orders = []

        updated_orders = list(existing_orders)

        if order_id not in updated_orders:
            updated_orders.append(order_id)

        updates["orders"] = updated_orders

    if intent:
        updates["current_intent"] = intent

    if missing_information is not None:
        updates["missing_information"] = missing_information

    return updates


# ==========================================
# 8. Greeting and Confirmation Detection
# ==========================================

def detect_greeting(message):
    normalized = re.sub(
        r"[^a-z\s]",
        "",
        message.lower()
    ).strip()

    greetings = {
        "hi", "hello", "hey", "hi there",
        "hello there", "hey there",
        "good morning", "good afternoon", "good evening"
    }

    thanks = {
        "thanks", "thank you",
        "thanks a lot", "thank you so much"
    }

    goodbyes = {
        "bye", "goodbye", "see you", "see you later"
    }

    if normalized in greetings:
        return "greeting"

    if normalized in thanks:
        return "thanks"

    if normalized in goodbyes:
        return "goodbye"

    return None


def detect_confirmation(message):
    normalized = re.sub(
        r"[^a-z\s]",
        "",
        message.lower()
    ).strip()

    positive = {
        "yes", "yes please", "confirm", "confirmed",
        "i confirm", "i agree", "go ahead",
        "proceed", "please proceed", "do it", "continue"
    }

    negative = {
        "no", "no thanks", "cancel", "cancel it",
        "i refuse", "i do not confirm",
        "dont proceed", "do not proceed",
        "stop", "never mind"
    }

    if normalized in positive:
        return "yes"

    if normalized in negative:
        return "no"

    return None


# ==========================================
# 9. Classification
# ==========================================

def classify_with_groq(customer_message):
    logger.info("Using Groq for classification.")

    def operation():
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": GROQ_CLASSIFICATION_PROMPT
                },
                {
                    "role": "user",
                    "content": customer_message
                }
            ],
            response_format={"type": "json_object"}
        )

        data = json.loads(
            response.choices[0].message.content
        )

        return CustomerClassification.model_validate(data)

    classification = run_with_retries(
        operation,
        "Groq",
        "classification"
    )

    logger.info(
        "Groq classification successful. Category=%s",
        classification.category
    )

    return classification


def classify_customer_message(customer_message):
    def operation():
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=customer_message,
            config=types.GenerateContentConfig(
                system_instruction=CLASSIFICATION_PROMPT,
                response_mime_type="application/json",
                response_schema=classification_schema
            )
        )

        if not response.text:
            raise ValueError("Gemini returned empty classification.")

        return CustomerClassification.model_validate_json(
            response.text
        )

    try:
        classification = run_with_retries(
            operation,
            "Gemini",
            "classification"
        )

        logger.info(
            "Gemini classification successful. Category=%s",
            classification.category
        )

        return classification

    except Exception as error:
        if not is_temporary_error(error):
            raise

        logger.warning("Gemini unavailable. Switching to Groq.")

        return classify_with_groq(customer_message)


# ==========================================
# 10. Planning Integration
# ==========================================

def create_agent_plan(customer_message, classification, order_id=None):
    if classification.category == "other":
        return None

    try:
        logger.info(
            "Creating execution plan. Category=%s",
            classification.category
        )

        return create_execution_plan(
            customer_message=customer_message,
            category=classification.category,
            order_id=order_id
        )

    except Exception:
        logger.exception("Planning failed.")
        return None


def create_task_state(execution_plan):
    if not execution_plan:
        return None

    try:
        state = initialize_execution_state(execution_plan)

        logger.info(
            "Execution state initialized. Steps=%s",
            len(state["steps"])
        )

        return state

    except Exception:
        logger.exception("Could not initialize execution state.")
        return None


def find_plan_step(
    task_state,
    tool_name,
    allowed_statuses=None
):
    if not task_state:
        return None

    if allowed_statuses is None:
        allowed_statuses = [
            "pending",
            "waiting_confirmation"
        ]

    for step in task_state.get("steps", []):
        if (
            step.get("tool_name") == tool_name
            and step.get("status") in allowed_statuses
        ):
            return step.get("step_number")

    return None


def record_plan_tool_result(
    task_state,
    tool_name,
    result,
    error=None
):
    if not task_state:
        return task_state

    step_number = find_plan_step(
        task_state,
        tool_name,
        ["pending", "waiting_confirmation", "running"]
    )

    if step_number is None:
        return task_state

    try:
        task_state = update_step_status(
            task_state,
            step_number,
            "running"
        )

        if error is not None:
            task_state = update_step_status(
                task_state,
                step_number,
                "failed",
                error=str(error)
            )
        else:
            task_state = update_step_status(
                task_state,
                step_number,
                "completed",
                result=result
            )

        logger.info(
            "Plan step updated. Tool=%s Step=%s",
            tool_name,
            step_number
        )

    except Exception:
        logger.exception("Could not update plan step.")

    return task_state


def pause_plan_for_confirmation(task_state, tool_name):
    if not task_state:
        return task_state

    step_number = find_plan_step(
        task_state,
        tool_name,
        ["pending"]
    )

    if step_number is None:
        return task_state

    try:
        return update_step_status(
            task_state,
            step_number,
            "waiting_confirmation"
        )
    except Exception:
        logger.exception("Could not pause plan step.")
        return task_state


# ==========================================
# 11. Decision Making
# ==========================================

def make_decision_with_groq(customer_message, classification):
    logger.info("Using Groq for decision making.")

    def operation():
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": DECISION_PROMPT + """
Return JSON only with these keys:
{
    "action": "call_tool, ask_user, confirm_action, or respond",
    "reason": "string",
    "required_information": [],
    "tool_name": "tool name or null",
    "confirmation_required": false
}
"""
                },
                {
                    "role": "user",
                    "content": (
                        f"Customer message: {customer_message}\n"
                        f"Classification: "
                        f"{json.dumps(classification.model_dump())}"
                    )
                }
            ],
            response_format={"type": "json_object"}
        )

        data = json.loads(
            response.choices[0].message.content
        )

        return AgentDecision.model_validate(data)

    return run_with_retries(
        operation,
        "Groq",
        "decision making"
    )


def make_agent_decision(customer_message, classification):
    def operation():
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=(
                f"Customer message:\n{customer_message}\n\n"
                f"Classification:\n"
                f"{json.dumps(classification.model_dump())}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=DECISION_PROMPT,
                response_mime_type="application/json",
                response_schema=decision_schema
            )
        )

        if not response.text:
            raise ValueError("Gemini returned empty decision.")

        return AgentDecision.model_validate_json(response.text)

    try:
        decision = run_with_retries(
            operation,
            "Gemini",
            "decision making"
        )

        logger.info(
            "Gemini decision successful. Action=%s",
            decision.action
        )

        return decision

    except Exception as error:
        if not is_temporary_error(error):
            raise

        logger.warning("Gemini unavailable. Switching to Groq.")

        return make_decision_with_groq(
            customer_message,
            classification
        )


# ==========================================
# 12. Backend Tool Executor
# ==========================================

def execute_customer_tool(
    tool_name,
    tool_arguments,
    customer_unique_id,
    confirmed=False
):
    logger.info("Executing backend tool: %s", tool_name)

    validate_tool_execution(
        tool_name=tool_name,
        tool_arguments=tool_arguments,
        confirmed=confirmed
    )

    if tool_name == "get_order_status":
        order_id = tool_arguments.get("order_id")

        if not order_id:
            raise ValueError("Order ID is required.")

        result = get_order_status(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    elif tool_name == "get_order_tracking":
        order_id = tool_arguments.get("order_id")

        if not order_id:
            raise ValueError("Order ID is required.")

        result = get_order_tracking(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    elif tool_name == "get_customer_orders":
        result = get_customer_orders(
            customer_unique_id=customer_unique_id
        )

    elif tool_name == "request_order_cancellation":
        order_id = tool_arguments.get("order_id")

        if not order_id:
            raise ValueError("Order ID is required.")

        result = request_order_cancellation(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    elif tool_name == "request_refund":
        order_id = tool_arguments.get("order_id")

        if not order_id:
            raise ValueError("Order ID is required.")

        result = request_refund(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    else:
        raise ValueError("Unknown tool.")

    logger.info("Backend tool completed: %s", tool_name)
    return result


# ==========================================
# 13. Final Response Generation
# ==========================================

def generate_final_response_with_gemini(
    customer_message,
    function_result
):
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            f"Customer message:\n{customer_message}\n\n"
            f"Backend result:\n{json.dumps(function_result)}\n\n"
            "Write the final response to the customer."
        ),
        config=types.GenerateContentConfig(
            system_instruction=FINAL_RESPONSE_PROMPT
        )
    )

    if not response.text:
        raise ValueError("Gemini returned empty final response.")

    return response.text


def generate_final_response_with_groq(
    customer_message,
    function_result
):
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": FINAL_RESPONSE_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"Customer message:\n{customer_message}\n\n"
                    f"Backend result:\n{json.dumps(function_result)}"
                )
            }
        ]
    )

    final_response = response.choices[0].message.content

    if not final_response:
        raise ValueError("Groq returned empty final response.")

    return final_response


def generate_final_response(customer_message, function_result):
    try:
        return run_with_retries(
            lambda: generate_final_response_with_gemini(
                customer_message,
                function_result
            ),
            "Gemini",
            "final response generation"
        )

    except Exception as error:
        if not is_temporary_error(error):
            raise

        logger.warning("Gemini unavailable. Switching to Groq.")

        return run_with_retries(
            lambda: generate_final_response_with_groq(
                customer_message,
                function_result
            ),
            "Groq",
            "final response generation"
        )


# ==========================================
# 14. Result Builder
# ==========================================

def build_result(
    classification=None,
    decision=None,
    tool_result=None,
    final_response=None,
    pending_action=None,
    confirmed_action=None,
    memory_updates=None,
    execution_plan=None,
    execution_state=None
):
    summary = None

    if execution_state:
        try:
            summary = get_task_summary(execution_state)
        except Exception:
            logger.exception("Could not create task summary.")

    return {
        "classification": (
            classification.model_dump()
            if classification else None
        ),
        "decision": (
            decision.model_dump()
            if decision else None
        ),
        "execution_plan": execution_plan,
        "execution_state": execution_state,
        "execution_summary": summary,
        "tool_result": tool_result,
        "final_response": final_response,
        "pending_action": pending_action,
        "confirmed_action": confirmed_action,
        "memory_updates": memory_updates or {}
    }


# ==========================================
# 15. Internal Agent Processing
# ==========================================

def _process_customer_message(
    customer_message,
    customer_unique_id,
    pending_action=None,
    customer_memory=None,
    execution_state=None
):
    if not customer_unique_id:
        raise ValueError("Customer identity is required.")

    if not customer_message or not customer_message.strip():
        raise ValueError("Customer message cannot be empty.")

    customer_message = customer_message.strip()

    if not isinstance(customer_memory, dict):
        customer_memory = {}

    logger.info("Customer request processing started.")

    # --------------------------------------
    # STEP 1: Existing Pending Action
    # --------------------------------------

    if pending_action:
        if pending_action.get("customer_unique_id") != customer_unique_id:
            logger.warning("Pending action identity mismatch.")
            pending_action = None

        else:
            confirmation = detect_confirmation(customer_message)

            if confirmation == "yes":
                action_type = pending_action["action"]
                order_id = pending_action["order_id"]

                if action_type == "cancellation":
                    tool_name = "request_order_cancellation"
                elif action_type == "refund":
                    tool_name = "request_refund"
                else:
                    return build_result(
                        final_response="This confirmed action is not supported.",
                        pending_action=None,
                        execution_state=execution_state
                    )

                confirmed_action = {
                    "action": action_type,
                    "order_id": order_id,
                    "customer_unique_id": customer_unique_id
                }

                function_result = execute_customer_tool(
                    tool_name=tool_name,
                    tool_arguments={"order_id": order_id},
                    customer_unique_id=customer_unique_id,
                    confirmed=True
                )

                execution_state = record_plan_tool_result(
                    execution_state,
                    tool_name,
                    function_result
                )

                return build_result(
                    tool_result=function_result,
                    final_response=function_result.get(
                        "message",
                        "Your request has been recorded."
                    ),
                    pending_action=None,
                    confirmed_action=confirmed_action,
                    execution_state=execution_state,
                    memory_updates=build_memory_updates(
                        customer_memory,
                        order_id=order_id,
                        intent=action_type,
                        missing_information=[]
                    )
                )

            elif confirmation == "no":
                logger.info("Customer rejected pending action.")

                if execution_state:
                    action_type = pending_action.get("action")
                    tool_name = (
                        "request_order_cancellation"
                        if action_type == "cancellation"
                        else "request_refund"
                    )

                    step_number = find_plan_step(
                        execution_state,
                        tool_name,
                        ["waiting_confirmation"]
                    )

                    if step_number is not None:
                        try:
                            execution_state = update_step_status(
                                execution_state,
                                step_number,
                                "skipped"
                            )
                        except Exception:
                            logger.exception(
                                "Could not mark rejected plan step."
                            )

                return build_result(
                    final_response=(
                        "Your request has been cancelled. "
                        "No changes have been made to your order."
                    ),
                    pending_action=None,
                    execution_state=execution_state
                )

            else:
                return build_result(
                    final_response=(
                        "I still need your confirmation. "
                        "Please reply Yes to confirm or No to cancel."
                    ),
                    pending_action=pending_action,
                    execution_state=execution_state
                )

    # --------------------------------------
    # STEP 2: Resolve Context
    # --------------------------------------

    explicit_order_id = extract_order_id(customer_message)

    contextual_order_id = resolve_contextual_order_id(
        customer_message,
        customer_memory
    )

    effective_message = customer_message

    if contextual_order_id:
        effective_message = build_contextual_message(
            customer_message,
            contextual_order_id
        )
    elif explicit_order_id:
        contextual_order_id = explicit_order_id

    # --------------------------------------
    # STEP 3: Greetings
    # --------------------------------------

    greeting_type = detect_greeting(customer_message)

    if greeting_type:
        responses = {
            "greeting": (
                "Hello! Welcome to Customer Support. "
                "How can I help you today?"
            ),
            "thanks": (
                "You're welcome! I'm happy to help. "
                "Is there anything else you need?"
            ),
            "goodbye": (
                "Goodbye! Thank you for contacting Customer Support."
            )
        }

        return build_result(
            final_response=responses[greeting_type],
            execution_state=execution_state
        )

    # --------------------------------------
    # STEP 4: Classification
    # --------------------------------------

    logger.info("Agent stage: classification.")
    classification = classify_customer_message(effective_message)

    # --------------------------------------
    # STEP 5: Planning and Task State
    # --------------------------------------

    execution_plan = create_agent_plan(
        effective_message,
        classification,
        contextual_order_id
    )

    if execution_plan:
        execution_state = create_task_state(execution_plan)

    # --------------------------------------
    # STEP 6: Decision
    # --------------------------------------

    decision = make_agent_decision(
        effective_message,
        classification
    )

    # --------------------------------------
    # STEP 7: Guardrails
    # --------------------------------------

    decision = validate_agent_decision(
        effective_message,
        classification,
        decision
    )

    logger.info(
        "Guardrails completed. Action=%s Tool=%s",
        decision.action,
        decision.tool_name
    )

    # --------------------------------------
    # STEP 8: Memory Updates
    # --------------------------------------

    memory_updates = build_memory_updates(
        customer_memory,
        order_id=contextual_order_id,
        intent=classification.category,
        missing_information=classification.missing_information
    )

    result = build_result(
        classification=classification,
        decision=decision,
        memory_updates=memory_updates,
        execution_plan=execution_plan,
        execution_state=execution_state
    )

    # --------------------------------------
    # STEP 9: Ask User
    # --------------------------------------

    if decision.action == "ask_user":
        if decision.required_information:
            result["final_response"] = (
                "I need some additional information: "
                + ", ".join(decision.required_information)
            )
        else:
            result["final_response"] = (
                "Could you please clarify your request?"
            )

        return result

    # --------------------------------------
    # STEP 10: Confirmation
    # --------------------------------------

    if decision.action == "confirm_action":
        order_id = extract_order_id(effective_message)

        if not order_id:
            order_id = contextual_order_id

        if not order_id:
            result["final_response"] = (
                "Please provide the order ID first."
            )
            return result

        if classification.category == "cancellation":
            planned_tool = "request_order_cancellation"
        elif classification.category == "refund":
            planned_tool = "request_refund"
        else:
            planned_tool = None

        execution_state = pause_plan_for_confirmation(
            execution_state,
            planned_tool
        )

        result["execution_state"] = execution_state

        if execution_state:
            result["execution_summary"] = get_task_summary(
                execution_state
            )

        pending_action = {
            "action": classification.category,
            "order_id": order_id,
            "customer_unique_id": customer_unique_id
        }

        result["pending_action"] = pending_action

        result["memory_updates"] = build_memory_updates(
            customer_memory,
            order_id=order_id,
            intent=classification.category,
            missing_information=[]
        )

        result["final_response"] = (
            f"You requested a {classification.category} "
            f"for order {order_id}.\n\n"
            "Please confirm that you want to continue. "
            "Reply Yes to confirm or No to cancel. "
            "No changes have been made to your order."
        )

        return result

    # --------------------------------------
    # STEP 11: Respond
    # --------------------------------------

    if decision.action == "respond":
        result["final_response"] = (
            "I understand your request. "
            "Could you provide more details so I can help you?"
        )
        return result

    # --------------------------------------
    # STEP 12: Execute Existing Guarded Tool
    # --------------------------------------

    if decision.action == "call_tool":
        tool_arguments = {}

        if decision.tool_name in (
            "get_order_status",
            "get_order_tracking"
        ):
            order_id = extract_order_id(effective_message)

            if not order_id:
                order_id = contextual_order_id

            if not order_id:
                result["final_response"] = (
                    "Please provide the order ID you want me to check."
                )
                return result

            tool_arguments = {"order_id": order_id}

            result["memory_updates"] = build_memory_updates(
                customer_memory,
                order_id=order_id,
                intent=classification.category,
                missing_information=[]
            )

        function_result = execute_customer_tool(
            tool_name=decision.tool_name,
            tool_arguments=tool_arguments,
            customer_unique_id=customer_unique_id,
            confirmed=False
        )

        result["tool_result"] = function_result

        execution_state = record_plan_tool_result(
            execution_state,
            decision.tool_name,
            function_result
        )

        result["execution_state"] = execution_state

        if execution_state:
            result["execution_summary"] = get_task_summary(
                execution_state
            )

        logger.info("Agent stage: final response generation.")

        result["final_response"] = generate_final_response(
            customer_message,
            function_result
        )

        logger.info("Customer request processing completed.")
        return result

    raise ValueError(f"Unknown agent action: {decision.action}")


# ==========================================
# 16. Public Agent Function
# ==========================================

def process_customer_message(
    customer_message,
    customer_unique_id,
    pending_action=None,
    customer_memory=None,
    execution_state=None
):
    try:
        return _process_customer_message(
            customer_message=customer_message,
            customer_unique_id=customer_unique_id,
            pending_action=pending_action,
            customer_memory=customer_memory,
            execution_state=execution_state
        )

    except Exception:
        logger.exception(
            "Unexpected error while processing customer request."
        )

        return build_result(
            final_response=(
                "Sorry, something went wrong while processing "
                "your request. Please try again later."
            ),
            pending_action=pending_action,
            execution_state=execution_state
        )


# ==========================================
# 17. Test Agent
# ==========================================

if __name__ == "__main__":
    test_message = (
        "What is the status of my order "
        "e481f51cbdc54678b7cc49136f2d6af7?"
    )

    test_customer_unique_id = (
        "36edbb3fb164b1f16485364b6fb04c73"
    )

    result = process_customer_message(
        customer_message=test_message,
        customer_unique_id=test_customer_unique_id,
        customer_memory={
            "orders": [],
            "current_order_id": None,
            "current_intent": None,
            "missing_information": [],
            "awaiting_order_id": False,
            "available_order_ids": []
        }
    )

    print("\nClassification:")
    print(json.dumps(result["classification"], indent=4))

    print("\nDecision:")
    print(json.dumps(result["decision"], indent=4))

    print("\nExecution Plan:")
    print(json.dumps(result["execution_plan"], indent=4))

    print("\nExecution State:")
    print(json.dumps(result["execution_state"], indent=4))

    print("\nExecution Summary:")
    print(json.dumps(result["execution_summary"], indent=4))

    if result["tool_result"] is not None:
        print("\nBackend Tool Result:")
        print(json.dumps(result["tool_result"], indent=4))

    print("\nMemory Updates:")
    print(json.dumps(result["memory_updates"], indent=4))

    print("\nFinal Response:")
    print(result["final_response"])
