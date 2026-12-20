
import os
import logging
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field


# ==========================================
# 1. Logging
# ==========================================

logger = logging.getLogger("customer_support_agent")


# ==========================================
# 2. Planning Models
# ==========================================

class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(ge=1)
    description: str

    tool_name: Literal[
        "get_order_status",
        "get_customer_orders",
        "get_order_tracking",
        "request_order_cancellation",
        "request_refund",
        "none"
    ]

    requires_confirmation: bool


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str
    steps: list[PlanStep] = Field(min_length=1, max_length=6)
    expected_outcome: str


# ==========================================
# 3. Planning Configuration
# ==========================================

GEMINI_MODEL = "gemini-3.5-flash-lite"

PLANNING_PROMPT = """
You are the planning component of an AI customer support agent.

Your job is to convert the customer's request into a short,
ordered execution plan.

Available tools:
- get_order_status
- get_customer_orders
- get_order_tracking
- request_order_cancellation
- request_refund

Rules:

1. Break the customer's request into clear, logical steps.
2. Use only the available tools.
3. Use "none" when a step does not require a tool.
4. Never invent an order ID or customer information.
5. If no order ID is provided for an order-status request,
   use get_customer_orders.
6. Use get_order_tracking for shipping and delivery questions.
7. Cancellation and refund requests are sensitive actions.
8. Any cancellation or refund step MUST have
   requires_confirmation set to true.
9. Never treat a plan as permission to execute an action.
10. Keep the plan short and practical.
11. Do not create unnecessary steps.
12. Return valid structured output only.
"""


# ==========================================
# 4. Plan Validation
# ==========================================

def validate_execution_plan(plan):
    if not isinstance(plan, ExecutionPlan):
        raise TypeError("Invalid execution plan.")

    if not plan.steps:
        raise ValueError("The execution plan has no steps.")

    expected_numbers = list(range(1, len(plan.steps) + 1))
    actual_numbers = [
        step.step_number for step in plan.steps
    ]

    if actual_numbers != expected_numbers:
        raise ValueError("Plan steps must be numbered in order.")

    sensitive_tools = {
        "request_order_cancellation",
        "request_refund"
    }

    for step in plan.steps:
        if (
            step.tool_name in sensitive_tools
            and not step.requires_confirmation
        ):
            raise ValueError(
                "Cancellation and refund steps require confirmation."
            )

    return plan


# ==========================================
# 5. Create Execution Plan
# ==========================================

def create_execution_plan(
    customer_message,
    category,
    order_id=None
):
    if not customer_message or not customer_message.strip():
        raise ValueError("Customer message cannot be empty.")

    if not category:
        raise ValueError("Customer request category is required.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing!")

    client = genai.Client(api_key=api_key)

    planning_schema = types.Schema(
        type="OBJECT",
        properties={
            "goal": types.Schema(type="STRING"),
            "steps": types.Schema(
                type="ARRAY",
                items=types.Schema(
                    type="OBJECT",
                    properties={
                        "step_number": types.Schema(type="INTEGER"),
                        "description": types.Schema(type="STRING"),
                        "tool_name": types.Schema(
                            type="STRING",
                            enum=[
                                "get_order_status",
                                "get_customer_orders",
                                "get_order_tracking",
                                "request_order_cancellation",
                                "request_refund",
                                "none"
                            ]
                        ),
                        "requires_confirmation": types.Schema(
                            type="BOOLEAN"
                        )
                    },
                    required=[
                        "step_number",
                        "description",
                        "tool_name",
                        "requires_confirmation"
                    ]
                )
            ),
            "expected_outcome": types.Schema(type="STRING")
        },
        required=[
            "goal",
            "steps",
            "expected_outcome"
        ]
    )

    prompt = f"""
Customer message:
{customer_message}

Customer request category:
{category}

Available order ID:
{order_id or "Not provided"}

Create an execution plan for this request.
"""

    logger.info("Creating execution plan.")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=PLANNING_PROMPT,
            response_mime_type="application/json",
            response_schema=planning_schema
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty execution plan.")

    plan = ExecutionPlan.model_validate_json(response.text)

    plan = validate_execution_plan(plan)

    logger.info(
        "Execution plan created successfully. Steps=%s",
        len(plan.steps)
    )

    return plan.model_dump()
