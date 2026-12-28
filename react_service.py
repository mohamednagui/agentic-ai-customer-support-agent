import logging
from typing import Any, Callable

logger = logging.getLogger("customer_support_agent")

MAX_REACT_ITERATIONS = 3

ALLOWED_TOOLS = {
    "get_order_status",
    "get_customer_orders",
    "get_order_tracking",
    "request_order_cancellation",
    "request_refund",
}

SENSITIVE_TOOLS = {
    "request_order_cancellation",
    "request_refund",
}

STOP_ACTIONS = {
    "respond",
    "ask_user",
    "confirm_action",
}


def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""

    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump()

    if hasattr(value, "dict"):
        return value.dict()

    raise TypeError(
        "Decision must be a dictionary or Pydantic model."
    )


def run_react_loop(
    customer_message: str,
    context: dict,
    decide_action: Callable,
    execute_tool: Callable,
    validate_decision: Callable,
    max_iterations: int = MAX_REACT_ITERATIONS,
) -> dict:

    if not isinstance(customer_message, str) or not customer_message.strip():
        raise ValueError("Customer message cannot be empty.")

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    context = dict(context or {})
    observations = []

    logger.info("ReAct loop started.")

    for iteration in range(1, max_iterations + 1):

        # REASON
        try:
            decision = decide_action(
                customer_message=customer_message,
                context=context,
                observations=list(observations),
            )

            decision = validate_decision(
                decision,
                context=context,
            )

            decision = _to_dict(decision)

        except Exception as error:

            logger.exception("ReAct decision or validation failed.")

            return {
                "status": "error",
                "iterations": iteration,
                "decision": None,
                "observations": observations,
                "final_action": "respond",
                "error": str(error),
            }

        action = decision.get("action")
        tool_name = decision.get("tool_name")

        logger.info(
            "ReAct iteration=%s action=%s tool=%s context_order_id=%s",
            iteration,
            action,
            tool_name,
            context.get("order_id"),
        )

        # STOP ACTIONS
        if action in STOP_ACTIONS:

            if action == "confirm_action":

                if tool_name not in SENSITIVE_TOOLS:
                    return {
                        "status": "error",
                        "iterations": iteration,
                        "decision": decision,
                        "observations": observations,
                        "final_action": "respond",
                        "error": (
                            "Confirmation is only allowed "
                            "for sensitive actions."
                        ),
                    }

                decision["confirmation_required"] = True

            return {
                "status": "completed",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": action,
                "error": None,
            }

        if action != "call_tool":
            return {
                "status": "error",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": "respond",
                "error": f"Unsupported action: {action}",
            }

        # NEVER EXECUTE SENSITIVE TOOLS DIRECTLY
        if tool_name in SENSITIVE_TOOLS:

            decision["action"] = "confirm_action"
            decision["confirmation_required"] = True

            return {
                "status": "completed",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": "confirm_action",
                "error": None,
            }

        if tool_name not in ALLOWED_TOOLS:
            return {
                "status": "error",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": "respond",
                "error": f"Tool is not allowed: {tool_name}",
            }

        context_order_id = context.get("order_id")

        repeated_call = any(
            observation.get("success")
            and observation.get("tool_name") == tool_name
            and observation.get("context_order_id") == context_order_id
            for observation in observations
        )
        if repeated_call:
            return {
                "status": "repeated_tool_blocked",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": "respond",
                "error": f"Repeated tool call blocked: {tool_name}",
            }

        # ACT
        try:

            tool_result = execute_tool(
                tool_name=tool_name,
                decision=decision,
                context=context,
            )

            if (
                isinstance(tool_result, dict)
                and tool_result.get("success") is False
            ):
                observation = {
                    "iteration": iteration,
                    "tool_name": tool_name,
                    "context_order_id": context_order_id,
                    "success": False,
                    "result": tool_result,
                    "error": tool_result.get(
                        "message",
                        "Tool execution failed."
                    ),
                }
            else:
                observation = {
                    "iteration": iteration,
                    "tool_name": tool_name,
                    "context_order_id": context_order_id,
                    "success": True,
                    "result": tool_result,
                }

        except Exception as error:

            logger.exception(
                "ReAct tool execution failed: %s",
                tool_name,
            )

            observation = {
                "iteration": iteration,
                "tool_name": tool_name,
                "context_order_id": context_order_id,
                "success": False,
                "result": None,
                "error": str(error),
            }

        # OBSERVE
        observations.append(observation)

        context["react_observations"] = list(observations)

        logger.info(
            "ReAct observation recorded. Tool=%s Success=%s",
            tool_name,
            observation["success"],
        )

        if not observation["success"]:
            return {
                "status": "tool_failed",
                "iterations": iteration,
                "decision": decision,
                "observations": observations,
                "final_action": "respond",
                "error": observation.get("error"),
            }

    logger.warning(
        "ReAct maximum iterations reached: %s",
        max_iterations,
    )

    return {
        "status": "max_iterations_reached",
        "iterations": max_iterations,
        "decision": None,
        "observations": observations,
        "final_action": "respond",
        "error": None,
    }