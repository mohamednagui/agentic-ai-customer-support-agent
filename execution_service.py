
from datetime import datetime, timezone
from copy import deepcopy

from data_service import (
    get_order_status,
    get_customer_orders,
    get_order_tracking,
    request_order_cancellation,
    request_refund
)

from guardrails import (
    validate_tool_execution,
    extract_order_id
)


# ==========================================
# 1. Configuration
# ==========================================

READ_ONLY_TOOLS = {
    "get_order_status",
    "get_customer_orders",
    "get_order_tracking"
}

ACTION_TOOLS = {
    "request_order_cancellation",
    "request_refund"
}


def get_current_time():
    return datetime.now(timezone.utc).isoformat()


# ==========================================
# 2. Initialize Task State
# ==========================================

def initialize_execution_state(execution_plan):
    if not isinstance(execution_plan, dict):
        raise TypeError("Execution plan must be a dictionary.")

    steps = execution_plan.get("steps")

    if not isinstance(steps, list) or not steps:
        raise ValueError("Execution plan must contain steps.")

    task_steps = []

    for expected_number, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError("Invalid plan step.")

        if step.get("step_number") != expected_number:
            raise ValueError("Plan steps must be numbered in order.")

        task_steps.append({
            "step_number": expected_number,
            "description": step["description"],
            "tool_name": step["tool_name"],
            "requires_confirmation": bool(
                step["requires_confirmation"]
            ),
            "status": "pending",
            "result": None,
            "error": None,
            "started_at": None,
            "completed_at": None
        })

    return {
        "goal": execution_plan.get("goal", ""),
        "expected_outcome": execution_plan.get(
            "expected_outcome", ""
        ),
        "status": "pending",
        "steps": task_steps,
        "created_at": get_current_time(),
        "updated_at": get_current_time()
    }


# ==========================================
# 3. Update Step Status
# ==========================================

def update_step_status(
    task_state,
    step_number,
    status,
    result=None,
    error=None
):
    valid_statuses = {
        "pending",
        "running",
        "completed",
        "failed",
        "waiting_confirmation",
        "skipped"
    }

    if status not in valid_statuses:
        raise ValueError(f"Invalid task status: {status}")

    updated_state = deepcopy(task_state)

    target_step = next(
        (
            step for step in updated_state["steps"]
            if step["step_number"] == step_number
        ),
        None
    )

    if target_step is None:
        raise ValueError("Step number was not found.")

    target_step["status"] = status

    if status == "running":
        target_step["started_at"] = get_current_time()

    if status in {"completed", "failed", "skipped"}:
        target_step["completed_at"] = get_current_time()

    if result is not None:
        target_step["result"] = result

    if error is not None:
        target_step["error"] = str(error)

    updated_state["updated_at"] = get_current_time()

    statuses = [
        step["status"] for step in updated_state["steps"]
    ]

    if all(s in {"completed", "skipped"} for s in statuses):
        updated_state["status"] = "completed"
    elif "failed" in statuses:
        updated_state["status"] = "failed"
    elif "waiting_confirmation" in statuses:
        updated_state["status"] = "waiting_confirmation"
    elif "running" in statuses:
        updated_state["status"] = "running"
    else:
        updated_state["status"] = "pending"

    return updated_state


# ==========================================
# 4. Find Next Step
# ==========================================

def get_next_step(task_state):
    for step in task_state["steps"]:
        if step["status"] in {"completed", "skipped"}:
            continue

        if step["status"] == "pending":
            return deepcopy(step)

        return None

    return None


# ==========================================
# 5. Backend Tool Execution
# ==========================================

def execute_plan_tool(
    tool_name,
    customer_unique_id,
    order_id=None,
    confirmed=False
):
    if not customer_unique_id:
        raise ValueError("Customer identity is required.")

    if tool_name == "none":
        return {
            "success": True,
            "message": "No backend tool required."
        }

    if tool_name not in READ_ONLY_TOOLS | ACTION_TOOLS:
        raise ValueError("Unsupported tool in execution plan.")

    arguments = {}

    if tool_name != "get_customer_orders":
        if not order_id:
            raise ValueError("Order ID is required for this tool.")

        arguments["order_id"] = order_id

    validate_tool_execution(
        tool_name=tool_name,
        tool_arguments=arguments,
        confirmed=confirmed
    )

    if tool_name == "get_order_status":
        return get_order_status(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    if tool_name == "get_customer_orders":
        return get_customer_orders(
            customer_unique_id=customer_unique_id
        )

    if tool_name == "get_order_tracking":
        return get_order_tracking(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    if tool_name == "request_order_cancellation":
        return request_order_cancellation(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    if tool_name == "request_refund":
        return request_refund(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        )

    raise ValueError("Tool execution failed.")


# ==========================================
# 6. Execute Plan
# ==========================================

def execute_execution_plan(
    task_state,
    customer_unique_id,
    customer_message,
    order_id=None,
    confirmed=False
):
    """
    Executes the plan sequentially.

    Stops when:
    - A step fails.
    - A step requires customer confirmation.
    - A previous step is unfinished.

    Returns the updated task state.
    """

    if not customer_unique_id:
        raise ValueError("Customer identity is required.")

    updated_state = deepcopy(task_state)

    resolved_order_id = (
        order_id or extract_order_id(customer_message)
    )

    while True:
        step = get_next_step(updated_state)

        if step is None:
            break

        step_number = step["step_number"]
        tool_name = step["tool_name"]

        # ----------------------------------
        # Confirmation Gate
        # ----------------------------------

        if tool_name in ACTION_TOOLS:
            if not step["requires_confirmation"] or not confirmed:
                updated_state = update_step_status(
                    updated_state,
                    step_number,
                    "waiting_confirmation"
                )
                break

        # ----------------------------------
        # Start Step
        # ----------------------------------

        updated_state = update_step_status(
            updated_state,
            step_number,
            "running"
        )

        # ----------------------------------
        # Execute Tool
        # ----------------------------------

        try:
            result = execute_plan_tool(
                tool_name=tool_name,
                customer_unique_id=customer_unique_id,
                order_id=resolved_order_id,
                confirmed=confirmed
            )

            if (
                isinstance(result, dict)
                and result.get("success") is False
            ):
                updated_state = update_step_status(
                    updated_state,
                    step_number,
                    "failed",
                    result=result,
                    error=result.get("message", "Tool execution failed.")
                )
                break

            updated_state = update_step_status(
                updated_state,
                step_number,
                "completed",
                result=result
            )

        except Exception as error:
            updated_state = update_step_status(
                updated_state,
                step_number,
                "failed",
                error=str(error)
            )
            break

    return updated_state


# ==========================================
# 7. Resume After Confirmation
# ==========================================

def resume_execution_plan(
    task_state,
    customer_unique_id,
    customer_message,
    order_id=None
):
    """
    Resumes a plan only when the pending action
    is a confirmation-gated action.
    """

    waiting_steps = [
        step for step in task_state["steps"]
        if step["status"] == "waiting_confirmation"
    ]

    if not waiting_steps:
        raise ValueError("No step is waiting for confirmation.")

    for step in waiting_steps:
        if step["tool_name"] not in ACTION_TOOLS:
            raise PermissionError(
                "This step is not an approved action step."
            )

    updated_state = deepcopy(task_state)

    for step in waiting_steps:
        updated_state = update_step_status(
            updated_state,
            step["step_number"],
            "pending"
        )

    return execute_execution_plan(
        task_state=updated_state,
        customer_unique_id=customer_unique_id,
        customer_message=customer_message,
        order_id=order_id,
        confirmed=True
    )


# ==========================================
# 8. Task Summary
# ==========================================

def get_task_summary(task_state):
    steps = task_state["steps"]

    return {
        "goal": task_state["goal"],
        "status": task_state["status"],
        "total_steps": len(steps),
        "completed_steps": sum(
            1 for step in steps
            if step["status"] == "completed"
        ),
        "pending_steps": sum(
            1 for step in steps
            if step["status"] == "pending"
        ),
        "failed_steps": sum(
            1 for step in steps
            if step["status"] == "failed"
        ),
        "waiting_confirmation_steps": sum(
            1 for step in steps
            if step["status"] == "waiting_confirmation"
        ),
        "steps": [
            {
                "step_number": step["step_number"],
                "description": step["description"],
                "tool_name": step["tool_name"],
                "status": step["status"]
            }
            for step in steps
        ]
    }
