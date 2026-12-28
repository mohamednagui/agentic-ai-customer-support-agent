
from datetime import datetime, timezone
from copy import deepcopy

from data_service import (
    get_order_status,
    get_customer_orders,
    get_order_tracking,
    request_order_cancellation,
    request_refund
)

from tool_result import normalize_tool_result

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


def is_valid_execution_state(task_state):
    """Check persisted task-state structure before workflow code consumes it."""
    allowed_task_statuses = {
        "pending",
        "running",
        "waiting_confirmation",
        "completed",
        "failed",
    }
    allowed_step_statuses = allowed_task_statuses | {"skipped"}
    allowed_tools = READ_ONLY_TOOLS | ACTION_TOOLS | {"none", None}

    if not isinstance(task_state, dict):
        return False
    if task_state.get("status") not in allowed_task_statuses:
        return False

    steps = task_state.get("steps")
    if not isinstance(steps, list) or not steps:
        return False

    for expected_number, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            return False
        if step.get("step_number") != expected_number:
            return False
        if step.get("status") not in allowed_step_statuses:
            return False
        if step.get("tool_name") not in allowed_tools:
            return False
        if not isinstance(step.get("requires_confirmation"), bool):
            return False
        if (
            step.get("tool_name") in ACTION_TOOLS
            and not step["requires_confirmation"]
        ):
            return False

    return True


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
def find_plan_step(task_state, tool_name, allowed_statuses=None):
    if not task_state:
        return None

    if allowed_statuses is None:
        allowed_statuses = ["pending", "waiting_confirmation"]

    for step in task_state.get("steps", []):
        if (
            step.get("tool_name") == tool_name
            and step.get("status") in allowed_statuses
        ):
            return step.get("step_number")

    return None


def record_plan_tool_result(task_state, tool_name, result=None, error=None):
    if not task_state:
        return task_state

    step_number = find_plan_step(
        task_state,
        tool_name,
        ["pending", "waiting_confirmation", "running"],
    )
    if step_number is None:
        return task_state

    if (
        error is None
        and isinstance(result, dict)
        and result.get("success") is False
    ):
        error = (
            result.get("error")
            or result.get("message")
            or "Tool execution failed."
        )

    try:
        step = next(
            item for item in task_state["steps"]
            if item["step_number"] == step_number
        )
        if step["status"] != "running":
            task_state = update_step_status(
                task_state,
                step_number,
                "running",
            )

        if error is not None:
            return update_step_status(
                task_state,
                step_number,
                "failed",
                result=result,
                error=str(error),
            )

        return update_step_status(
            task_state,
            step_number,
            "completed",
            result=result,
        )
    except Exception:
        logger.exception("Could not update plan step.")
        return task_state


def apply_react_observations(task_state, observations):
    if not task_state or not isinstance(observations, list):
        return task_state

    for observation in observations:
        if not isinstance(observation, dict):
            continue

        task_state = record_plan_tool_result(
            task_state,
            observation.get("tool_name"),
            result=observation.get("result"),
            error=(
                None
                if observation.get("success")
                else observation.get("error") or "Tool execution failed."
            ),
        )

    return task_state


def finalize_plan_from_react(task_state, react_result):
    if (
        not task_state
        or not isinstance(react_result, dict)
        or react_result.get("status") != "completed"
        or react_result.get("final_action") != "respond"
        or task_state.get("status") in {"failed", "waiting_confirmation"}
    ):
        return task_state

    pending_steps = [
        step["step_number"]
        for step in task_state.get("steps", [])
        if step.get("status") == "pending"
    ]

    for step_number in pending_steps:
        task_state = update_step_status(
            task_state,
            step_number,
            "skipped",
        )

    return task_state

def pause_plan_for_confirmation(task_state, tool_name):
    step_number = find_plan_step(
        task_state,
        tool_name,
        ["pending"],
    )
    if step_number is None:
        return task_state

    try:
        return update_step_status(
            task_state,
            step_number,
            "waiting_confirmation",
        )
    except Exception:
        logger.exception("Could not pause plan step.")
        return task_state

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
        return normalize_tool_result({
            "success": True,
            "message": "No backend tool required."
        })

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
        return normalize_tool_result(get_order_status(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        ))

    if tool_name == "get_customer_orders":
        return normalize_tool_result(get_customer_orders(
            customer_unique_id=customer_unique_id
        ))

    if tool_name == "get_order_tracking":
        return normalize_tool_result(get_order_tracking(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        ))

    if tool_name == "request_order_cancellation":
        return normalize_tool_result(request_order_cancellation(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        ))

    if tool_name == "request_refund":
        return normalize_tool_result(request_refund(
            order_id=order_id,
            customer_unique_id=customer_unique_id
        ))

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

        try:
            result = execute_plan_tool(
                tool_name=tool_name,
                customer_unique_id=customer_unique_id,
                order_id=resolved_order_id,
                confirmed=confirmed,
            )
            updated_state = record_plan_tool_result(
                updated_state,
                tool_name,
                result=result,
            )

            if isinstance(result, dict) and result.get("success") is False:
                break

        except Exception as error:
            updated_state = record_plan_tool_result(
                updated_state,
                tool_name,
                error=str(error),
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
        "skipped_steps": sum(
            1 for step in steps
            if step["status"] == "skipped"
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
