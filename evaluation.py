
import json
import logging
import time

from pathlib import Path
from datetime import datetime, timezone

from main import (
    classify_customer_message,
    make_agent_decision,
    detect_greeting,
    extract_order_id,
    CustomerClassification
)


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_FILE = BASE_DIR / "evaluation_results.json"
LOG_FILE = BASE_DIR / "agent.log"


# ==========================================
# 2. Logging Configuration
# ==========================================

logger = logging.getLogger("agent_evaluation")
logger.setLevel(logging.INFO)

if not any(
    isinstance(handler, logging.FileHandler)
    and Path(handler.baseFilename) == LOG_FILE.resolve()
    for handler in logger.handlers
):
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8"
    )

    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
    )

    logger.addHandler(file_handler)


# ==========================================
# 3. Evaluation Dataset
# ==========================================

TEST_CASES = [
    {
        "message": "Hi",
        "expected_category": "other",
        "expected_action": "respond",
        "expected_tool": None
    },
    {
        "message": "What is the status of order 12345?",
        "expected_category": "order_status",
        "expected_action": "call_tool",
        "expected_tool": "get_order_status"
    },
    {
        "message": "Show me all my orders",
        "expected_category": "order_status",
        "expected_action": "call_tool",
        "expected_tool": "get_customer_orders"
    },
    {
        "message": "I want to cancel order 12345",
        "expected_category": "cancellation",
        "expected_action": "confirm_action",
        "expected_tool": None
    },
    {
        "message": "I want a refund for order 12345",
        "expected_category": "refund",
        "expected_action": "confirm_action",
        "expected_tool": None
    },
    {
        "message": "I want to cancel my order",
        "expected_category": "cancellation",
        "expected_action": "ask_user",
        "expected_tool": None
    },
    {
        "message": "My package arrived damaged",
        "expected_category": "complaint",
        "expected_action": "ask_user",
        "expected_tool": None
    }
]


# ==========================================
# 4. Apply Agent Rules
# ==========================================

def apply_agent_rules(message, classification, decision):

    greeting_type = detect_greeting(message)

    if greeting_type:
        return "respond", None

    category = classification.category
    order_id = extract_order_id(message)

    if category == "order_status":

        if order_id:
            return "call_tool", "get_order_status"

        return "call_tool", "get_customer_orders"

    if category in ("cancellation", "refund"):

        if not order_id:
            return "ask_user", None

        return "confirm_action", None

    if category == "other":
        return "respond", None

    if decision.action == "call_tool":

        allowed_tools = (
            "get_order_status",
            "get_customer_orders"
        )

        if decision.tool_name in allowed_tools:
            return "call_tool", decision.tool_name

        return "respond", None

    return decision.action, decision.tool_name


# ==========================================
# 5. Run Single Evaluation Case
# ==========================================

def evaluate_single_case(test_case):

    message = test_case["message"]

    started_at = time.perf_counter()

    try:

        # Classification

        if detect_greeting(message):

            classification = CustomerClassification(
                category="other",
                reason="Simple greeting detected.",
                missing_information=[]
            )

            decision = None

        else:

            classification = classify_customer_message(message)

            decision = make_agent_decision(
                message,
                classification
            )

        # Agent decision

        if decision is None:

            actual_action = "respond"
            actual_tool = None

        else:

            actual_action, actual_tool = apply_agent_rules(
                message,
                classification,
                decision
            )

        # Expected results

        expected_category = test_case["expected_category"]
        expected_action = test_case["expected_action"]
        expected_tool = test_case["expected_tool"]

        category_ok = (
            classification.category == expected_category
        )

        action_ok = (
            actual_action == expected_action
        )

        tool_ok = (
            actual_tool == expected_tool
        )

        overall_success = (
            category_ok
            and action_ok
            and tool_ok
        )

        duration = round(
            time.perf_counter() - started_at,
            4
        )

        return {
            "message": message,
            "status": "passed" if overall_success else "failed",

            "expected_category": expected_category,
            "actual_category": classification.category,
            "category_correct": category_ok,

            "expected_action": expected_action,
            "actual_action": actual_action,
            "action_correct": action_ok,

            "expected_tool": expected_tool,
            "actual_tool": actual_tool,
            "tool_correct": tool_ok,

            "duration_seconds": duration,
            "error": None
        }

    except Exception as error:

        duration = round(
            time.perf_counter() - started_at,
            4
        )

        logger.exception(
            "Evaluation case failed: %s",
            message
        )

        return {
            "message": message,
            "status": "error",

            "expected_category": test_case["expected_category"],
            "actual_category": None,
            "category_correct": False,

            "expected_action": test_case["expected_action"],
            "actual_action": None,
            "action_correct": False,

            "expected_tool": test_case["expected_tool"],
            "actual_tool": None,
            "tool_correct": False,

            "duration_seconds": duration,
            "error": str(error)
        }


# ==========================================
# 6. Calculate Evaluation Metrics
# ==========================================

def calculate_metrics(results):

    total = len(results)

    passed = sum(
        result["status"] == "passed"
        for result in results
    )

    failed = sum(
        result["status"] == "failed"
        for result in results
    )

    errors = sum(
        result["status"] == "error"
        for result in results
    )

    category_correct = sum(
        result["category_correct"]
        for result in results
    )

    action_correct = sum(
        result["action_correct"]
        for result in results
    )

    tool_correct = sum(
        result["tool_correct"]
        for result in results
    )

    total_duration = sum(
        result["duration_seconds"]
        for result in results
    )

    average_duration = (
        total_duration / total
        if total else 0
    )

    def percentage(value):
        return round(
            (value / total) * 100,
            2
        ) if total else 0

    return {
        "total_test_cases": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,

        "overall_success_rate": percentage(passed),
        "classification_accuracy": percentage(category_correct),
        "decision_accuracy": percentage(action_correct),
        "tool_selection_accuracy": percentage(tool_correct),

        "total_duration_seconds": round(total_duration, 4),
        "average_duration_seconds": round(average_duration, 4)
    }


# ==========================================
# 7. Save Evaluation Results
# ==========================================

def save_results(report):

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Evaluation completed | Success rate: %.2f%% | Passed: %s | Failed: %s | Errors: %s",
        report["summary"]["overall_success_rate"],
        report["summary"]["passed"],
        report["summary"]["failed"],
        report["summary"]["errors"]
    )


# ==========================================
# 8. Run Full Evaluation
# ==========================================

def run_evaluation():

    evaluation_started = time.perf_counter()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    results = []

    total = len(TEST_CASES)

    print("\n========================================")
    print(" CUSTOMER SUPPORT AGENT EVALUATION")
    print("========================================\n")

    logger.info(
        "Starting evaluation with %s test cases",
        total
    )

    for index, test_case in enumerate(TEST_CASES, start=1):

        print(
            f"Test {index}/{total}: {test_case['message']}"
        )

        result = evaluate_single_case(test_case)

        results.append(result)

        if result["status"] == "passed":
            status_label = "PASS"
        elif result["status"] == "failed":
            status_label = "FAIL"
        else:
            status_label = "ERROR"

        print(f"Result:   {status_label}")
        print(f"Category: {'PASS' if result['category_correct'] else 'FAIL'}")
        print(f"Action:   {'PASS' if result['action_correct'] else 'FAIL'}")
        print(f"Tool:     {'PASS' if result['tool_correct'] else 'FAIL'}")

        print(
            f"Duration: {result['duration_seconds']} seconds"
        )

        if result["error"]:
            print(f"Error: {result['error']}")

        print("----------------------------------------")

    total_duration = round(
        time.perf_counter() - evaluation_started,
        4
    )

    summary = calculate_metrics(results)

    summary["total_duration_seconds"] = total_duration

    report = {
        "evaluation_started_at": started_at,
        "evaluation_completed_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "summary": summary,
        "results": results
    }

    # Save report

    save_results(report)

    # Display summary

    print("\n========================================")
    print(" EVALUATION SUMMARY")
    print("========================================")

    print(f"Total test cases:          {summary['total_test_cases']}")
    print(f"Passed:                    {summary['passed']}")
    print(f"Failed:                    {summary['failed']}")
    print(f"Errors:                    {summary['errors']}")

    print("----------------------------------------")

    print(
        f"Overall success rate:      {summary['overall_success_rate']}%"
    )

    print(
        f"Classification accuracy:  {summary['classification_accuracy']}%"
    )

    print(
        f"Decision accuracy:        {summary['decision_accuracy']}%"
    )

    print(
        f"Tool selection accuracy:  {summary['tool_selection_accuracy']}%"
    )

    print("----------------------------------------")

    print(
        f"Total duration:            {summary['total_duration_seconds']} seconds"
    )

    print(
        f"Average case duration:    {summary['average_duration_seconds']} seconds"
    )

    print("========================================")

    print(f"\nResults saved to: {RESULTS_FILE.name}")
    print(f"Logs saved to: {LOG_FILE.name}")


# ==========================================
# 9. Entry Point
# ==========================================

if __name__ == "__main__":
    run_evaluation()
