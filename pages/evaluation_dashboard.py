
import json
import streamlit as st

from pathlib import Path


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Agent Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_FILE = BASE_DIR / "evaluation_results.json"


# ==========================================
# 2. Authentication Check
# ==========================================

if not st.session_state.get("auth_user"):

    st.warning("Please log in to access the dashboard.")

    if st.button("Go to Login"):
        st.switch_page("app.py")

    st.stop()


# ==========================================
# 3. Dashboard Header
# ==========================================

st.title("📊 Agent Evaluation Dashboard")

st.caption(
    "Monitor your AI Customer Support Agent performance."
)

st.divider()


# ==========================================
# 4. Load Evaluation Results
# ==========================================

if not RESULTS_FILE.exists():

    st.warning(
        "No evaluation results found. "
        "Run evaluation.py first."
    )

    st.stop()

try:

    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    summary = report["summary"]
    results = report["results"]

except (json.JSONDecodeError, KeyError, TypeError) as error:

    st.error(f"Could not read evaluation results: {error}")
    st.stop()


# ==========================================
# 5. Evaluation Overview
# ==========================================

st.subheader("Evaluation Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Overall Success Rate",
    f"{summary['overall_success_rate']}%"
)

col2.metric(
    "Classification Accuracy",
    f"{summary['classification_accuracy']}%"
)

col3.metric(
    "Decision Accuracy",
    f"{summary['decision_accuracy']}%"
)

col4.metric(
    "Tool Selection Accuracy",
    f"{summary['tool_selection_accuracy']}%"
)


# ==========================================
# 6. Test Execution Statistics
# ==========================================

st.divider()

st.subheader("Test Execution Statistics")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Tests",
    summary["total_test_cases"]
)

col2.metric(
    "Passed",
    summary["passed"]
)

col3.metric(
    "Failed",
    summary["failed"]
)

col4.metric(
    "Errors",
    summary["errors"]
)


# ==========================================
# 7. Performance Metrics
# ==========================================

st.divider()

st.subheader("⏱️ Execution Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Total Execution Time",
    f"{summary['total_duration_seconds']} sec"
)

col2.metric(
    "Average Test Duration",
    f"{summary['average_duration_seconds']} sec"
)


# ==========================================
# 8. Accuracy Chart
# ==========================================

st.divider()

st.subheader("📈 Agent Accuracy")

accuracy_data = {
    "Metric": [
        "Classification",
        "Decision",
        "Tool Selection",
        "Overall Success"
    ],

    "Accuracy (%)": [
        summary["classification_accuracy"],
        summary["decision_accuracy"],
        summary["tool_selection_accuracy"],
        summary["overall_success_rate"]
    ]
}

st.bar_chart(
    accuracy_data,
    x="Metric",
    y="Accuracy (%)"
)


# ==========================================
# 9. Individual Test Results
# ==========================================

st.divider()

st.subheader("🧪 Individual Test Results")

if results:

    for index, result in enumerate(results, start=1):

        status = result.get("status", "unknown")

        if status == "passed":
            icon = "✅"
        elif status == "failed":
            icon = "❌"
        else:
            icon = "⚠️"

        with st.expander(
            f"{icon} Test {index}: {result.get('message', 'Unknown message')}"
        ):

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Expected Results**")

                st.write(
                    "Category:",
                    result.get("expected_category")
                )

                st.write(
                    "Action:",
                    result.get("expected_action")
                )

                st.write(
                    "Tool:",
                    result.get("expected_tool")
                )

            with col2:

                st.write("**Actual Results**")

                st.write(
                    "Category:",
                    result.get("actual_category")
                )

                st.write(
                    "Action:",
                    result.get("actual_action")
                )

                st.write(
                    "Tool:",
                    result.get("actual_tool")
                )

            st.write(
                "Execution Time:",
                f"{result.get('duration_seconds', 0)} seconds"
            )

            if result.get("error"):

                st.error(result["error"])

            if status == "failed":

                st.warning(
                    "This test did not match all expected results."
                )

            elif status == "passed":

                st.success("All expected results matched.")


# ==========================================
# 10. Evaluation Information
# ==========================================

st.divider()

st.subheader("📅 Evaluation Information")

st.write(
    "**Started at:**",
    report.get("evaluation_started_at", "Unknown")
)

st.write(
    "**Completed at:**",
    report.get("evaluation_completed_at", "Unknown")
)

st.caption(
    "Data source: evaluation_results.json"
)


# ==========================================
# 11. Refresh Dashboard
# ==========================================

if st.button("🔄 Refresh Dashboard"):

    st.rerun()
