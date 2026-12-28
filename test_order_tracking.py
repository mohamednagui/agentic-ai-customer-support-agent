import unittest
import logging
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import data_service
import execution_service
import memory_service
from guardrails import validate_agent_decision
from react_service import run_react_loop
from tool_result import normalize_tool_result

support_logger = logging.getLogger("customer_support_agent")
support_logger.addHandler(logging.NullHandler())
import main


class GuardrailOrderTrackingTests(unittest.TestCase):
    def make_decision(self):
        return SimpleNamespace(
            action="ask_user",
            reason="test decision",
            required_information=[],
            tool_name=None,
            confirmation_required=False,
        )

    def make_classification(self):
        return SimpleNamespace(category="order_status")

    def test_tracking_without_order_id_starts_with_customer_lookup(self):
        decision = validate_agent_decision(
            "Where is my package? I want to track my order.",
            self.make_classification(),
            self.make_decision(),
        )

        self.assertEqual(decision.action, "call_tool")
        self.assertEqual(decision.tool_name, "get_customer_orders")

    def test_tracking_with_order_id_uses_tracking_tool(self):
        order_id = "a" * 32
        decision = validate_agent_decision(
            f"Track order {order_id}",
            self.make_classification(),
            self.make_decision(),
        )

        self.assertEqual(decision.tool_name, "get_order_tracking")

    def test_status_without_order_id_uses_customer_lookup(self):
        decision = validate_agent_decision(
            "What is the status of my order?",
            self.make_classification(),
            self.make_decision(),
        )

        self.assertEqual(decision.tool_name, "get_customer_orders")


class OrderDataServiceTests(unittest.TestCase):
    def setUp(self):
        self.customer_a_order_1 = "a" * 32
        self.customer_a_order_2 = "b" * 32
        self.customer_b_order = "c" * 32
        self.customer_a = "customer-a"
        self.customer_b = "customer-b"

        self.orders = pd.DataFrame([
            {
                "order_id": self.customer_a_order_1,
                "customer_unique_id": self.customer_a,
                "order_status": "shipped",
                "order_purchase_timestamp": "2018-01-01 10:00:00",
                "order_approved_at": "2018-01-01 11:00:00",
                "order_delivered_carrier_date": "2018-01-02 10:00:00",
                "order_delivered_customer_date": None,
                "order_estimated_delivery_date": "2018-01-10 00:00:00",
            },
            {
                "order_id": self.customer_a_order_2,
                "customer_unique_id": self.customer_a,
                "order_status": "delivered",
                "order_purchase_timestamp": "2018-02-01 10:00:00",
                "order_approved_at": "2018-02-01 11:00:00",
                "order_delivered_carrier_date": "2018-02-02 10:00:00",
                "order_delivered_customer_date": "2018-02-05 10:00:00",
                "order_estimated_delivery_date": "2018-02-10 00:00:00",
            },
            {
                "order_id": self.customer_b_order,
                "customer_unique_id": self.customer_b,
                "order_status": "processing",
                "order_purchase_timestamp": "2018-03-01 10:00:00",
                "order_approved_at": None,
                "order_delivered_carrier_date": None,
                "order_delivered_customer_date": None,
                "order_estimated_delivery_date": None,
            },
        ])
        self.data_patch = patch.object(data_service, "data", self.orders)
        self.data_patch.start()
        self.addCleanup(self.data_patch.stop)

    def test_customer_with_one_order_gets_one_result(self):
        result = data_service.get_customer_orders(self.customer_b)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["order_id"], self.customer_b_order)

    def test_customer_with_multiple_orders_gets_all_results(self):
        result = data_service.get_customer_orders(self.customer_a)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            {order["order_id"] for order in result},
            {self.customer_a_order_1, self.customer_a_order_2},
        )

    def test_customer_with_no_orders_gets_empty_list(self):
        self.assertEqual(data_service.get_customer_orders("unknown"), [])

    def test_invalid_order_id_returns_not_found(self):
        result = data_service.get_order_tracking("f" * 32, self.customer_a)

        self.assertFalse(result["success"])
        self.assertEqual(result["message"], "Order not found.")

    def test_order_owned_by_another_customer_is_rejected(self):
        result = data_service.get_order_tracking(
            self.customer_b_order,
            self.customer_a,
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["message"],
            "Order not found for this customer.",
        )

    def test_tracking_returns_historical_milestones(self):
        result = data_service.get_order_tracking(
            self.customer_a_order_1,
            self.customer_a,
        )

        self.assertTrue(result["success"])
        self.assertEqual(len(result["tracking_steps"]), 4)
        self.assertEqual(result["status"], "shipped")
        self.assertFalse(result["tracking_steps"][-1]["completed"])


class ReactToolResultTests(unittest.TestCase):
    def test_failure_result_is_observed_as_tool_failure(self):
        result = run_react_loop(
            customer_message="Check my order",
            context={},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "get_order_tracking",
            },
            execute_tool=lambda **_: {
                "success": False,
                "message": "Order not found.",
            },
            validate_decision=lambda decision, **_: decision,
            max_iterations=1,
        )

        self.assertEqual(result["status"], "tool_failed")
        self.assertFalse(result["observations"][0]["success"])
        self.assertEqual(result["error"], "Order not found.")

    def test_sensitive_tool_is_not_executed_before_confirmation(self):
        execute_tool = unittest.mock.Mock(return_value={"success": True})
        result = run_react_loop(
            customer_message="Cancel my order",
            context={},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "request_order_cancellation",
            },
            execute_tool=execute_tool,
            validate_decision=lambda decision, **_: decision,
        )

        self.assertEqual(result["final_action"], "confirm_action")
        execute_tool.assert_not_called()



class ReactConsistentResultTests(unittest.TestCase):
    required_fields = {
        "status",
        "iterations",
        "decision",
        "observations",
        "final_action",
        "error",
    }

    def assert_result_contract(self, result):
        self.assertTrue(self.required_fields.issubset(result))

    def test_decision_callback_exception_returns_consistent_error(self):
        def fail_decision(**_):
            raise RuntimeError("decision failed")

        result = run_react_loop(
            customer_message="Check my order",
            context={},
            decide_action=fail_decision,
            execute_tool=lambda **_: None,
            validate_decision=lambda decision, **_: decision,
        )

        self.assert_result_contract(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["final_action"], "respond")
        self.assertEqual(result["error"], "decision failed")

    def test_unsupported_action_returns_consistent_error(self):
        result = run_react_loop(
            customer_message="Check my order",
            context={},
            decide_action=lambda **_: {"action": "unsupported"},
            execute_tool=lambda **_: None,
            validate_decision=lambda decision, **_: decision,
        )

        self.assert_result_contract(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["final_action"], "respond")

    def test_disallowed_tool_returns_consistent_error(self):
        result = run_react_loop(
            customer_message="Check my order",
            context={},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "unknown_tool",
            },
            execute_tool=lambda **_: None,
            validate_decision=lambda decision, **_: decision,
        )

        self.assert_result_contract(result)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["final_action"], "respond")

    def test_iteration_limit_returns_consistent_result(self):
        result = run_react_loop(
            customer_message="Check my order",
            context={},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "get_customer_orders",
            },
            execute_tool=lambda **_: [],
            validate_decision=lambda decision, **_: decision,
            max_iterations=1,
        )

        self.assert_result_contract(result)
        self.assertEqual(result["status"], "max_iterations_reached")
        self.assertEqual(result["final_action"], "respond")
        self.assertIsNone(result["error"])


    def test_successful_duplicate_tool_call_is_blocked(self):
        calls = []

        def execute(**_):
            calls.append("get_customer_orders")
            return []

        result = run_react_loop(
            customer_message="Check my orders",
            context={},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "get_customer_orders",
            },
            execute_tool=execute,
            validate_decision=lambda decision, **_: decision,
            max_iterations=3,
        )

        self.assertEqual(result["status"], "repeated_tool_blocked")
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result["observations"]), 1)
        self.assertEqual(result["final_action"], "respond")

    def test_same_tool_is_allowed_for_a_different_order(self):
        calls = []

        def execute(context, **_):
            calls.append(context["order_id"])
            if len(calls) == 1:
                context["order_id"] = "b" * 32
            return {"success": True, "message": "Order checked."}

        result = run_react_loop(
            customer_message="Check both orders",
            context={"order_id": "a" * 32},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "get_order_status",
            },
            execute_tool=execute,
            validate_decision=lambda decision, **_: decision,
            max_iterations=2,
        )

        self.assertEqual(calls, ["a" * 32, "b" * 32])
        self.assertEqual(result["status"], "max_iterations_reached")

    def test_execute_exception_returns_consistent_failure_observation(self):
        def fail_tool(**_):
            raise RuntimeError("backend unavailable")

        result = run_react_loop(
            customer_message="Check my order",
            context={"order_id": "a" * 32},
            decide_action=lambda **_: {
                "action": "call_tool",
                "tool_name": "get_order_tracking",
            },
            execute_tool=fail_tool,
            validate_decision=lambda decision, **_: decision,
        )

        self.assertEqual(result["status"], "tool_failed")
        observation = result["observations"][0]
        self.assertFalse(observation["success"])
        self.assertEqual(observation["context_order_id"], "a" * 32)
        self.assertIsNone(observation["result"])
        self.assertEqual(result["error"], "backend unavailable")
class ToolResultContractTests(unittest.TestCase):
    def test_order_list_is_wrapped_in_shared_contract(self):
        orders = [{"order_id": "a" * 32}]

        result = normalize_tool_result(orders)

        self.assertEqual(
            result,
            {
                "success": True,
                "data": orders,
                "message": "Found 1 customer order(s).",
                "error": None,
            },
        )

    def test_successful_tool_dictionary_moves_payload_under_data(self):
        result = normalize_tool_result({
            "success": True,
            "order_id": "a" * 32,
            "status": "shipped",
            "message": "Order found.",
        })

        self.assertEqual(result["data"]["status"], "shipped")
        self.assertEqual(result["message"], "Order found.")
        self.assertIsNone(result["error"])

    def test_failure_tool_dictionary_preserves_error_message(self):
        result = normalize_tool_result({
            "success": False,
            "message": "Order not found.",
        })

        self.assertFalse(result["success"])
        self.assertIsNone(result["data"])
        self.assertEqual(result["error"], "Order not found.")

    def test_invalid_result_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_tool_result({"message": "missing success"})

        with self.assertRaises(TypeError):
            normalize_tool_result(None)

class ExecutionToolResultContractTests(unittest.TestCase):
    def test_execution_service_normalizes_successful_tool_results(self):
        with patch.object(
            execution_service,
            "get_order_tracking",
            return_value={
                "success": True,
                "order_id": "a" * 32,
                "status": "shipped",
                "message": "Tracking found.",
            },
        ):
            result = execution_service.execute_plan_tool(
                tool_name="get_order_tracking",
                customer_unique_id="customer-a",
                order_id="a" * 32,
            )

        self.assertEqual(
            set(result),
            {"success", "data", "message", "error"},
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["status"], "shipped")

    def test_execution_service_preserves_tool_failure_contract(self):
        with patch.object(
            execution_service,
            "get_order_tracking",
            return_value={
                "success": False,
                "message": "Order not found.",
            },
        ):
            result = execution_service.execute_plan_tool(
                tool_name="get_order_tracking",
                customer_unique_id="customer-a",
                order_id="a" * 32,
            )

        self.assertFalse(result["success"])
        self.assertIsNone(result["data"])
        self.assertEqual(result["error"], "Order not found.")


class ExecutionPlanStateTests(unittest.TestCase):
    def make_state(self, tool_name="get_order_tracking", confirmation=False):
        return execution_service.initialize_execution_state({
            "goal": "Check order information",
            "expected_outcome": "Return the order result",
            "steps": [
                {
                    "step_number": 1,
                    "description": "Run the selected tool",
                    "tool_name": tool_name,
                    "requires_confirmation": confirmation,
                }
            ],
        })

    def test_successful_react_result_completes_matching_plan_step(self):
        state = self.make_state()
        result = normalize_tool_result({
            "success": True,
            "order_id": "a" * 32,
            "status": "shipped",
            "message": "Tracking found.",
        })

        updated = main.record_plan_tool_result(
            state,
            "get_order_tracking",
            result,
        )

        self.assertEqual(updated["steps"][0]["status"], "completed")
        self.assertEqual(updated["status"], "completed")
        self.assertEqual(updated["steps"][0]["result"], result)

    def test_explicit_and_contract_failures_mark_plan_step_failed(self):
        state = self.make_state(tool_name="request_refund", confirmation=True)
        failure = normalize_tool_result({
            "success": False,
            "message": "Refund is not available for this order.",
        })

        updated = main.record_plan_tool_result(
            state,
            "request_refund",
            failure,
        )

        self.assertEqual(updated["steps"][0]["status"], "failed")
        self.assertEqual(
            updated["steps"][0]["error"],
            "Refund is not available for this order.",
        )
        self.assertEqual(updated["status"], "failed")

    def test_confirmation_wait_then_success_completes_plan_step(self):
        state = self.make_state(tool_name="request_refund", confirmation=True)
        waiting = main.pause_plan_for_confirmation(state, "request_refund")

        self.assertEqual(waiting["steps"][0]["status"], "waiting_confirmation")
        self.assertEqual(waiting["status"], "waiting_confirmation")

        completed = main.record_plan_tool_result(
            waiting,
            "request_refund",
            normalize_tool_result({
                "success": True,
                "action_status": "requested",
                "message": "Refund request recorded.",
            }),
        )

        self.assertEqual(completed["steps"][0]["status"], "completed")
        self.assertEqual(completed["status"], "completed")

    def test_resume_requires_a_waiting_confirmation_step(self):
        state = self.make_state(tool_name="request_refund", confirmation=True)
        waiting = main.pause_plan_for_confirmation(state, "request_refund")
        with patch.object(
            execution_service,
            "execute_execution_plan",
            return_value={"status": "completed"},
        ) as execute:
            resumed = execution_service.resume_execution_plan(
                waiting,
                customer_unique_id="customer-a",
                customer_message="Yes",
                order_id="a" * 32,
            )

        execute.assert_called_once()
        self.assertTrue(execute.call_args.kwargs["confirmed"])
        self.assertEqual(resumed["status"], "completed")

        with self.assertRaisesRegex(ValueError, "No step is waiting"):
            execution_service.resume_execution_plan(
                self.make_state(tool_name="request_refund", confirmation=True),
                customer_unique_id="customer-a",
                customer_message="Yes",
                order_id="a" * 32,
            )

    def test_multistep_plan_completes_steps_in_order(self):
        state = main.create_task_state({
            "goal": "Lookup and track an order",
            "expected_outcome": "Tracking result returned",
            "steps": [
                {
                    "step_number": 1,
                    "description": "List customer orders",
                    "tool_name": "get_customer_orders",
                    "requires_confirmation": False,
                },
                {
                    "step_number": 2,
                    "description": "Retrieve tracking",
                    "tool_name": "get_order_tracking",
                    "requires_confirmation": False,
                },
            ],
        })
        success = normalize_tool_result({
            "success": True,
            "message": "Done.",
        })

        with patch.object(
            execution_service,
            "execute_plan_tool",
            return_value=success,
        ) as execute_tool:
            updated = execution_service.execute_execution_plan(
                state,
                customer_unique_id="customer-a",
                customer_message="Track my order",
                order_id="a" * 32,
            )

        self.assertEqual(execute_tool.call_count, 2)
        self.assertEqual(
            [step["status"] for step in updated["steps"]],
            ["completed", "completed"],
        )
        self.assertEqual(updated["status"], "completed")

    def test_multistep_plan_stops_after_first_failed_step(self):
        state = main.create_task_state({
            "goal": "Lookup and track an order",
            "expected_outcome": "Tracking result returned",
            "steps": [
                {
                    "step_number": 1,
                    "description": "List customer orders",
                    "tool_name": "get_customer_orders",
                    "requires_confirmation": False,
                },
                {
                    "step_number": 2,
                    "description": "Retrieve tracking",
                    "tool_name": "get_order_tracking",
                    "requires_confirmation": False,
                },
            ],
        })
        failure = normalize_tool_result({
            "success": False,
            "message": "Order lookup failed.",
        })

        with patch.object(
            execution_service,
            "execute_plan_tool",
            return_value=failure,
        ) as execute_tool:
            updated = execution_service.execute_execution_plan(
                state,
                customer_unique_id="customer-a",
                customer_message="Track my order",
                order_id="a" * 32,
            )

        execute_tool.assert_called_once()
        self.assertEqual(
            [step["status"] for step in updated["steps"]],
            ["failed", "pending"],
        )
        self.assertEqual(updated["status"], "failed")

    def test_execution_plan_waits_then_resumes_after_confirmation(self):
        state = self.make_state(tool_name="request_refund", confirmation=True)
        waiting = execution_service.execute_execution_plan(
            state,
            customer_unique_id="customer-a",
            customer_message="Refund my order",
            order_id="a" * 32,
            confirmed=False,
        )

        self.assertEqual(waiting["status"], "waiting_confirmation")
        self.assertEqual(waiting["steps"][0]["status"], "waiting_confirmation")

        success = normalize_tool_result({
            "success": True,
            "action_status": "requested",
            "message": "Refund request recorded.",
        })
        with patch.object(
            execution_service,
            "execute_plan_tool",
            return_value=success,
        ) as execute_tool:
            resumed = execution_service.resume_execution_plan(
                waiting,
                customer_unique_id="customer-a",
                customer_message="Yes",
                order_id="a" * 32,
            )

        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["steps"][0]["status"], "completed")
        self.assertTrue(execute_tool.call_args.kwargs["confirmed"])

    def test_terminal_react_response_skips_remaining_plan_steps(self):
        state = main.create_task_state({
            "goal": "Find and track orders",
            "expected_outcome": "Return available tracking",
            "steps": [
                {
                    "step_number": 1,
                    "description": "Look up orders",
                    "tool_name": "get_customer_orders",
                    "requires_confirmation": False,
                },
                {
                    "step_number": 2,
                    "description": "Track selected order",
                    "tool_name": "get_order_tracking",
                    "requires_confirmation": False,
                },
            ],
        })
        completed_lookup = main.record_plan_tool_result(
            state,
            "get_customer_orders",
            normalize_tool_result([]),
        )

        finalized = execution_service.finalize_plan_from_react(
            completed_lookup,
            {"status": "completed", "final_action": "respond"},
        )

        self.assertEqual(
            [step["status"] for step in finalized["steps"]],
            ["completed", "skipped"],
        )
        summary = execution_service.get_task_summary(finalized)
        self.assertEqual(summary["skipped_steps"], 1)
        self.assertEqual(finalized["status"], "completed")

    def test_ask_user_keeps_unfinished_plan_steps_pending(self):
        state = self.make_state()
        finalized = execution_service.finalize_plan_from_react(
            state,
            {"status": "completed", "final_action": "ask_user"},
        )

        self.assertEqual(finalized["steps"][0]["status"], "pending")
        self.assertEqual(finalized["status"], "pending")
class TrackingOrchestrationTests(unittest.TestCase):
    customer_id = "customer-a"

    def setUp(self):
        self.classification = main.CustomerClassification(
            category="order_status",
            reason="Customer requested tracking.",
            missing_information=[],
        )
        self.initial_decision = main.AgentDecision(
            action="call_tool",
            reason="Look up the account orders first.",
            required_information=[],
            tool_name="get_customer_orders",
            confirmation_required=False,
        )

    def run_tracking(self):
        return main.run_customer_react(
            customer_message="Where is my package? I want to track my order.",
            classification=self.classification,
            customer_unique_id=self.customer_id,
            initial_decision=self.initial_decision,
        )[0]

    def test_one_order_is_selected_and_tracked_once(self):
        order_id = "a" * 32
        with patch.object(
            main,
            "get_customer_orders",
            return_value=[{"order_id": order_id}],
        ), patch.object(
            main,
            "get_order_tracking",
            return_value={
                "success": True,
                "order_id": order_id,
                "status": "shipped",
                "message": "Tracking found.",
            },
        ) as tracking:
            result = self.run_tracking()

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["final_action"], "respond")
        self.assertEqual(
            [item["tool_name"] for item in result["observations"]],
            ["get_customer_orders", "get_order_tracking"],
        )
        tracking.assert_called_once_with(
            order_id=order_id,
            customer_unique_id=self.customer_id,
        )

    def test_multiple_orders_prompt_for_selection_without_tracking(self):
        orders = [
            {"order_id": "a" * 32},
            {"order_id": "b" * 32},
        ]
        with patch.object(main, "get_customer_orders", return_value=orders), patch.object(
            main, "get_order_tracking"
        ) as tracking:
            result = self.run_tracking()

        self.assertEqual(result["final_action"], "ask_user")
        self.assertEqual(
            [item["tool_name"] for item in result["observations"]],
            ["get_customer_orders"],
        )
        tracking.assert_not_called()

    def test_no_orders_responds_without_tracking(self):
        with patch.object(main, "get_customer_orders", return_value=[]), patch.object(
            main, "get_order_tracking"
        ) as tracking:
            result = self.run_tracking()

        self.assertEqual(result["final_action"], "respond")
        self.assertEqual(
            [item["tool_name"] for item in result["observations"]],
            ["get_customer_orders"],
        )
        tracking.assert_not_called()



    def test_react_observations_complete_matching_plan_steps(self):
        order_id = "a" * 32
        state = main.create_task_state({
            "goal": "Track the customer order",
            "expected_outcome": "Return tracking milestones",
            "steps": [
                {
                    "step_number": 1,
                    "description": "Find customer orders",
                    "tool_name": "get_customer_orders",
                    "requires_confirmation": False,
                },
                {
                    "step_number": 2,
                    "description": "Get tracking details",
                    "tool_name": "get_order_tracking",
                    "requires_confirmation": False,
                },
            ],
        })
        classification = main.CustomerClassification(
            category="order_status",
            reason="Track the package.",
            missing_information=[],
        )
        decision = main.AgentDecision(
            action="call_tool",
            reason="Start with customer order lookup.",
            required_information=[],
            tool_name="get_customer_orders",
            confirmation_required=False,
        )

        with patch.object(
            main,
            "get_customer_orders",
            return_value=[{"order_id": order_id}],
        ), patch.object(
            main,
            "get_order_tracking",
            return_value={
                "success": True,
                "order_id": order_id,
                "status": "shipped",
                "message": "Tracking found.",
            },
        ):
            react_result, updated_state = main.run_customer_react(
                customer_message="Where is my package? Track my order.",
                classification=classification,
                customer_unique_id="customer-a",
                execution_state=state,
                initial_decision=decision,
            )

        self.assertEqual(react_result["status"], "completed")
        self.assertEqual(
            [step["status"] for step in updated_state["steps"]],
            ["completed", "completed"],
        )
        self.assertEqual(updated_state["status"], "completed")

    def test_failed_react_observation_marks_plan_step_failed(self):
        order_id = "a" * 32
        state = main.create_task_state({
            "goal": "Track the customer order",
            "expected_outcome": "Return tracking milestones",
            "steps": [{
                "step_number": 1,
                "description": "Get tracking details",
                "tool_name": "get_order_tracking",
                "requires_confirmation": False,
            }],
        })
        classification = main.CustomerClassification(
            category="order_status",
            reason="Track a selected order.",
            missing_information=[],
        )
        decision = main.AgentDecision(
            action="call_tool",
            reason="Track the selected order.",
            required_information=[],
            tool_name="get_order_tracking",
            confirmation_required=False,
        )

        with patch.object(
            main,
            "get_order_tracking",
            return_value={
                "success": False,
                "message": "Order not found for this customer.",
            },
        ):
            react_result, updated_state = main.run_customer_react(
                customer_message=f"Track order {order_id}",
                classification=classification,
                customer_unique_id="customer-a",
                contextual_order_id=order_id,
                execution_state=state,
                initial_decision=decision,
            )

        self.assertEqual(react_result["status"], "tool_failed")
        self.assertEqual(updated_state["steps"][0]["status"], "failed")
        self.assertEqual(
            updated_state["steps"][0]["error"],
            "Order not found for this customer.",
        )
class LazyProviderInitializationTests(unittest.TestCase):
    def test_provider_clients_are_not_created_during_module_import(self):
        self.assertIsNone(main.client)
        self.assertIsNone(main.groq_client)
    def test_missing_gemini_key_fails_only_when_provider_is_requested(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY is missing"):
                main.get_gemini_client()

    def test_missing_groq_key_fails_only_when_provider_is_requested(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY is missing"):
                main.get_groq_client()
class CustomerRequestPersistenceIntegrationTests(unittest.TestCase):
    def test_confirmation_lifecycle_persists_and_resumes_without_repeating_tools(self):
        customer_id = "customer-a"
        order_id = "a" * 32
        classification = main.CustomerClassification(
            category="cancellation",
            reason="Customer requested cancellation.",
            missing_information=[],
        )
        execution_plan = {
            "goal": "Verify and cancel the requested order",
            "expected_outcome": "Cancellation request recorded after confirmation",
            "steps": [
                {
                    "step_number": 1,
                    "description": "Check the order before cancellation",
                    "tool_name": "get_order_status",
                    "requires_confirmation": False,
                },
                {
                    "step_number": 2,
                    "description": "Request order cancellation",
                    "tool_name": "request_order_cancellation",
                    "requires_confirmation": True,
                },
            ],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "agent_memory_test.db"
            with patch.object(memory_service, "DB_PATH", database_path):
                conversation_id = memory_service.create_chat_conversation(
                    customer_id,
                    "Cancellation request",
                )
                customer_memory = {
                    "orders": [],
                    "current_order_id": None,
                }

                with patch.object(
                    main,
                    "retrieve_knowledge_context",
                    return_value=None,
                ), patch.object(
                    main,
                    "classify_customer_message",
                    return_value=classification,
                ), patch.object(
                    main,
                    "create_execution_plan",
                    return_value=execution_plan,
                ) as create_plan, patch.object(
                    main,
                    "make_agent_decision",
                    return_value=main.AgentDecision(
                        action="confirm_action",
                        reason="Cancellation requires confirmation.",
                        required_information=[],
                        tool_name="request_order_cancellation",
                        confirmation_required=True,
                    ),
                ), patch.object(
                    execution_service,
                    "execute_plan_tool",
                    return_value=normalize_tool_result({
                        "success": True,
                        "order_id": order_id,
                        "status": "processing",
                        "message": "Order status retrieved.",
                    }),
                ) as execute_plan_tool, patch.object(
                    main,
                    "request_order_cancellation",
                    return_value={
                        "success": True,
                        "action_status": "requested",
                        "message": "Cancellation request recorded.",
                    },
                ) as request_cancellation, patch.object(
                    main,
                    "validate_tool_execution",
                    wraps=main.validate_tool_execution,
                ) as validate_tool:
                    pending_result = main.process_customer_message(
                        customer_message=f"Cancel order {order_id}",
                        customer_unique_id=customer_id,
                        customer_memory=customer_memory,
                    )

                    create_plan.assert_called_once()
                    request_cancellation.assert_not_called()
                    self.assertEqual(
                        pending_result["execution_state"]["status"],
                        "waiting_confirmation",
                    )
                    self.assertEqual(
                        [step["status"] for step in pending_result["execution_state"]["steps"]],
                        ["pending", "waiting_confirmation"],
                    )
                    self.assertTrue(
                        pending_result["decision"]["confirmation_required"]
                    )
                    self.assertIsNotNone(pending_result["pending_action"])

                    state_after_initial_step = (
                        execution_service.execute_execution_plan(
                            pending_result["execution_state"],
                            customer_unique_id=customer_id,
                            customer_message=f"Cancel order {order_id}",
                            order_id=order_id,
                            confirmed=False,
                        )
                    )
                    execute_plan_tool.assert_called_once_with(
                        tool_name="get_order_status",
                        customer_unique_id=customer_id,
                        order_id=order_id,
                        confirmed=False,
                    )
                    request_cancellation.assert_not_called()
                    self.assertEqual(
                        [step["status"] for step in state_after_initial_step["steps"]],
                        ["completed", "waiting_confirmation"],
                    )

                    customer_memory["execution_state"] = state_after_initial_step
                    memory_service.save_conversation_state(
                        customer_id,
                        conversation_id,
                        customer_memory,
                        pending_result["pending_action"],
                    )
                    loaded_memory, loaded_pending_action = (
                        memory_service.load_conversation_state(
                            customer_id,
                            conversation_id,
                            {},
                        )
                    )
                    self.assertEqual(
                        loaded_memory["execution_state"]["status"],
                        "waiting_confirmation",
                    )
                    self.assertEqual(
                        loaded_memory["execution_state"]["steps"][0]["status"],
                        "completed",
                    )
                    self.assertEqual(
                        loaded_pending_action,
                        pending_result["pending_action"],
                    )

                    completed_result = main.process_customer_message(
                        customer_message="Yes",
                        customer_unique_id=customer_id,
                        pending_action=loaded_pending_action,
                        customer_memory=loaded_memory,
                        execution_state=loaded_memory["execution_state"],
                    )

                    request_cancellation.assert_called_once_with(
                        order_id=order_id,
                        customer_unique_id=customer_id,
                    )
                    self.assertEqual(execute_plan_tool.call_count, 1)
                    self.assertEqual(
                        validate_tool.call_args.kwargs["confirmed"],
                        True,
                    )
                    self.assertEqual(
                        completed_result["execution_state"]["status"],
                        "completed",
                    )
                    self.assertEqual(
                        [step["status"] for step in completed_result["execution_state"]["steps"]],
                        ["completed", "completed"],
                    )
                    self.assertIsNone(completed_result["pending_action"])

                    loaded_memory["execution_state"] = completed_result[
                        "execution_state"
                    ]
                    memory_service.save_conversation_state(
                        customer_id,
                        conversation_id,
                        loaded_memory,
                        completed_result["pending_action"],
                    )
                    final_memory, final_pending_action = (
                        memory_service.load_conversation_state(
                            customer_id,
                            conversation_id,
                            {},
                        )
                    )
                    self.assertEqual(
                        final_memory["execution_state"]["status"],
                        "completed",
                    )
                    self.assertIsNone(final_pending_action)

class BoundedConversationContextTests(unittest.TestCase):
    def test_context_keeps_recent_messages_in_chronological_order(self):
        history = [
            {"role": "user", "content": "First customer detail."},
            {"role": "assistant", "content": "Earlier answer."},
            {"role": "user", "content": "Current question."},
        ]

        context = main.build_conversation_context(
            history,
            current_message="Current question.",
        )

        self.assertEqual(
            context,
            "Customer: First customer detail.\nAssistant: Earlier answer.",
        )
        self.assertNotIn("Current question.", context)

    def test_message_count_and_character_budgets_are_enforced(self):
        messages = [
            {"role": "user", "content": "Old message."},
            {"role": "assistant", "content": "Middle response."},
            {"role": "user", "content": "Newest detail."},
        ]
        context = main.build_conversation_context(
            messages,
            max_messages=2,
            max_chars=80,
        )
        self.assertNotIn("Old message.", context)
        self.assertLessEqual(len(context), 80)
        self.assertLess(
            context.index("Middle response."),
            context.index("Newest detail."),
        )

        oversized = main.build_conversation_context(
            [{"role": "user", "content": "x" * 200}],
            max_chars=48,
        )
        self.assertLessEqual(len(oversized), 48)
        self.assertTrue(oversized.startswith("Customer: …"))

    def test_tool_metadata_is_ignored_and_secrets_are_redacted(self):
        history = [
            {
                "role": "assistant",
                "content": "I checked the order status.",
                "tool_result": {
                    "secret": "DO_NOT_INCLUDE_TOOL_PAYLOAD",
                    "data": "x" * 5000,
                },
                "execution_summary": {"private": "DO_NOT_INCLUDE_SUMMARY"},
            },
            {
                "role": "user",
                "content": "My password is hunter2 and api_key=secret-value.",
            },
            {"role": "tool", "content": "DO_NOT_INCLUDE_TOOL_ROLE"},
        ]

        context = main.build_conversation_context(history)

        self.assertIn("I checked the order status.", context)
        self.assertIn("password=[REDACTED]", context)
        self.assertIn("api_key=[REDACTED]", context)
        self.assertNotIn("hunter2", context)
        self.assertNotIn("secret-value", context)
        self.assertNotIn("DO_NOT_INCLUDE_TOOL_PAYLOAD", context)
        self.assertNotIn("DO_NOT_INCLUDE_SUMMARY", context)
        self.assertNotIn("DO_NOT_INCLUDE_TOOL_ROLE", context)

    def test_empty_or_malformed_history_returns_empty_context(self):
        for malformed in (None, {}, "not a message list", [None, {}, {"content": 4}]):
            with self.subTest(history=malformed):
                self.assertEqual(
                    main.build_conversation_context(malformed),
                    "",
                )

    def test_history_reaches_classification_plan_and_decision_inputs(self):
        message = "Can you help with the issue I mentioned earlier?"
        history = [
            {"role": "user", "content": "My item arrived damaged."},
            {"role": "assistant", "content": "I can help with that."},
        ]
        expected_context = main.build_conversation_context(history, message)
        classification = main.CustomerClassification(
            category="complaint",
            reason="Customer continues an earlier issue.",
            missing_information=[],
        )
        decision = main.AgentDecision(
            action="respond",
            reason="Respond with clarification.",
            required_information=[],
            tool_name=None,
            confirmation_required=False,
        )

        with patch.object(
            main,
            "classify_customer_message",
            return_value=classification,
        ) as classify, patch.object(
            main,
            "create_agent_plan",
            return_value=None,
        ) as create_plan, patch.object(
            main,
            "make_agent_decision",
            return_value=decision,
        ) as make_decision:
            main.process_customer_message(
                message,
                customer_unique_id="customer-a",
                conversation_history=history,
            )

        classify.assert_called_once_with(
            message,
            conversation_context=expected_context,
        )
        create_plan.assert_called_once_with(
            message,
            classification,
            None,
            conversation_context=expected_context,
        )
        self.assertEqual(
            make_decision.call_args.kwargs["context"]["conversation_history"],
            expected_context,
        )


class PersistedStateValidationTests(unittest.TestCase):
    def test_invalid_pending_actions_are_rejected_before_tool_execution(self):
        customer_id = "customer-a"
        order_id = "a" * 32
        invalid_actions = (
            ["refund", order_id],
            {
                "action": "refund",
                "order_id": order_id,
                "customer_unique_id": "customer-b",
            },
            {
                "action": "unknown",
                "order_id": order_id,
                "customer_unique_id": customer_id,
            },
            {
                "action": "refund",
                "order_id": "invalid-order-id",
                "customer_unique_id": customer_id,
            },
        )

        for pending_action in invalid_actions:
            with self.subTest(pending_action=pending_action), patch.object(
                main,
                "execute_customer_tool",
            ) as execute:
                result = main.process_customer_message(
                    "Yes",
                    customer_unique_id=customer_id,
                    pending_action=pending_action,
                )

            execute.assert_not_called()
            self.assertIsNone(result["pending_action"])
            self.assertIn("couldn't verify", result["final_response"])

    def test_execution_state_shape_validation_preserves_valid_confirmation_state(self):
        state = execution_service.initialize_execution_state({
            "goal": "Request a refund safely",
            "expected_outcome": "Wait for customer confirmation",
            "steps": [{
                "step_number": 1,
                "description": "Request refund",
                "tool_name": "request_refund",
                "requires_confirmation": True,
            }],
        })
        state["steps"][0]["status"] = "waiting_confirmation"
        state["status"] = "waiting_confirmation"

        self.assertTrue(execution_service.is_valid_execution_state(state))

        invalid_state = dict(state)
        invalid_state["steps"] = [dict(state["steps"][0])]
        invalid_state["steps"][0]["requires_confirmation"] = False
        self.assertFalse(execution_service.is_valid_execution_state(invalid_state))


if __name__ == "__main__":
    unittest.main()
