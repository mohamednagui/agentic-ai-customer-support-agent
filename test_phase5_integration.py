import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
import memory_service
import rag_service
from tool_result import normalize_tool_result


class FakeEmbeddingModel:
    def encode(self, texts, **_kwargs):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class FakeSearchIndex:
    def __init__(self, score=0.9):
        self.score = score

    def search(self, _query_embeddings, count):
        if count <= 0:
            return (
                np.empty((1, 0), dtype=np.float32),
                np.empty((1, 0), dtype=np.int64),
            )
        return (
            np.asarray([[self.score]], dtype=np.float32),
            np.asarray([[0]], dtype=np.int64),
        )


class Phase5IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.database_path_patch = patch.object(
            memory_service,
            "DB_PATH",
            Path(self.temporary_directory.name) / "integration_memory.db",
        )
        self.database_path_patch.start()
        self.addCleanup(self.database_path_patch.stop)
        memory_service.initialize_memory_database()

    def create_conversation(self, customer_id, title="Integration test"):
        return memory_service.create_chat_conversation(customer_id, title)

    def run_persisted_turn(self, customer_id, conversation_id, message):
        memory_service.save_chat_message(
            customer_id,
            {"role": "user", "content": message},
            conversation_id=conversation_id,
        )
        history = memory_service.load_chat_history(
            customer_id,
            limit=main.CONVERSATION_CONTEXT_MAX_MESSAGES + 1,
            conversation_id=conversation_id,
        )
        if history and history[-1].get("role") == "user":
            history = history[:-1]

        customer_memory, pending_action = memory_service.load_conversation_state(
            customer_id,
            conversation_id,
            {
                "orders": [],
                "current_order_id": None,
                "current_intent": None,
                "missing_information": [],
                "awaiting_order_id": False,
                "available_order_ids": [],
                "execution_state": None,
            },
        )
        result = main.process_customer_message(
            message,
            customer_unique_id=customer_id,
            pending_action=pending_action,
            customer_memory=customer_memory,
            execution_state=customer_memory.get("execution_state"),
            conversation_history=history,
        )

        allowed_memory_fields = {
            "orders",
            "current_order_id",
            "current_intent",
            "missing_information",
            "awaiting_order_id",
            "available_order_ids",
        }
        for key, value in result.get("memory_updates", {}).items():
            if key in allowed_memory_fields:
                customer_memory[key] = value
        if "execution_state" in result:
            customer_memory["execution_state"] = result["execution_state"]

        assistant_message = {
            "role": "assistant",
            "content": result["final_response"],
            "classification": result.get("classification"),
            "decision": result.get("decision"),
            "tool_result": result.get("tool_result"),
            "execution_summary": result.get("execution_summary"),
            "confirmed_action": result.get("confirmed_action"),
        }
        memory_service.save_assistant_message_and_state(
            customer_id,
            conversation_id,
            assistant_message,
            customer_memory,
            result.get("pending_action"),
        )
        return result

    def configured_fake_rag(self, score=0.9):
        knowledge_file = Path(self.temporary_directory.name) / "faq.txt"
        knowledge_file.write_text(
            "4. REFUND POLICY\n\n"
            "A refund request does not guarantee approval.",
            encoding="utf-8",
        )
        service = rag_service.RAGService()
        service.model = FakeEmbeddingModel()
        service.chunks = [
            "4. REFUND POLICY\n\n"
            "A refund request does not guarantee approval."
        ]
        service.index = FakeSearchIndex(score)
        service.file_modified_time = knowledge_file.stat().st_mtime
        return knowledge_file, service

    def order_classification(self):
        return main.CustomerClassification(
            category="order_status",
            reason="The customer requests order information.",
            missing_information=[],
        )

    def test_order_follow_up_resolves_persisted_order_and_bounded_history(self):
        customer_id = "customer-a"
        conversation_id = self.create_conversation(customer_id)
        order_id = "a" * 32
        first_message = f"What is the status of order {order_id}?"
        follow_up = "Can you track it?"
        decisions = [
            main.AgentDecision(
                action="call_tool",
                reason="Look up the requested order status.",
                required_information=[],
                tool_name="get_order_status",
                confirmation_required=False,
            ),
            main.AgentDecision(
                action="call_tool",
                reason="Track the order from the prior turn.",
                required_information=[],
                tool_name="get_order_tracking",
                confirmation_required=False,
            ),
        ]

        with patch.object(
            main,
            "classify_customer_message",
            return_value=self.order_classification(),
        ) as classify, patch.object(
            main,
            "create_execution_plan",
            return_value=None,
        ), patch.object(
            main,
            "make_agent_decision",
            side_effect=decisions,
        ), patch.object(
            main,
            "execute_customer_tool",
            side_effect=lambda tool_name, tool_arguments, **_kwargs: (
                normalize_tool_result({
                    "success": True,
                    "data": {
                        "order_id": tool_arguments.get("order_id", order_id),
                        "status": "shipped",
                        "milestones": ["placed", "shipped"],
                    },
                    "message": "Order data retrieved.",
                })
            ),
        ) as execute_tool, patch.object(
            main,
            "generate_final_response",
            return_value="Order information retrieved.",
        ), patch.object(
            main,
            "retrieve_knowledge_context",
        ) as retrieve:
            first_result = self.run_persisted_turn(
                customer_id,
                conversation_id,
                first_message,
            )
            second_result = self.run_persisted_turn(
                customer_id,
                conversation_id,
                follow_up,
            )

        self.assertEqual(first_result["final_response"], "Order information retrieved.")
        self.assertEqual(second_result["final_response"], "Order information retrieved.")
        self.assertEqual(
            [call.kwargs["tool_name"] for call in execute_tool.call_args_list],
            ["get_order_status", "get_order_tracking"],
        )
        self.assertEqual(
            [call.kwargs["tool_arguments"]["order_id"] for call in execute_tool.call_args_list],
            [order_id, order_id],
        )
        retrieve.assert_not_called()
        second_context = classify.call_args_list[1].kwargs["conversation_context"]
        self.assertIn(first_message, second_context)
        self.assertIn("Order information retrieved.", second_context)
        self.assertNotIn(follow_up, second_context)

        loaded_memory, loaded_pending_action = memory_service.load_conversation_state(
            customer_id,
            conversation_id,
            {},
        )
        loaded_history = memory_service.load_chat_history(
            customer_id,
            conversation_id=conversation_id,
        )
        self.assertEqual(loaded_memory["current_order_id"], order_id)
        self.assertIsNone(loaded_pending_action)
        self.assertEqual(
            [message["content"] for message in loaded_history],
            [
                first_message,
                "Order information retrieved.",
                follow_up,
                "Order information retrieved.",
            ],
        )

    def test_relevant_fake_embedding_retrieval_reaches_faq_response_path(self):
        knowledge_file, service = self.configured_fake_rag()
        classification = main.CustomerClassification(
            category="other",
            reason="The customer asks a policy question.",
            missing_information=[],
        )
        message = "What is the refund policy?"

        with patch.object(rag_service, "KNOWLEDGE_FILE", knowledge_file), patch.object(
            rag_service,
            "rag_service",
            service,
        ), patch.object(
            main,
            "classify_customer_message",
            return_value=classification,
        ), patch.object(
            main,
            "generate_knowledge_response_with_gemini",
            return_value="A refund request does not guarantee approval.",
        ) as fake_provider:
            result = main.process_customer_message(
                message,
                customer_unique_id="customer-a",
            )

        fake_provider.assert_called_once()
        self.assertIn("4. REFUND POLICY", fake_provider.call_args.args[1])
        self.assertEqual(
            result["final_response"],
            "A refund request does not guarantee approval.",
        )

    def test_no_retrieved_policy_context_abstains_without_provider_call(self):
        knowledge_file, service = self.configured_fake_rag(score=0.1)
        classification = main.CustomerClassification(
            category="other",
            reason="The customer asks an unsupported policy question.",
            missing_information=[],
        )
        with patch.object(rag_service, "KNOWLEDGE_FILE", knowledge_file), patch.object(
            rag_service,
            "rag_service",
            service,
        ), patch.object(
            main,
            "classify_customer_message",
            return_value=classification,
        ), patch.object(
            main,
            "generate_knowledge_response_with_gemini",
        ) as fake_provider:
            result = main.process_customer_message(
                "What is the refund policy?",
                customer_unique_id="customer-a",
            )

        self.assertIn("couldn't find enough information", result["final_response"])
        fake_provider.assert_not_called()

    def test_retrieval_exception_degrades_to_abstention(self):
        classification = main.CustomerClassification(
            category="other",
            reason="The customer asks a policy question.",
            missing_information=[],
        )
        with patch.object(
            main,
            "classify_customer_message",
            return_value=classification,
        ), patch.object(
            rag_service,
            "get_knowledge_context",
            side_effect=RuntimeError("offline fake RAG failure"),
        ), patch.object(
            main.logger,
            "exception",
        ) as log_exception, patch.object(
            main,
            "generate_knowledge_response_with_gemini",
        ) as fake_provider:
            result = main.process_customer_message(
                "What is the refund policy?",
                customer_unique_id="customer-a",
            )

        self.assertIn("couldn't find enough information", result["final_response"])
        log_exception.assert_called_once()
        fake_provider.assert_not_called()

    def test_confirmation_state_is_persisted_and_resumed_with_ownership(self):
        customer_id = "customer-a"
        conversation_id = self.create_conversation(customer_id)
        order_id = "b" * 32
        classification = main.CustomerClassification(
            category="cancellation",
            reason="The customer requests cancellation.",
            missing_information=[],
        )
        plan = {
            "goal": "Record cancellation after verification and confirmation",
            "expected_outcome": "Cancellation request recorded",
            "steps": [{
                "step_number": 1,
                "description": "Request cancellation after confirmation",
                "tool_name": "request_order_cancellation",
                "requires_confirmation": True,
            }],
        }
        decision = main.AgentDecision(
            action="confirm_action",
            reason="Cancellation is sensitive.",
            required_information=[],
            tool_name="request_order_cancellation",
            confirmation_required=True,
        )
        with patch.object(
            main,
            "classify_customer_message",
            return_value=classification,
        ), patch.object(
            main,
            "create_execution_plan",
            return_value=plan,
        ), patch.object(
            main,
            "make_agent_decision",
            return_value=decision,
        ), patch.object(
            main,
            "request_order_cancellation",
            return_value={
                "success": True,
                "message": "Cancellation request recorded.",
            },
        ) as action_tool:
            pending_result = self.run_persisted_turn(
                customer_id,
                conversation_id,
                f"Cancel order {order_id}",
            )
            saved_memory, saved_pending = memory_service.load_conversation_state(
                customer_id,
                conversation_id,
                {},
            )
            self.assertEqual(saved_memory["execution_state"]["status"], "waiting_confirmation")
            self.assertEqual(saved_pending, pending_result["pending_action"])
            action_tool.assert_not_called()

            confirmed_result = self.run_persisted_turn(
                customer_id,
                conversation_id,
                "Yes",
            )

        action_tool.assert_called_once_with(
            order_id=order_id,
            customer_unique_id=customer_id,
        )
        self.assertTrue(confirmed_result["tool_result"]["success"])
        self.assertIsNone(confirmed_result["pending_action"])
        final_memory, final_pending = memory_service.load_conversation_state(
            customer_id,
            conversation_id,
            {},
        )
        self.assertEqual(final_memory["execution_state"]["status"], "completed")
        self.assertIsNone(final_pending)

    def test_conversation_and_customer_data_remain_isolated_in_integration_store(self):
        first_id = self.create_conversation("customer-a", "A first")
        second_id = self.create_conversation("customer-a", "A second")
        other_customer_id = self.create_conversation("customer-b", "B first")
        memory_service.save_chat_message(
            "customer-a",
            {"role": "user", "content": "Private A1"},
            conversation_id=first_id,
        )
        memory_service.save_chat_message(
            "customer-a",
            {"role": "user", "content": "Private A2"},
            conversation_id=second_id,
        )
        memory_service.save_chat_message(
            "customer-b",
            {"role": "user", "content": "Private B"},
            conversation_id=other_customer_id,
        )
        memory_service.save_conversation_state(
            "customer-a",
            first_id,
            {"current_order_id": "c" * 32},
            {
                "action": "refund",
                "order_id": "c" * 32,
                "customer_unique_id": "customer-a",
            },
        )

        self.assertEqual(
            [item["content"] for item in memory_service.load_chat_history(
                "customer-a",
                conversation_id=first_id,
            )],
            ["Private A1"],
        )
        self.assertEqual(
            memory_service.load_chat_history(
                "customer-b",
                conversation_id=first_id,
            ),
            [],
        )
        first_memory, first_pending = memory_service.load_conversation_state(
            "customer-a",
            first_id,
            {"safe": True},
        )
        self.assertEqual(first_memory["current_order_id"], "c" * 32)
        self.assertEqual(first_pending["customer_unique_id"], "customer-a")
        other_customer_memory, other_customer_pending = (
            memory_service.load_conversation_state(
                "customer-b",
                first_id,
                {"safe": True},
            )
        )
        self.assertEqual(other_customer_memory, {"safe": True})
        self.assertIsNone(other_customer_pending)


if __name__ == "__main__":
    unittest.main()
