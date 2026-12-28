import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import memory_service
import main


class MemoryServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        database_path = Path(self.temporary_directory.name) / "memory_test.db"
        self.database_path_patch = patch.object(
            memory_service,
            "DB_PATH",
            database_path,
        )
        self.database_path_patch.start()
        self.addCleanup(self.database_path_patch.stop)
        self.database_path = database_path

        memory_service.initialize_memory_database()

    def create_conversation(self, customer_id, title="Test conversation"):
        return memory_service.create_chat_conversation(
            customer_id,
            title,
        )

    def save_message(self, customer_id, conversation_id, role, content, **details):
        return memory_service.save_chat_message(
            customer_id,
            {
                "role": role,
                "content": content,
                **details,
            },
            conversation_id=conversation_id,
        )

    def test_customer_isolation_for_conversations_history_and_state(self):
        customer_a_conversation = self.create_conversation("customer-a")
        customer_b_conversation = self.create_conversation("customer-b")
        self.save_message(
            "customer-a",
            customer_a_conversation,
            "user",
            "Customer A private message",
        )
        memory_service.save_conversation_state(
            "customer-a",
            customer_a_conversation,
            {"current_order_id": "order-a"},
            {"action": "refund", "customer_unique_id": "customer-a"},
        )

        customer_a_conversations = memory_service.list_chat_conversations(
            "customer-a"
        )
        customer_b_conversations = memory_service.list_chat_conversations(
            "customer-b"
        )
        self.assertEqual(
            [item["id"] for item in customer_a_conversations],
            [customer_a_conversation],
        )
        self.assertEqual(
            [item["id"] for item in customer_b_conversations],
            [customer_b_conversation],
        )
        self.assertEqual(
            memory_service.load_chat_history(
                "customer-b",
                conversation_id=customer_a_conversation,
            ),
            [],
        )

        default_memory = {"nested": {"safe": True}}
        loaded_memory, loaded_pending_action = (
            memory_service.load_conversation_state(
                "customer-b",
                customer_a_conversation,
                default_memory,
            )
        )
        self.assertEqual(loaded_memory, default_memory)
        self.assertIsNone(loaded_pending_action)
        self.assertIsNone(
            memory_service.load_conversation_state(
                "customer-b",
                customer_b_conversation,
                default_memory,
            )[1]
        )
        with self.assertRaisesRegex(
            ValueError,
            "Conversation not found for this customer",
        ):
            memory_service.save_conversation_state(
                "customer-b",
                customer_a_conversation,
                {"attempted": "cross-customer write"},
            )

    def test_customer_cannot_delete_another_customers_conversation(self):
        conversation_id = self.create_conversation("customer-a")
        self.save_message("customer-a", conversation_id, "user", "Keep me")
        self.assertFalse(
            memory_service.delete_chat_conversation(
                "customer-b",
                conversation_id,
            )
        )
        self.assertEqual(
            len(memory_service.load_chat_history(
                "customer-a",
                conversation_id=conversation_id,
            )),
            1,
        )
        self.assertEqual(
            [item["id"] for item in memory_service.list_chat_conversations("customer-a")],
            [conversation_id],
        )

    def test_history_is_chronological_and_limit_returns_latest_messages(self):
        conversation_id = self.create_conversation("customer-a")
        for content in ("first", "second", "third", "fourth"):
            self.save_message(
                "customer-a",
                conversation_id,
                "user",
                content,
            )

        history = memory_service.load_chat_history(
            "customer-a",
            limit=2,
            conversation_id=conversation_id,
        )
        self.assertEqual(
            [message["content"] for message in history],
            ["third", "fourth"],
        )

    def test_history_restores_nested_message_details_from_json(self):
        conversation_id = self.create_conversation("customer-a")
        details = {
            "classification": {"category": "order_status"},
            "tool_result": {
                "success": True,
                "data": [{"order_id": "order-a", "milestones": ["placed", "shipped"]}],
            },
            "labels": ["tracking", {"source": "tool"}],
        }
        self.save_message(
            "customer-a",
            conversation_id,
            "assistant",
            "Order update",
            **details,
        )

        history = memory_service.load_chat_history(
            "customer-a",
            conversation_id=conversation_id,
        )
        self.assertEqual(len(history), 1)
        for key, value in details.items():
            self.assertEqual(history[0][key], value)

    def test_history_does_not_mix_conversations_or_customers(self):
        customer_a_first = self.create_conversation("customer-a", "First")
        customer_a_second = self.create_conversation("customer-a", "Second")
        customer_b_conversation = self.create_conversation("customer-b")
        self.save_message("customer-a", customer_a_first, "user", "A first")
        self.save_message("customer-a", customer_a_second, "user", "A second")
        self.save_message("customer-b", customer_b_conversation, "user", "B private")

        self.assertEqual(
            [message["content"] for message in memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_first,
            )],
            ["A first"],
        )
        self.assertEqual(
            [message["content"] for message in memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_second,
            )],
            ["A second"],
        )
        self.assertEqual(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_b_conversation,
            ),
            [],
        )

    def test_context_from_loaded_history_stays_with_its_customer_and_conversation(self):
        customer_a_first = self.create_conversation("customer-a", "First")
        customer_a_second = self.create_conversation("customer-a", "Second")
        customer_b_conversation = self.create_conversation("customer-b", "B")
        self.save_message("customer-a", customer_a_first, "user", "A first private detail")
        self.save_message("customer-a", customer_a_second, "user", "A second private detail")
        self.save_message("customer-b", customer_b_conversation, "user", "B private detail")

        first_context = main.build_conversation_context(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_first,
            )
        )
        second_context = main.build_conversation_context(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_second,
            )
        )
        customer_b_context = main.build_conversation_context(
            memory_service.load_chat_history(
                "customer-b",
                conversation_id=customer_b_conversation,
            )
        )

        self.assertIn("A first private detail", first_context)
        self.assertNotIn("A second private detail", first_context)
        self.assertNotIn("B private detail", first_context)
        self.assertIn("A second private detail", second_context)
        self.assertNotIn("A first private detail", second_context)
        self.assertIn("B private detail", customer_b_context)
        self.assertNotIn("A first private detail", customer_b_context)

    def test_conversation_memory_pending_action_and_execution_state_round_trip(self):
        conversation_id = self.create_conversation("customer-a")
        nested_memory = {
            "orders": ["order-a", {"id": "order-b", "tags": ["recent", "paid"]}],
            "preferences": {"contact": {"email": True}},
            "execution_state": {
                "status": "waiting_confirmation",
                "steps": [
                    {"step_number": 1, "status": "completed", "result": {"ok": True}},
                    {"step_number": 2, "status": "waiting_confirmation"},
                ],
            },
        }
        pending_action = {
            "action": "refund",
            "order_id": "order-a",
            "customer_unique_id": "customer-a",
        }
        memory_service.save_conversation_state(
            "customer-a",
            conversation_id,
            nested_memory,
            pending_action,
        )

        loaded_memory, loaded_pending_action = memory_service.load_conversation_state(
            "customer-a",
            conversation_id,
            {},
        )
        self.assertEqual(loaded_memory, nested_memory)
        self.assertEqual(loaded_pending_action, pending_action)
        self.assertIsNot(loaded_memory, nested_memory)
        self.assertIsNot(loaded_memory["orders"], nested_memory["orders"])

    def test_missing_state_returns_an_independent_default_and_no_pending_action(self):
        conversation_id = self.create_conversation("customer-a")
        default_memory = {"nested": {"items": ["initial"]}}

        loaded_memory, pending_action = memory_service.load_conversation_state(
            "customer-a",
            conversation_id,
            default_memory,
        )
        loaded_memory["nested"]["items"].append("changed")

        self.assertEqual(pending_action, None)
        self.assertEqual(default_memory, {"nested": {"items": ["initial"]}})

    def test_deleting_conversation_removes_its_messages_and_state_only(self):
        customer_a_deleted = self.create_conversation("customer-a", "Delete")
        customer_a_kept = self.create_conversation("customer-a", "Keep")
        customer_b_kept = self.create_conversation("customer-b", "Other customer")
        self.save_message("customer-a", customer_a_deleted, "user", "Delete this")
        self.save_message("customer-a", customer_a_kept, "user", "Keep this")
        self.save_message("customer-b", customer_b_kept, "user", "Keep B")
        memory_service.save_conversation_state(
            "customer-a",
            customer_a_deleted,
            {"value": "delete"},
            {"action": "refund"},
        )
        memory_service.save_conversation_state(
            "customer-a",
            customer_a_kept,
            {"value": "keep-a"},
        )
        memory_service.save_conversation_state(
            "customer-b",
            customer_b_kept,
            {"value": "keep-b"},
        )

        self.assertTrue(
            memory_service.delete_chat_conversation(
                "customer-a",
                customer_a_deleted,
            )
        )
        self.assertEqual(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_deleted,
            ),
            [],
        )
        deleted_memory, deleted_pending = memory_service.load_conversation_state(
            "customer-a",
            customer_a_deleted,
            {"fallback": True},
        )
        self.assertEqual(deleted_memory, {"fallback": True})
        self.assertIsNone(deleted_pending)
        self.assertEqual(
            [message["content"] for message in memory_service.load_chat_history(
                "customer-a",
                conversation_id=customer_a_kept,
            )],
            ["Keep this"],
        )
        self.assertEqual(
            [message["content"] for message in memory_service.load_chat_history(
                "customer-b",
                conversation_id=customer_b_kept,
            )],
            ["Keep B"],
        )
        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                customer_a_kept,
                {},
            )[0],
            {"value": "keep-a"},
        )
        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-b",
                customer_b_kept,
                {},
            )[0],
            {"value": "keep-b"},
        )

    def test_repeated_initialization_preserves_existing_records(self):
        conversation_id = self.create_conversation("customer-a")
        self.save_message(
            "customer-a",
            conversation_id,
            "user",
            "Persisted message",
        )
        memory_service.save_conversation_state(
            "customer-a",
            conversation_id,
            {"nested": [1, 2, 3]},
            {"action": "cancellation"},
        )

        for _ in range(3):
            memory_service.initialize_memory_database()

        self.assertEqual(
            [message["content"] for message in memory_service.load_chat_history(
                "customer-a",
                conversation_id=conversation_id,
            )],
            ["Persisted message"],
        )
        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                conversation_id,
                {},
            ),
            (
                {"nested": [1, 2, 3]},
                {"action": "cancellation"},
            ),
        )

    def test_crud_uses_one_time_initialization_for_a_new_database(self):
        database_path = Path(self.temporary_directory.name) / "lazy_init.db"
        with patch.object(memory_service, "DB_PATH", database_path), patch.object(
            memory_service,
            "initialize_memory_database",
            wraps=memory_service.initialize_memory_database,
        ) as initialize:
            conversation_id = memory_service.create_chat_conversation("customer-a")
            self.save_message("customer-a", conversation_id, "user", "Hello")
            memory_service.save_conversation_state(
                "customer-a",
                conversation_id,
                {"value": "saved"},
            )
            self.assertEqual(
                memory_service.load_chat_history(
                    "customer-a",
                    conversation_id=conversation_id,
                )[0]["content"],
                "Hello",
            )
            self.assertEqual(
                memory_service.load_conversation_state(
                    "customer-a",
                    conversation_id,
                    {},
                )[0],
                {"value": "saved"},
            )

        initialize.assert_called_once()

    def test_concurrent_first_use_initializes_database_once(self):
        database_path = Path(self.temporary_directory.name) / "concurrent_init.db"
        with patch.object(memory_service, "DB_PATH", database_path), patch.object(
            memory_service,
            "initialize_memory_database",
            wraps=memory_service.initialize_memory_database,
        ) as initialize:
            with ThreadPoolExecutor(max_workers=6) as executor:
                list(executor.map(
                    lambda _index: memory_service.ensure_memory_database_initialized(),
                    range(12),
                ))

        initialize.assert_called_once()

    def test_malformed_json_and_invalid_json_shapes_fall_back_safely(self):
        conversation_id = self.create_conversation("customer-a")
        self.save_message("customer-a", conversation_id, "user", "Saved text")
        with memory_service.get_connection() as connection:
            connection.execute("""
                INSERT INTO conversation_memory (
                    conversation_id, customer_unique_id, memory_json,
                    pending_action_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                conversation_id,
                "customer-a",
                "not valid json",
                "[]",
                memory_service.get_current_time(),
            ))
            connection.execute("""
                UPDATE chat_messages
                SET details_json = ?
                WHERE customer_unique_id = ? AND conversation_id = ?
            """, ("[]", "customer-a", conversation_id))

        loaded_memory, loaded_pending = memory_service.load_conversation_state(
            "customer-a",
            conversation_id,
            {"safe": True},
        )
        history = memory_service.load_chat_history(
            "customer-a",
            conversation_id=conversation_id,
        )
        self.assertEqual(loaded_memory, {"safe": True})
        self.assertIsNone(loaded_pending)
        self.assertEqual(history, [{"role": "user", "content": "Saved text"}])

    def test_non_dictionary_memory_and_pending_json_shapes_are_rejected(self):
        conversation_id = self.create_conversation("customer-a")
        with memory_service.get_connection() as connection:
            connection.execute("""
                INSERT INTO conversation_memory (
                    conversation_id, customer_unique_id, memory_json,
                    pending_action_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                conversation_id,
                "customer-a",
                "[]",
                "[1, 2]",
                memory_service.get_current_time(),
            ))

        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                conversation_id,
                {"safe": True},
            ),
            ({"safe": True}, None),
        )

    def test_assistant_message_and_state_commit_atomically(self):
        conversation_id = self.create_conversation("customer-a")
        pending_action = {
            "action": "refund",
            "order_id": "a" * 32,
            "customer_unique_id": "customer-a",
        }
        state = {"execution_state": {"status": "waiting_confirmation"}}

        memory_service.save_assistant_message_and_state(
            "customer-a",
            conversation_id,
            {"role": "assistant", "content": "Please confirm the refund."},
            state,
            pending_action,
        )

        self.assertEqual(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=conversation_id,
            ),
            [{"role": "assistant", "content": "Please confirm the refund."}],
        )
        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                conversation_id,
                {},
            ),
            (state, pending_action),
        )

    def test_atomic_assistant_persistence_rolls_back_message_when_state_write_fails(self):
        conversation_id = self.create_conversation("customer-a")
        original_state = {"value": "before"}
        memory_service.save_conversation_state(
            "customer-a",
            conversation_id,
            original_state,
        )

        with patch.object(
            memory_service,
            "_upsert_conversation_state",
            side_effect=RuntimeError("state write failed"),
        ), self.assertRaisesRegex(RuntimeError, "state write failed"):
            memory_service.save_assistant_message_and_state(
                "customer-a",
                conversation_id,
                {"role": "assistant", "content": "Partial response."},
                {"value": "after"},
            )

        self.assertEqual(
            memory_service.load_chat_history(
                "customer-a",
                conversation_id=conversation_id,
            ),
            [],
        )
        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                conversation_id,
                {},
            )[0],
            original_state,
        )

    def test_legacy_customer_memory_migrates_without_deleting_legacy_record(self):
        conversation_id = self.create_conversation("customer-a")
        legacy_memory = {
            "orders": ["legacy-order"],
            "nested": {"retained": [True, False]},
        }
        legacy_pending_action = {
            "action": "refund",
            "customer_unique_id": "customer-a",
        }
        memory_service.save_customer_memory(
            "customer-a",
            legacy_memory,
            legacy_pending_action,
        )

        memory_service.initialize_memory_database()

        self.assertEqual(
            memory_service.load_conversation_state(
                "customer-a",
                conversation_id,
                {},
            ),
            (legacy_memory, legacy_pending_action),
        )
        self.assertEqual(
            memory_service.load_customer_memory("customer-a", {}),
            (legacy_memory, legacy_pending_action),
        )


if __name__ == "__main__":
    unittest.main()
