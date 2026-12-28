import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import rag_service
import rag_evaluation


class FakeEmbeddingModel:
    def __init__(self):
        self.encode_calls = []

    def encode(self, texts, **kwargs):
        self.encode_calls.append((list(texts), kwargs))
        vectors = []
        for text in texts:
            normalized = text.lower()
            if "weak" in normalized:
                vectors.append([0.1, float(np.sqrt(0.99))])
            elif "refund" in normalized:
                vectors.append([1.0, 0.0])
            elif "shipping" in normalized:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.0, 0.0])
        return np.asarray(vectors, dtype=np.float32)


class FakeFlatIP:
    """Small exact inner-product index matching the FAISS calls in RAGService."""

    def __init__(self, dimension):
        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)
        self.search_calls = []

    def add(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32).copy()

    def search(self, query_vectors, k):
        query_vectors = np.asarray(query_vectors, dtype=np.float32)
        self.search_calls.append((query_vectors.copy(), k))
        scores = query_vectors @ self.vectors.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        selected_scores = np.take_along_axis(scores, order, axis=1)
        return selected_scores, order.astype(np.int64)


class EvaluationEmbeddingModel:
    """Deterministic topic vectors for the real FAQ evaluation sections."""

    SECTION_IDS = (
        "1. ORDER STATUS",
        "2. SHIPPING AND DELIVERY",
        "3. ORDER CANCELLATION",
        "4. REFUND POLICY",
        "5. RETURNS",
        "6. CUSTOMER DATA AND PRIVACY",
        "7. GENERAL SUPPORT",
    )

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            normalized = text.lower()
            section_indices = [
                index for index, section_id in enumerate(self.SECTION_IDS)
                if section_id.lower() in normalized
            ]
            if not section_indices:
                if "order statuses" in normalized:
                    section_indices = [0]
                elif "gps" in normalized:
                    section_indices = [1]
                elif "cancellation" in normalized:
                    section_indices = [2]
                elif "refund" in normalized or "transferred" in normalized:
                    section_indices = [3]
                elif "returns" in normalized:
                    section_indices = [4]
                elif "another customer's" in normalized:
                    section_indices = [5]
                elif "assistant" in normalized:
                    section_indices = [6]

            vector = np.zeros(len(self.SECTION_IDS), dtype=np.float32)
            vector[section_indices] = 1.0
            vectors.append(vector)

        return np.asarray(vectors, dtype=np.float32)


class RAGServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.knowledge_file = Path(self.temporary_directory.name) / "faq.txt"
        self.knowledge_file_patch = patch.object(
            rag_service,
            "KNOWLEDGE_FILE",
            self.knowledge_file,
        )
        self.knowledge_file_patch.start()
        self.addCleanup(self.knowledge_file_patch.stop)
        self.service = rag_service.RAGService()

    def write_document(self, text):
        self.knowledge_file.write_text(text, encoding="utf-8")

    def ranking_document(self):
        return (
            "1. REFUND POLICY\n\nRefund request information.\n\n"
            "2. SHIPPING\n\nShipping and delivery information.\n\n"
            "3. WEAK MATCH\n\nWeak refund similarity."
        )

    def fake_components(self):
        model = FakeEmbeddingModel()
        model_factory = patch.object(
            rag_service,
            "SentenceTransformer",
            return_value=model,
        )
        index_factory = patch.object(
            rag_service.faiss,
            "IndexFlatIP",
            side_effect=FakeFlatIP,
        )
        return model, model_factory, index_factory

    def test_document_loading_reads_and_chunks_the_configured_file(self):
        self.write_document("1. ORDER STATUS\n\nOrder details are available.")

        self.service.load_knowledge_base()

        self.assertEqual(len(self.service.chunks), 1)
        self.assertIn("Order details are available.", self.service.chunks[0])
        self.assertIsNotNone(self.service.file_modified_time)

    def test_empty_or_missing_document_is_rejected(self):
        self.write_document(" \n\n ")
        with self.assertRaisesRegex(ValueError, "Knowledge base is empty"):
            self.service.load_knowledge_base()

        self.knowledge_file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.service.load_knowledge_base()

    def test_chunking_groups_paragraphs_under_section_headings(self):
        document = (
            "1. ORDER STATUS\n\nFirst paragraph.\n\nSecond paragraph.\n\n"
            "2. REFUND POLICY\n\nRefund paragraph."
        )

        chunks = self.service.split_knowledge_base(document)

        self.assertEqual(len(chunks), 2)
        self.assertIn("1. ORDER STATUS", chunks[0])
        self.assertIn("First paragraph.", chunks[0])
        self.assertIn("Second paragraph.", chunks[0])
        self.assertIn("2. REFUND POLICY", chunks[1])
        self.assertIn("Refund paragraph.", chunks[1])

    def test_oversized_paragraph_is_split_with_heading_and_content_preserved(self):
        heading = "1. LONG SECTION"
        paragraph = ("oversized paragraph content " * 18) + ("z" * 61)
        document = heading + "\n\n" + paragraph
        heading_prefix = heading + "\n\n"

        with patch.object(rag_service, "MAX_CHUNK_SIZE", 32):
            chunks = self.service.split_knowledge_base(document)

        self.assertGreater(len(paragraph), 32 * 10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 32 for chunk in chunks))
        self.assertTrue(all(chunk.startswith(heading_prefix) for chunk in chunks))
        reconstructed_paragraph = "".join(
            chunk[len(heading_prefix):]
            for chunk in chunks
        )
        self.assertEqual(reconstructed_paragraph, paragraph)

    def test_normal_sized_paragraphs_keep_existing_chunk_packing(self):
        heading = "1. SECTION"
        first = "a" * 12
        second = "b" * 12
        third = "c" * 12
        document = "\n\n".join([heading, first, second, third])

        with patch.object(rag_service, "MAX_CHUNK_SIZE", 38):
            chunks = self.service.split_knowledge_base(document)

        self.assertEqual(
            chunks,
            [
                heading + "\n\n" + first + "\n\n" + second,
                heading + "\n\n" + third,
            ],
        )
        self.assertTrue(all(len(chunk) <= 38 for chunk in chunks))

    def test_chunk_size_boundaries_preserve_heading_and_paragraph_text(self):
        heading = "1. BOUNDARY"
        heading_prefix = heading + "\n\n"
        content_limit = 40 - len(heading_prefix)

        for paragraph_size in (content_limit - 1, content_limit, content_limit + 1):
            with self.subTest(paragraph_size=paragraph_size):
                paragraph = "x" * paragraph_size
                document = heading_prefix + paragraph

                with patch.object(rag_service, "MAX_CHUNK_SIZE", 40):
                    chunks = self.service.split_knowledge_base(document)

                self.assertTrue(all(len(chunk) <= 40 for chunk in chunks))
                self.assertTrue(all(chunk.startswith(heading_prefix) for chunk in chunks))
                reconstructed_paragraph = "".join(
                    chunk[len(heading_prefix):]
                    for chunk in chunks
                )
                self.assertEqual(reconstructed_paragraph, paragraph)
    def test_limit_smaller_than_heading_keeps_all_section_text_bounded(self):
        document = "1. LONG SECTION\n\nA paragraph that must remain intact."

        with patch.object(rag_service, "MAX_CHUNK_SIZE", 8):
            chunks = self.service.split_knowledge_base(document)

        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 8 for chunk in chunks))
        self.assertEqual("".join(chunks), document)
    def test_embedding_and_index_construction_use_fake_components(self):
        self.write_document(self.ranking_document())
        model, model_factory, index_factory = self.fake_components()

        with model_factory as create_model, index_factory as create_index:
            self.service.build_vector_index()

        create_model.assert_called_once_with(rag_service.EMBEDDING_MODEL)
        create_index.assert_called_once_with(2)
        self.assertIs(self.service.model, model)
        self.assertIsInstance(self.service.index, FakeFlatIP)
        self.assertEqual(self.service.index.vectors.shape[0], 3)
        self.assertEqual(len(model.encode_calls), 1)
        self.assertTrue(model.encode_calls[0][1]["normalize_embeddings"])

    def test_semantic_ranking_and_similarity_threshold_filtering(self):
        self.write_document(self.ranking_document())
        _model, model_factory, index_factory = self.fake_components()

        with model_factory, index_factory:
            results = self.service.retrieve("refund question", top_k=3)

        self.assertEqual(len(results), 1)
        self.assertIn("REFUND POLICY", results[0]["text"])
        self.assertGreaterEqual(
            results[0]["score"],
            rag_service.SIMILARITY_THRESHOLD,
        )
        self.assertGreater(results[0]["score"], 0.9)

    def test_top_k_limits_search_results(self):
        self.write_document(
            "1. REFUND POLICY\n\nRefund information.\n\n"
            "2. REFUND REQUEST\n\nRefund request details.\n\n"
            "3. REFUND STATUS\n\nRefund status information."
        )
        _model, model_factory, index_factory = self.fake_components()

        with model_factory, index_factory:
            results = self.service.retrieve("refund question", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(self.service.index.search_calls[-1][1], 2)

    def test_empty_query_returns_without_loading_model_or_index(self):
        self.write_document(self.ranking_document())
        _model, model_factory, index_factory = self.fake_components()

        with model_factory as create_model, index_factory as create_index:
            self.assertEqual(self.service.retrieve("  "), [])
            self.assertEqual(self.service.retrieve(None), [])

        create_model.assert_not_called()
        create_index.assert_not_called()
        self.assertIsNone(self.service.index)

    def test_no_relevant_results_returns_empty_list(self):
        self.write_document(self.ranking_document())
        _model, model_factory, index_factory = self.fake_components()

        with model_factory, index_factory:
            results = self.service.retrieve("unrelated topic", top_k=3)

        self.assertEqual(results, [])

    def test_context_assembles_relevant_chunks_in_rank_order(self):
        self.write_document(
            "1. REFUND POLICY\n\nRefund policy details.\n\n"
            "2. REFUND REQUEST\n\nRefund request details.\n\n"
            "3. SHIPPING\n\nShipping details."
        )
        _model, model_factory, index_factory = self.fake_components()

        with model_factory, index_factory:
            context = self.service.get_context("refund question", top_k=3)

        self.assertEqual(
            context,
            "1. REFUND POLICY\n\nRefund policy details.\n\n"
            "2. REFUND REQUEST\n\nRefund request details.",
        )

    def test_index_and_embedding_model_are_cached_for_unchanged_file(self):
        self.write_document(self.ranking_document())
        _model, model_factory, index_factory = self.fake_components()

        with model_factory as create_model, index_factory as create_index:
            first_results = self.service.retrieve("refund question")
            first_index = self.service.index
            second_results = self.service.retrieve("shipping question")

        create_model.assert_called_once_with(rag_service.EMBEDDING_MODEL)
        create_index.assert_called_once_with(2)
        self.assertIs(self.service.index, first_index)
        self.assertIn("REFUND POLICY", first_results[0]["text"])
        self.assertIn("SHIPPING", second_results[0]["text"])

    def test_changed_file_rebuilds_chunks_and_index(self):
        self.write_document("1. REFUND POLICY\n\nOld refund information.")
        _model, model_factory, index_factory = self.fake_components()

        def deterministic_mtime(path):
            contents = Path(path).read_text(encoding="utf-8")
            return 1.0 if contents.startswith("1. REFUND") else 2.0

        with model_factory as create_model, index_factory as create_index, patch.object(
            rag_service.os.path,
            "getmtime",
            side_effect=deterministic_mtime,
        ):
            self.service.retrieve("refund question")
            old_index = self.service.index
            self.write_document("1. SHIPPING\n\nNew shipping information.")
            results = self.service.retrieve("shipping question")

        create_model.assert_called_once_with(rag_service.EMBEDDING_MODEL)
        self.assertEqual(create_index.call_count, 2)
        self.assertIsNot(self.service.index, old_index)
        self.assertIn("New shipping information.", self.service.chunks[0])
        self.assertIn("SHIPPING", results[0]["text"])

    def test_main_retrieval_wrapper_returns_empty_context_on_error(self):
        import main

        with patch.object(
            rag_service,
            "get_knowledge_context",
            side_effect=RuntimeError("fake retrieval failure"),
        ), patch.object(main.logger, "exception") as log_exception:
            context = main.retrieve_knowledge_context("refund question")

        self.assertEqual(context, "")
        log_exception.assert_called_once()


class RAGRequestGatingTests(unittest.TestCase):
    def setUp(self):
        import main

        self.main = main

    def classification(self, category):
        return self.main.CustomerClassification(
            category=category,
            reason="Deterministic test classification.",
            missing_information=[],
        )

    def test_refund_policy_question_invokes_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
            return_value="Refund policy context.",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "What is the refund policy?",
                self.classification("refund"),
            )

        self.assertEqual(context, "Refund policy context.")
        retrieve.assert_called_once_with("What is the refund policy?")

    def test_cancellation_policy_question_invokes_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
            return_value="Cancellation policy context.",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "What is the cancellation policy?",
                self.classification("cancellation"),
            )

        self.assertEqual(context, "Cancellation policy context.")
        retrieve.assert_called_once_with("What is the cancellation policy?")

    def test_general_faq_question_invokes_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
            return_value="Returns FAQ context.",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "How can I return an item?",
                self.classification("other"),
            )

        self.assertEqual(context, "Returns FAQ context.")
        retrieve.assert_called_once_with("How can I return an item?")

    def test_order_status_request_skips_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "What is the status of my order?",
                self.classification("order_status"),
            )

        self.assertEqual(context, "")
        retrieve.assert_not_called()

    def test_shipment_tracking_request_skips_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "Where is my package? I want to track my shipment.",
                self.classification("order_status"),
            )

        self.assertEqual(context, "")
        retrieve.assert_not_called()

    def test_customer_order_retrieval_request_skips_rag(self):
        with patch.object(
            self.main,
            "retrieve_knowledge_context",
        ) as retrieve:
            context = self.main.retrieve_knowledge_context_for_request(
                "Show me all of my orders.",
                self.classification("order_status"),
            )

        self.assertEqual(context, "")
        retrieve.assert_not_called()


class RAGEvaluationTests(unittest.TestCase):
    def test_actual_faq_headings_produce_distinct_section_chunks(self):
        knowledge_file = (
            Path(__file__).resolve().parent
            / "knowledge_base"
            / "customer_support_faq.txt"
        )
        text = knowledge_file.read_text(encoding="utf-8")
        chunks = rag_service.RAGService().split_knowledge_base(text)

        for section_id in EvaluationEmbeddingModel.SECTION_IDS:
            with self.subTest(section=section_id):
                matching_chunks = [
                    chunk for chunk in chunks if section_id in chunk
                ]
                self.assertEqual(len(matching_chunks), 1)

    def test_recall_at_k_and_mrr_are_calculated_from_retrieval_ranks(self):
        cases = (
            {"query": "first", "expected_section": "TARGET A"},
            {"query": "missing", "expected_section": "TARGET B"},
            {"query": "third", "expected_section": "TARGET C"},
        )
        rankings = {
            "first": [{"text": "wrong"}, {"text": "TARGET A"}],
            "missing": [{"text": "unrelated"}],
            "third": [{"text": "TARGET C"}],
        }

        report = rag_evaluation.evaluate_retrieval(
            lambda query, top_k: rankings[query],
            test_cases=cases,
            top_k=3,
        )

        self.assertEqual(report["query_count"], 3)
        self.assertAlmostEqual(report["recall_at_k"], 2 / 3)
        self.assertAlmostEqual(report["mrr"], 0.5)
        self.assertEqual(
            [result["relevant_rank"] for result in report["results"]],
            [2, None, 1],
        )

    def test_actual_faq_dataset_runs_with_fake_embeddings_and_index(self):
        knowledge_file = (
            Path(__file__).resolve().parent
            / "knowledge_base"
            / "customer_support_faq.txt"
        )
        service = rag_service.RAGService()

        with patch.object(
            rag_service,
            "KNOWLEDGE_FILE",
            knowledge_file,
        ), patch.object(
            rag_service,
            "SentenceTransformer",
            return_value=EvaluationEmbeddingModel(),
        ), patch.object(
            rag_service.faiss,
            "IndexFlatIP",
            side_effect=FakeFlatIP,
        ):
            report = rag_evaluation.evaluate_retrieval(service.retrieve)

        self.assertEqual(report["query_count"], 7)
        self.assertEqual(report["recall_at_k"], 1.0)
        self.assertEqual(report["mrr"], 1.0)
        self.assertTrue(all(
            result["relevant_rank"] == 1
            for result in report["results"]
        ))


class RAGGroundingTests(unittest.TestCase):
    def setUp(self):
        import main

        self.main = main

    def classification(self, category="other"):
        return self.main.CustomerClassification(
            category=category,
            reason="Deterministic grounding test classification.",
            missing_information=[],
        )

    def test_retrieved_context_is_passed_to_knowledge_response(self):
        message = "How can I return an item?"
        context = "5. RETURNS\n\nReturn processing is not supported."
        with patch.object(
            self.main,
            "classify_customer_message",
            return_value=self.classification(),
        ), patch.object(
            self.main,
            "retrieve_knowledge_context",
            return_value=context,
        ), patch.object(
            self.main,
            "generate_knowledge_response",
            return_value="Return processing is not supported.",
        ) as respond, patch.object(
            self.main,
            "create_agent_plan",
        ) as create_plan:
            result = self.main.process_customer_message(
                message,
                customer_unique_id="customer-a",
            )

        respond.assert_called_once_with(
            message,
            context,
            conversation_context=self.main.build_conversation_context(
                [],
                message,
            ),
        )
        create_plan.assert_not_called()
        self.assertEqual(
            result["final_response"],
            "Return processing is not supported.",
        )

    def test_nonanswer_context_uses_grounded_knowledge_prompt(self):
        message = "What is the deadline for returning a product?"
        context = "6. CUSTOMER DATA AND PRIVACY\n\nCustomers access own orders."
        abstention = (
            "The available FAQ does not contain enough information "
            "to answer that question."
        )
        with patch.object(
            self.main,
            "generate_knowledge_response_with_gemini",
            return_value=abstention,
        ) as generate:
            response = self.main.generate_knowledge_response(message, context)

        generate.assert_called_once_with(message, context, None)
        self.assertIn("Do not invent policies", self.main.KNOWLEDGE_RESPONSE_PROMPT)
        self.assertIn(
            "FAQ does not contain enough information",
            self.main.KNOWLEDGE_RESPONSE_PROMPT,
        )
        self.assertEqual(response, abstention)

    def test_empty_retrieval_abstains_for_unsupported_policy_question(self):
        message = "What is the deadline for returning a product?"
        with patch.object(
            self.main,
            "classify_customer_message",
            return_value=self.classification(),
        ), patch.object(
            self.main,
            "retrieve_knowledge_context",
            return_value="",
        ), patch.object(
            self.main,
            "create_agent_plan",
        ) as create_plan, patch.object(
            self.main,
            "make_agent_decision",
        ) as make_decision:
            result = self.main.process_customer_message(
                message,
                customer_unique_id="customer-a",
            )

        self.assertIn("couldn't find enough information", result["final_response"])
        self.assertIn("accurately", result["final_response"])
        create_plan.assert_not_called()
        make_decision.assert_not_called()

    def test_retrieval_exception_degrades_to_grounded_abstention(self):
        message = "What is the deadline for returning a product?"
        with patch.object(
            self.main,
            "classify_customer_message",
            return_value=self.classification(),
        ), patch.object(
            rag_service,
            "get_knowledge_context",
            side_effect=RuntimeError("deterministic retrieval failure"),
        ), patch.object(
            self.main.logger,
            "exception",
        ) as log_exception:
            result = self.main.process_customer_message(
                message,
                customer_unique_id="customer-a",
            )

        self.assertIn("couldn't find enough information", result["final_response"])
        log_exception.assert_called_once()

    def test_order_status_keeps_tool_flow_without_rag(self):
        message = "Show me all of my orders."
        react_result = {
            "status": "completed",
            "iterations": 1,
            "observations": [{
                "success": True,
                "tool_name": "get_customer_orders",
                "result": [{"order_id": "a" * 32}],
            }],
            "final_action": "respond",
            "decision": {"action": "respond"},
        }
        with patch.object(
            self.main,
            "classify_customer_message",
            return_value=self.classification("order_status"),
        ), patch.object(
            self.main,
            "retrieve_knowledge_context",
        ) as retrieve, patch.object(
            self.main,
            "create_agent_plan",
            return_value=None,
        ), patch.object(
            self.main,
            "make_agent_decision",
            return_value=self.main.AgentDecision(
                action="call_tool",
                reason="Retrieve customer orders.",
                required_information=[],
                tool_name="get_customer_orders",
                confirmation_required=False,
            ),
        ), patch.object(
            self.main,
            "run_customer_react",
            return_value=(react_result, None),
        ) as run_react, patch.object(
            self.main,
            "generate_final_response",
            return_value="Here are your orders.",
        ):
            result = self.main.process_customer_message(
                message,
                customer_unique_id="customer-a",
            )

        retrieve.assert_not_called()
        run_react.assert_called_once()
        self.assertEqual(result["final_response"], "Here are your orders.")



if __name__ == "__main__":
    unittest.main()
