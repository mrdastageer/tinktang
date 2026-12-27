"""
Unit Tests for ThinkTank Agents

Tests agent initialization, role definitions, and basic functionality.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class TestAgentCreation(unittest.TestCase):
    """Test suite for agent factory functions."""

    def setUp(self):
        """Set up mock LLM for testing."""
        # Create a simple mock LLM that will work with CrewAI Agent
        # CrewAI Agent expects llm to be either a string or a BaseLLM instance
        # We'll use a simple string for testing
        self.mock_llm = "test-model"

    def test_planner_agent_creation(self):
        """Test planner agent can be instantiated with correct role."""
        from agents.planner import create_planner_agent

        agent = create_planner_agent(self.mock_llm)
        self.assertIsNotNone(agent)
        self.assertEqual(agent.role, "Strategic Planner")
        self.assertIn("strategist", agent.backstory.lower())

    def test_researcher_agent_creation(self):
        """Test researcher agent can be instantiated with correct role."""
        from agents.researcher import create_researcher_agent

        agent = create_researcher_agent(self.mock_llm)
        self.assertIsNotNone(agent)
        self.assertEqual(agent.role, "Research Specialist")
        self.assertIn("research", agent.backstory.lower())

    def test_executor_agent_creation(self):
        """Test executor agent can be instantiated with correct role."""
        from agents.executor import create_executor_agent

        agent = create_executor_agent(self.mock_llm)
        self.assertIsNotNone(agent)
        self.assertEqual(agent.role, "Content Executor")
        self.assertIn("writer", agent.backstory.lower())

    def test_critic_agent_creation(self):
        """Test critic agent can be instantiated with correct role."""
        from agents.critic import create_critic_agent

        agent = create_critic_agent(self.mock_llm)
        self.assertIsNotNone(agent)
        self.assertEqual(agent.role, "Quality Critic")
        self.assertIn("quality", agent.backstory.lower())

    def test_orchestrator_agent_creation(self):
        """Test orchestrator agent can be instantiated with correct role."""
        from agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(self.mock_llm)
        self.assertIsNotNone(agent)
        self.assertEqual(agent.role, "Orchestrator")
        self.assertIn("synthesize", agent.backstory.lower())
        self.assertEqual(agent.max_iter, 1)

    def test_quick_response_agent_creation(self):
        """Test the lightweight social-response agent can be instantiated."""
        from agents.quick_response import create_quick_response_agent

        agent = create_quick_response_agent(self.mock_llm)
        self.assertEqual(agent.role, "Direct Response Assistant")
        self.assertFalse(agent.allow_delegation)
        self.assertEqual(agent.max_iter, 1)
        self.assertIn("never return the request itself", agent.goal)
        self.assertIn("Never copy, quote, or merely rephrase", agent.backstory)
        self.assertIn("say you are ThinkTank", agent.backstory)

    def test_analyst_agent_creation(self):
        from agents.analyst import create_analyst_agent

        agent = create_analyst_agent(self.mock_llm)
        self.assertEqual(agent.role, "Data and Visual Analyst")
        self.assertIn("never invent", agent.backstory.lower())

    def test_quick_response_task_requires_answer_instead_of_echo(self):
        from agents.quick_response import create_quick_response_agent
        from tasks.task_definitions import create_quick_response_task

        query = "What is 2 + 2?"
        task = create_quick_response_task(
            create_quick_response_agent(self.mock_llm),
            query,
        )

        self.assertIn("<user_request>", task.description)
        self.assertIn(query, task.description)
        self.assertIn("Do not repeat, quote, or", task.description)
        self.assertIn("I'm ThinkTank, the AI assistant in this app.", task.description)
        self.assertIn("not a copy of the user's request", task.expected_output)

    def test_orchestration_task_uses_approved_draft_without_repeating_research(self):
        from agents.orchestrator import create_orchestrator_agent
        from tasks.task_definitions import create_orchestration_task

        task = create_orchestration_task(
            create_orchestrator_agent(self.mock_llm),
            "The reviewed answer is accurate.",
            query="Summarize the result.",
            critique="No corrections needed.",
            chart_spec={"type": "bar"},
        )

        self.assertIn("The reviewed answer is accurate.", task.description)
        self.assertIn("No corrections needed.", task.description)
        self.assertIn("Do not redo research or planning.", task.description)
        self.assertNotIn("Research and evidence:", task.description)
        self.assertIn('"type": "bar"', task.description)

    def test_all_agents_unique_roles(self):
        """Verify all agents have unique role identifiers."""
        from agents.planner import create_planner_agent
        from agents.researcher import create_researcher_agent
        from agents.executor import create_executor_agent
        from agents.critic import create_critic_agent
        from agents.orchestrator import create_orchestrator_agent
        from agents.analyst import create_analyst_agent

        agents = [
            create_planner_agent(self.mock_llm),
            create_researcher_agent(self.mock_llm),
            create_executor_agent(self.mock_llm),
            create_critic_agent(self.mock_llm),
            create_orchestrator_agent(self.mock_llm),
            create_analyst_agent(self.mock_llm),
        ]

        roles = [agent.role for agent in agents]
        self.assertEqual(len(roles), len(set(roles)), "All agent roles should be unique")


class TestScoreExtraction(unittest.TestCase):
    """Test suite for critic score parsing logic."""

    def test_extract_standard_score(self):
        """Test standard 'Overall Score: X' format."""
        from main import ThinkTank

        tt = ThinkTank()
        critique = "This is good work.\n\nOverall Score: 8.5\n\nStrengths: Clear and concise."
        score = tt._extract_score(critique)
        self.assertEqual(score, 8.5)

    def test_extract_fraction_score(self):
        """Test 'X/10' fraction format."""
        from main import ThinkTank

        tt = ThinkTank()
        critique = "Quality rating: 7.8/10"
        score = tt._extract_score(critique)
        self.assertEqual(score, 7.8)

    def test_extract_with_noise(self):
        """Test extraction from noisy text."""
        from main import ThinkTank

        tt = ThinkTank()
        critique = "Here's my evaluation...\nScore: 9.2 out of 10\nThis draft is excellent."
        score = tt._extract_score(critique)
        self.assertEqual(score, 9.2)

    def test_extract_default_fallback(self):
        """Test fallback to default when no score found."""
        from main import ThinkTank

        tt = ThinkTank()
        critique = "This is a critique with no numbers."
        score = tt._extract_score(critique)
        self.assertEqual(score, 5.0)  # Default fallback score


class TestSmallTalkRouting(unittest.TestCase):
    """Test task triage and the one-agent fast path."""

    def test_retries_http_503_and_returns_successful_response(self):
        from google.genai.errors import APIError
        from main import _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = [
            APIError(503, {"error": {"message": "Service unavailable"}}),
            "response",
        ]

        with patch("main.time.sleep") as sleep:
            result = _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(result, "response")
        self.assertEqual(crew.kickoff.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_retries_transient_provider_connection_error(self):
        from main import _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = [
            ConnectionError("Failed to connect to OpenAI API: Connection error."),
            "response",
        ]

        with patch("main.time.sleep") as sleep:
            result = _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(result, "response")
        self.assertEqual(crew.kickoff.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_retries_dns_resolution_failures(self):
        from main import _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = [
            RuntimeError("[Errno 11001] getaddrinfo failed"),
            "response",
        ]

        with patch("main.time.sleep") as sleep:
            result = _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(result, "response")
        self.assertEqual(crew.kickoff.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_exhausted_dns_failures_report_provider_connectivity_error(self):
        import socket
        from main import _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = socket.gaierror(11001, "getaddrinfo failed")

        with patch("main.time.sleep"):
            with self.assertRaisesRegex(ConnectionError, "DNS/proxy settings"):
                _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(crew.kickoff.call_count, 3)

    def test_retries_empty_llm_responses_and_reports_exhaustion_as_processing_error(self):
        from main import _EMPTY_LLM_RESPONSE_ERROR, _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = [
            ValueError(_EMPTY_LLM_RESPONSE_ERROR),
            "response",
        ]

        with patch("main.time.sleep") as sleep:
            result = _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(result, "response")
        self.assertEqual(crew.kickoff.call_count, 2)
        sleep.assert_called_once_with(1)

        crew.kickoff.side_effect = ValueError(_EMPTY_LLM_RESPONSE_ERROR)
        with patch("main.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "empty response after retries"):
                _kickoff_with_transient_retry(crew, "Quick response")

        self.assertEqual(crew.kickoff.call_count, 5)

    def test_does_not_retry_non_503_errors(self):
        from google.genai.errors import APIError
        from main import _kickoff_with_transient_retry

        crew = MagicMock()
        crew.kickoff.side_effect = APIError(400, {"error": {"message": "Bad request"}})

        with patch("main.time.sleep") as sleep:
            with self.assertRaises(APIError):
                _kickoff_with_transient_retry(crew, "Quick response")

        crew.kickoff.assert_called_once()
        sleep.assert_not_called()

    def test_simple_requests_use_quick_response_and_complex_requests_use_full_pipeline(self):
        from main import requires_full_pipeline

        simple_queries = (
            "hi",
            "hiii",
            "heyyy",
            "Hello!",
            "How are you?",
            "What is 2 + 2?",
            "What is your name?",
            "Who are you?",
            "Define photosynthesis in one sentence",
            "Explain how binary search works",
            "Explain how photosynthesis works and give an example",
            "How does a DNS cache work?",
            "Write a short birthday message",
            "Thanks!",
        )
        for query in simple_queries:
            with self.subTest(query=query):
                self.assertFalse(requires_full_pipeline(query))

        complex_queries = (
            "Compare these two laptops and evaluate which is better for students",
            "Research renewable energy and provide sources",
            "Explain binary search with a detailed step-by-step example",
            "Design a web application architecture with an API and database",
            "Plot these data values: A 10 and B 20",
            "Plan a three-day trip with a detailed daily itinerary",
            "Generate an Instagram Canva for SSSE college Tumakuru department fest",
            "1. Research the issue\n2. Compare alternatives\n3. Recommend a solution",
            "Explain the options, then calculate the cost and write a recommendation",
            "Compare population in this table:\n\n| City | Population |\n| --- | ---: |\n| North | 100 |\n| South | 200 |",
        )
        for query in complex_queries:
            with self.subTest(query=query):
                self.assertTrue(requires_full_pipeline(query))

        self.assertFalse(requires_full_pipeline(""))
        self.assertTrue(requires_full_pipeline("What is 2 + 2?", {"rows": []}))

    def test_simple_query_runs_only_the_quick_response_agent(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.quick_response_agent = MagicMock()
        progress_events = []
        with patch("main.Crew") as crew_factory, \
                patch("main.create_quick_response_task", return_value="quick-task") as task_factory, \
                patch("main.create_planning_task") as planning_factory:
            crew_factory.return_value.kickoff.return_value = "Hello!"
            result = thinktank.process_query("Hi", progress_callback=progress_events.append)

        self.assertEqual(result.final_output, "Hello!")
        self.assertGreater(result.elapsed_seconds, 0)
        self.assertEqual(
            [(event["stage"], event["status"]) for event in progress_events],
            [("Quick response", "running"), ("Quick response", "completed")],
        )
        task_factory.assert_called_once_with(thinktank.quick_response_agent, "Hi")
        crew_factory.assert_called_once()
        planning_factory.assert_not_called()

    def test_graph_request_detection_avoids_explanatory_chart_questions(self):
        from main import _graph_requested

        self.assertTrue(_graph_requested("Create a chart for these values"))
        self.assertTrue(_graph_requested("Graph these results"))
        self.assertFalse(_graph_requested("How do I read a chart?"))

    def test_identity_questions_return_thinktank_without_calling_the_model(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        expected = "I'm ThinkTank, the AI assistant in this app."
        with patch("main.Crew") as crew_factory:
            for query in ("What's your name?", "Who are you?", "wht is ur name"):
                with self.subTest(query=query):
                    result = thinktank.process_query(query)
                    self.assertEqual(result.final_output, expected)

        crew_factory.assert_not_called()

    def test_critic_approval_still_runs_the_orchestrator(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.planner = MagicMock()
        thinktank.researcher = MagicMock()
        thinktank.executor = MagicMock()
        thinktank.critic = MagicMock()
        thinktank.orchestrator = MagicMock()
        thinktank.analyst = MagicMock()
        thinktank.quick_response_agent = MagicMock()
        crew_results = [
            "plan",
            "research",
            "draft",
            "Overall Score: 9/10",
            "orchestrated answer",
        ]
        orchestration_task_factory = MagicMock()

        with patch("main.Crew") as crew_factory, \
                patch("main.create_planning_task"), \
                patch("main.create_research_task"), \
                patch("main.create_execution_task"), \
                patch("main.create_analysis_task"), \
                patch("main.create_critique_task"), \
                patch("main.create_orchestration_task", orchestration_task_factory):
            crew_factory.return_value.kickoff.side_effect = crew_results
            result = thinktank.process_query("Research, compare, and recommend the best option with evidence")

        self.assertEqual(crew_factory.call_count, 5)
        self.assertEqual(result.final_output, "orchestrated answer")
        orchestration_task_factory.assert_called_once()
        self.assertGreater(result.elapsed_seconds, 0)

    def test_pipeline_passes_context_and_review_feedback_between_agents(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.planner = MagicMock()
        thinktank.researcher = MagicMock()
        thinktank.executor = MagicMock()
        thinktank.critic = MagicMock()
        thinktank.orchestrator = MagicMock()
        thinktank.analyst = MagicMock()
        thinktank.quick_response_agent = MagicMock()
        query = "Research and compare two options, then recommend one with evidence"

        with patch("main.Crew") as crew_factory, \
                patch("main.create_planning_task", return_value="planning-task"), \
                patch("main.create_research_task", return_value="research-task") as research_task_factory, \
                patch("main.create_execution_task", return_value="execution-task") as execution_task_factory, \
                patch("main.create_analysis_task") as analysis_task_factory, \
                patch("main.create_critique_task", return_value="critique-task") as critique_task_factory, \
                patch("main.create_orchestration_task", return_value="orchestration-task") as orchestration_task_factory:
            crew_factory.return_value.kickoff.side_effect = [
                "plan findings",
                "research findings",
                "first draft",
                "Overall Score: 4/10",
                "revised draft",
                "Overall Score: 8/10",
                "orchestrated answer",
            ]
            result = thinktank.process_query(query)

        self.assertEqual(result.final_output, "orchestrated answer")
        self.assertEqual(research_task_factory.call_args.args[2], query)
        revised_call = execution_task_factory.call_args_list[1]
        self.assertEqual(revised_call.kwargs["previous_draft"], "first draft")
        self.assertEqual(revised_call.kwargs["critique"], "Overall Score: 4/10")
        self.assertEqual(critique_task_factory.call_args.kwargs["query"], query)
        self.assertEqual(critique_task_factory.call_args.kwargs["research"], "research findings")
        orchestration_task_factory.assert_called_once()
        analysis_task_factory.assert_not_called()

    def test_orchestrator_remains_as_fallback_when_critique_does_not_approve(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.planner = MagicMock()
        thinktank.researcher = MagicMock()
        thinktank.executor = MagicMock()
        thinktank.critic = MagicMock()
        thinktank.orchestrator = MagicMock()
        thinktank.analyst = MagicMock()
        thinktank.quick_response_agent = MagicMock()
        query = "Research and compare two options, then recommend one with evidence"

        with patch("main.Crew") as crew_factory, \
                patch("main.create_planning_task"), \
                patch("main.create_research_task"), \
                patch("main.create_execution_task"), \
                patch("main.create_analysis_task") as analysis_task_factory, \
                patch("main.create_critique_task"), \
                patch("main.create_orchestration_task", return_value="orchestration-task") as orchestration_task_factory:
            crew_factory.return_value.kickoff.side_effect = [
                "plan",
                "research",
                "draft one",
                "Overall Score: 4/10",
                "draft two",
                "Overall Score: 5/10",
                "orchestrated answer",
            ]
            result = thinktank.process_query(query)

        self.assertEqual(result.final_output, "orchestrated answer")
        orchestration_task_factory.assert_called_once()
        analysis_task_factory.assert_not_called()

    def test_visual_analysis_builds_chart_from_supplied_dataset(self):
        from main import ThinkTank
        from utils.chart_data import extract_dataset

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.analyst = MagicMock()
        dataset = extract_dataset(
            "Compare monthly sales",
            "Month,Sales (USD)\nJan,$10\nFeb,$15\n",
        )
        analysis = (
            '{"chart":{"type":"line","title":"Monthly sales",'
            '"x_key":"Month","y_keys":["Sales (USD)"],'
            '"explanation":"Sales rose."},'
            '"illustration":null,"chart_message":null}'
        )
        crew = MagicMock()
        crew.kickoff.return_value = analysis

        with patch("main.Crew", return_value=crew), \
                patch("main.create_analysis_task", return_value="analysis-task"):
            chart, illustration, visual_message = thinktank._analyze_visuals(
                "draft",
                "Show monthly sales",
                dataset,
                lambda stage, stage_crew: stage_crew.kickoff(),
            )

        self.assertEqual(chart["type"], "line")
        self.assertEqual(chart["datasets"][0]["data"], [10.0, 15.0])
        self.assertIsNone(illustration)
        self.assertIsNone(visual_message)

    def test_graph_request_without_data_explains_what_is_needed(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.planner = MagicMock()
        thinktank.researcher = MagicMock()
        thinktank.executor = MagicMock()
        thinktank.critic = MagicMock()
        thinktank.orchestrator = MagicMock()
        thinktank.analyst = MagicMock()
        thinktank.quick_response_agent = MagicMock()

        with patch("main.Crew") as crew_factory, \
                patch("main.create_planning_task"), \
                patch("main.create_research_task"), \
                patch("main.create_execution_task"), \
                patch("main.create_analysis_task") as analysis_task_factory, \
                patch("main.create_critique_task"), \
                patch("main.create_orchestration_task"):
            crew_factory.return_value.kickoff.side_effect = [
                "plan",
                "research",
                "draft",
                "Overall Score: 9/10",
                "orchestrated answer",
            ]
            result = thinktank.process_query("Research this topic and create a graph")

        self.assertIn("no numerical dataset was supplied", result.visual_message)
        analysis_task_factory.assert_not_called()

    def test_complex_query_rejects_empty_final_model_response(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.planner = MagicMock()
        thinktank.researcher = MagicMock()
        thinktank.executor = MagicMock()
        thinktank.critic = MagicMock()
        thinktank.orchestrator = MagicMock()
        thinktank.analyst = MagicMock()
        thinktank.quick_response_agent = MagicMock()

        with patch("main.Crew") as crew_factory, \
                patch("main.create_planning_task"), \
                patch("main.create_research_task"), \
                patch("main.create_execution_task"), \
                patch("main.create_analysis_task") as analysis_task_factory, \
                patch("main.create_critique_task"), \
                patch("main.create_orchestration_task"):
            crew_factory.return_value.kickoff.side_effect = [
                "plan",
                "research",
                None,
                "Overall Score: 9/10",
                None,
            ]
            with self.assertRaisesRegex(RuntimeError, "model returned an empty response"):
                thinktank.process_query("Research, compare, and recommend the best option with evidence")
        analysis_task_factory.assert_not_called()


class TestPerAgentModelConfig(unittest.TestCase):
    """Test per-agent model overrides."""

    def test_agent_model_override_preserves_its_provider(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.provider = "google-gemini"
        thinktank.model = "gemini-3.1-flash-lite"
        thinktank.agent_models = thinktank._normalize_agent_models(
            {
                "planner": {
                    "provider": "nvidia-nim",
                    "model_name": "nvidia/nemotron-3.5-lightning-30b-a3b",
                }
            },
            default_provider=thinktank.provider,
        )

        self.assertEqual(
            thinktank._resolve_agent_model("planner"),
            ("nvidia-nim", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        )

    def test_reuses_same_llm_instance_for_shared_default_model(self):
        """Multiple calls with the same provider/model should reuse a cached LLM client."""
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.provider = "google-gemini"
        thinktank.model = "gemini-1.5-flash"
        thinktank.api_key = "AIzaabcdefghijklmnopqrstuvwxyz1234567890"
        thinktank.agent_models = {}

        with patch("main.LLM") as llm_factory:
            first = thinktank._init_llm_for_model("google-gemini", "gemini-1.5-flash", "AIzaabcdefghijklmnopqrstuvwxyz1234567890")
            second = thinktank._init_llm_for_model("google-gemini", "gemini-1.5-flash", "AIzaabcdefghijklmnopqrstuvwxyz1234567890")
            third = thinktank._init_llm_for_model("google-gemini", "gemini-1.5-flash", "AIzaabcdefghijklmnopqrstuvwxyz1234567890")

        self.assertEqual(llm_factory.call_count, 1)
        self.assertIs(first, second)
        self.assertIs(second, third)

    def test_agent_models_can_be_configured_independently(self):
        from main import ThinkTank

        def fake_agent_factory(llm):
            return SimpleNamespace(llm=SimpleNamespace(model=llm))

        with patch.object(
            ThinkTank,
            "_init_llm_for_model",
            side_effect=lambda provider, model_name, api_key=None: f"{provider}:{model_name}",
        ) as llm_factory, patch.object(
            ThinkTank,
            "AGENT_FACTORY_MAP",
            {name: fake_agent_factory for name in ThinkTank.AGENT_FACTORY_MAP},
        ):
            thinktank = ThinkTank(
                provider="google-gemini",
                model_name="gemini-1.5-flash",
                api_key="AIzaabcdefghijklmnopqrstuvwxyz1234567890",
                agent_models={
                    "planner": "gemini-2.0-flash",
                    "researcher": "gemini-1.5-pro",
                },
            )

        factory_models = {call.args[1] for call in llm_factory.call_args_list}
        self.assertIn("gemini-2.0-flash", factory_models)
        self.assertIn("gemini-1.5-pro", factory_models)
        self.assertIn("gemini-1.5-flash", factory_models)
        self.assertIn("gemini-2.0-flash", str(thinktank.planner.llm.model))
        self.assertIn("gemini-1.5-pro", str(thinktank.researcher.llm.model))
        self.assertIn("gemini-1.5-flash", str(thinktank.executor.llm.model))


class TestFirestoreQueryRecord(unittest.TestCase):
    """Test suite for query persistence payload generation."""

    def test_saves_query_and_result_in_one_firestore_batch(self):
        from web_app import save_query_result_to_firestore

        client = MagicMock()
        batch = client.batch.return_value
        with patch("web_app.Config.FIREBASE_PROJECT_ID", "thinktank-test"), \
                patch("web_app.Config.FIRESTORE_DATABASE_ID", "(default)"), \
                patch("web_app.ensure_firebase_admin_app", return_value=object()), \
                patch("firebase_admin.firestore.client", return_value=client):
            record = save_query_result_to_firestore(
                "user-1",
                "Explain the result",
                "google-gemini",
                "gemini-3.1-flash-lite",
                {"final_output": "A concise answer.", "success": True},
            )

        self.assertEqual(batch.set.call_count, 2)
        batch.commit.assert_called_once_with()
        self.assertEqual(record["query"], "Explain the result")

    def test_build_query_record_generates_unique_ids(self):
        """Each saved query and result should keep separate identifiers."""
        from web_app import build_query_record

        record_a = build_query_record(
            "Explain multi-agent systems",
            "google-gemini",
            "gemini-1.5-flash",
            {"final_output": "Answer A", "final_score": 8.5, "revision_count": 1, "success": True},
        )
        record_b = build_query_record(
            "Explain multi-agent systems",
            "google-gemini",
            "gemini-1.5-flash",
            {"final_output": "Answer B", "final_score": 9.6, "revision_count": 0, "success": True},
        )

        self.assertNotEqual(record_a["query_id"], record_b["query_id"])
        self.assertNotEqual(record_a["result_id"], record_b["result_id"])
        self.assertNotEqual(record_a["query_id"], record_a["result_id"])
        self.assertEqual(record_a["query"], "Explain multi-agent systems")
        self.assertEqual(record_a["result"]["final_output"], "Answer A")

    def test_visual_payload_is_persisted_with_query_result(self):
        from web_app import build_query_record, build_history_entry

        chart = {"version": 1, "type": "line", "title": "Sales"}
        image = {"image_id": "a" * 32, "image_url": "/api/images/" + "a" * 32}
        record = build_query_record(
            "Compare monthly sales",
            "google-gemini",
            "gemini-3.1-flash-lite",
            {
                "final_output": "Sales increased.",
                "chart": chart,
                "generated_image": image,
                "image_error": None,
                "visual_message": None,
            },
        )

        self.assertEqual(record["result"]["chart"], chart)
        self.assertEqual(record["result"]["generated_image"], image)
        self.assertEqual(build_history_entry(record)["chart"], chart)
        self.assertEqual(build_history_entry(record)["generated_image"], image)


class TestHistoryPayload(unittest.TestCase):
    """Test suite for the user query history payload."""

    def test_html_template_includes_download_button(self):
        """The completed results view should expose a download action."""
        import web_app

        self.assertIn('id="downloadResultBtn"', web_app.HTML_TEMPLATE)
        self.assertIn('id="scoreMetricCard"', web_app.HTML_TEMPLATE)
        self.assertIn('id="metricsRow"', web_app.HTML_TEMPLATE)
        self.assertIn('function updateScoreMetric(score)', web_app.HTML_TEMPLATE)
        self.assertIn('function updateResultTabs(showDetails)', web_app.HTML_TEMPLATE)
        self.assertEqual(web_app.HTML_TEMPLATE.count('class="tab-btn" data-detail-tab'), 4)
        self.assertIn('Download Result', web_app.HTML_TEMPLATE)
        self.assertIn('class="tab-content active answer-content"', web_app.HTML_TEMPLATE)
        self.assertIn("chartValuesAreGrounded(chart, query)", web_app.HTML_TEMPLATE)
        self.assertIn('id="datasetFile"', web_app.HTML_TEMPLATE)
        self.assertIn("renderStructuredChart(container, visualPayload.chart", web_app.HTML_TEMPLATE)
        self.assertIn("updateWorkflowProgress(stage, status, elapsedSeconds)", web_app.HTML_TEMPLATE)
        self.assertIn("consumeQueryEventStream(res", web_app.HTML_TEMPLATE)
        self.assertNotIn("setInterval(() =>", web_app.HTML_TEMPLATE)
        self.assertIn("securityLevel: 'strict'", web_app.HTML_TEMPLATE)

    def test_build_history_entry_includes_query_and_result(self):
        """History records should contain the original query and final answer."""
        from web_app import build_history_entry

        record = {
            "query_id": "q-123",
            "query": "Explain multi-agent systems",
            "provider": "google-gemini",
            "model": "gemini-1.5-flash",
            "created_at": "2026-10-03T12:00:00+00:00",
            "result": {
                "final_output": "Multi-agent systems coordinate multiple specialized agents.",
                "plan": "Explain coordination and tradeoffs.",
                "research": "Agents share tools and intermediate findings.",
                "draft": "A draft about coordinating specialized agents.",
                "critique": "Clear and relevant.\n\nOverall Score: 9/10",
                "final_score": 9.2,
                "revision_count": 1,
                "elapsed_seconds": 7.5,
                "success": True,
            },
        }

        history_entry = build_history_entry(record)

        self.assertEqual(history_entry["query_id"], "q-123")
        self.assertEqual(history_entry["query"], "Explain multi-agent systems")
        self.assertEqual(history_entry["final_output"], "Multi-agent systems coordinate multiple specialized agents.")
        self.assertIn("<p>Multi-agent systems coordinate multiple specialized agents.</p>", history_entry["final_html"])
        self.assertEqual(history_entry["plan"], "Explain coordination and tradeoffs.")
        self.assertEqual(history_entry["research"], "Agents share tools and intermediate findings.")
        self.assertEqual(history_entry["draft"], "A draft about coordinating specialized agents.")
        self.assertEqual(history_entry["critique"], "Clear and relevant.\n\nOverall Score: 9/10")
        self.assertEqual(history_entry["final_score"], 9.2)
        self.assertEqual(history_entry["provider"], "google-gemini")


class TestAnswerFormatting(unittest.TestCase):
    def test_markdown_is_rendered_and_embedded_html_is_escaped(self):
        from utils.answer_format import render_answer_markdown

        rendered = render_answer_markdown(
            "# A clear title\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n<script>alert(1)</script>\n\n![diagram](https://example.invalid/image.png)"
        )

        self.assertIn("<h1>A clear title</h1>", rendered)
        self.assertIn("<table>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertIn("diagram", rendered)
        self.assertNotIn("<img", rendered)

    def test_chart_requires_every_numeric_value_in_the_user_question(self):
        import json
        from utils.answer_format import render_answer_markdown

        chart = {
            "type": "bar",
            "title": "Values",
            "labels": ["A", "B"],
            "datasets": [{"label": "Values", "values": [10, 20]}],
        }
        chart_block = f"```thinktank-chart\n{json.dumps(chart)}\n```"

        rendered = render_answer_markdown(
            chart_block,
            "A has 10 values and B has 20 values.",
        )
        self.assertIn("language-thinktank-chart", rendered)
        self.assertNotIn("Chart omitted", rendered)

        ungrounded = render_answer_markdown(
            chart_block,
            "A has 10 values and B has 15 values.",
        )
        self.assertNotIn("language-thinktank-chart", ungrounded)
        self.assertIn("Chart omitted", ungrounded)

        ungrounded_labels = render_answer_markdown(
            chart_block,
            "C has 10 values and D has 20 values.",
        )
        self.assertNotIn("language-thinktank-chart", ungrounded_labels)
        self.assertIn("Chart omitted", ungrounded_labels)


class TestPublicModelCatalog(unittest.TestCase):
    """Test that the UI can populate its model selector before sign-in."""

    def test_public_catalog_contains_verified_and_configured_models(self):
        from web_app import get_public_model_catalog

        catalog = get_public_model_catalog()

        self.assertIn("gemini-3.1-flash-lite", catalog["google-gemini"])
        self.assertIn("gemini-3.8-flash", catalog["google-gemini"])
        self.assertIn("gemini-3.6-flash", catalog["google-gemini"])
        for model in (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-preview-tts",
            "gemini-2.5-pro-preview-tts",
        ):
            self.assertNotIn(model, catalog["google-gemini"])
        self.assertIn("nvidia/nemotron-3.5-lightning-30b-a3b", catalog["nvidia-nim"])
        self.assertTrue(catalog["openrouter"])

    def test_html_loads_public_catalog_before_authentication(self):
        from web_app import HTML_TEMPLATE

        self.assertIn("fetch('/api/model-catalog')", HTML_TEMPLATE)
        self.assertIn("updateModelOptions();\ninitializeFirebaseAuth();", HTML_TEMPLATE)
        self.assertIn("'google-gemini': 'gemini-3.1-flash-lite'", HTML_TEMPLATE)
        self.assertIn("getModelArchitectureGroup(modelId, provider)", HTML_TEMPLATE)
        self.assertIn("select.appendChild(group)", HTML_TEMPLATE)
        self.assertIn('<option value="openrouter">OpenRouter</option>', HTML_TEMPLATE)
        self.assertNotIn("omniroute", HTML_TEMPLATE)


class TestFirebaseTokenLookup(unittest.TestCase):
    """Firebase sign-in token validation should not require Admin credentials."""

    def test_valid_id_token_is_looked_up_with_firebase_auth(self):
        import web_app

        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "users": [{
                "localId": "firebase-user-123",
                "email": "user@example.com",
                "emailVerified": True,
            }]
        }).encode("utf-8")
        with patch.object(web_app.Config, "FIREBASE_API_KEY", "test-web-api-key"), \
                patch("web_app.urlopen", return_value=response) as urlopen:
            user = web_app.verify_firebase_id_token("firebase-id-token")

        self.assertEqual(user["uid"], "firebase-user-123")
        self.assertEqual(user["email"], "user@example.com")
        request = urlopen.call_args.args[0]
        self.assertIn("identitytoolkit.googleapis.com/v1/accounts:lookup", request.full_url)
        self.assertEqual(json.loads(request.data), {"idToken": "firebase-id-token"})

    def test_invalid_id_token_is_rejected(self):
        from urllib.error import HTTPError
        import web_app

        error = HTTPError("https://identitytoolkit.googleapis.com", 400, "Bad Request", {}, None)
        with patch.object(web_app.Config, "FIREBASE_API_KEY", "test-web-api-key"), \
                patch("web_app.urlopen", side_effect=error):
            with self.assertRaisesRegex(ValueError, "invalid or expired"):
                web_app.verify_firebase_id_token("invalid-token")

    def test_disabled_firebase_user_is_rejected(self):
        import web_app

        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "users": [{"localId": "disabled-user", "disabled": True}]
        }).encode("utf-8")
        with patch.object(web_app.Config, "FIREBASE_API_KEY", "test-web-api-key"), \
                patch("web_app.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "account has been disabled"):
                web_app.verify_firebase_id_token("firebase-id-token")


    def test_openrouter_provider_uses_openrouter_endpoint(self):
        from main import ThinkTank

        thinktank = ThinkTank.__new__(ThinkTank)
        thinktank.provider = "openrouter"
        thinktank.model = "openai/gpt-4o-mini"
        thinktank.api_key = "sk-or-v1-" + "a" * 40

        with patch("main.LLM") as llm:
            thinktank._init_llm()

        self.assertEqual(llm.call_args.kwargs["model"], "openrouter/openai/gpt-4o-mini")
        self.assertEqual(llm.call_args.kwargs["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(llm.call_args.kwargs["api_key"], "sk-or-v1-" + "a" * 40)

    def test_openrouter_key_is_accepted_and_detected(self):
        from utils.key_manager import get_active_provider, validate_api_key

        key = "sk-or-v1-" + "a" * 40
        valid, message = validate_api_key("openrouter", key)
        provider, model = get_active_provider(api_key=key)

        self.assertTrue(valid, message)
        self.assertEqual(provider, "openrouter")
        self.assertEqual(model, "openai/gpt-4o-mini")


class TestModelCatalog(unittest.TestCase):
    """Test live and verified model catalog behavior."""

    def setUp(self):
        from main import ThinkTank

        self.thinktank = ThinkTank.__new__(ThinkTank)
        self.thinktank.provider = "google-gemini"
        self.thinktank.model = "gemini-3.1-flash-lite"
        self.thinktank.api_key = "AIza" + "a" * 40

    def test_google_catalog_uses_verified_models_when_live_api_fails(self):
        from urllib.error import HTTPError

        with patch("main.urlopen", side_effect=HTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models",
            403,
            "Forbidden",
            {},
            None,
        )):
            models = self.thinktank.list_available_models("google-gemini")

        self.assertIn("gemini-3.1-flash-lite", models)
        self.assertIn("gemini-3.5-flash-lite", models)
        self.assertIn("gemini-3.8-flash", models)
        self.assertIn("gemini-3.6-flash", models)
        for model in (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-preview-tts",
            "gemini-2.5-pro-preview-tts",
        ):
            self.assertNotIn(model, models)

    def test_google_live_catalog_excludes_removed_models(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "models": [
                {"name": f"models/{model}", "supportedGenerationMethods": ["generateContent"]}
                for model in (
                    "gemini-2.5-flash",
                    "gemini-2.5-pro",
                    "gemini-2.5-flash-preview-tts",
                    "gemini-2.5-pro-preview-tts",
                    "gemini-3.8-flash",
                )
            ]
        }).encode("utf-8")
        with patch("main.urlopen", return_value=response):
            models = self.thinktank.list_available_models("google-gemini")

        self.assertIn("gemini-3.8-flash", models)
        for model in (
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash-preview-tts",
            "gemini-2.5-pro-preview-tts",
        ):
            self.assertNotIn(model, models)

    def test_nvidia_catalog_uses_verified_models_when_live_api_fails(self):
        from urllib.error import HTTPError

        self.thinktank.provider = "nvidia-nim"
        with patch("main.urlopen", side_effect=HTTPError(
            "https://integrate.api.nvidia.com/v1/models",
            403,
            "Forbidden",
            {},
            None,
        )):
            models = self.thinktank.list_available_models("nvidia-nim")

        self.assertIn("nvidia/nemotron-3.5-lightning-30b-a3b", models)
        self.assertNotIn("meta/llama-3.2-11b-vision-instruct", models)
        self.assertEqual(models[0], "nvidia/nemotron-3.5-lightning-30b-a3b")

    def test_nvidia_catalog_excludes_models_not_verified_for_inference(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"data":[{"id":"01-ai/yi-large","task":"chat"},'
            b'{"id":"nvidia/nemotron-3.5-lightning-30b-a3b","task":"chat"}]}'
        )
        self.thinktank.provider = "nvidia-nim"
        with patch("main.urlopen", return_value=response):
            models = self.thinktank.list_available_models("nvidia-nim")

        self.assertIn("nvidia/nemotron-3.5-lightning-30b-a3b", models)
        self.assertNotIn("01-ai/yi-large", models)

    def test_openrouter_models_are_loaded_from_openrouter_catalog(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "data": [
                {"id": "openai/gpt-4.1-mini"},
                {"id": "text-embedding-3-small"},
                {"id": "gpt-4o-mini-transcribe"},
            ]
        }).encode("utf-8")
        self.thinktank.provider = "openrouter"
        self.thinktank.api_key = "sk-or-v1-" + "a" * 40

        with patch("main.urlopen", return_value=response) as urlopen:
            models = self.thinktank.list_available_models("openrouter")

        self.assertIn("openai/gpt-4o-mini", models)
        self.assertIn("openai/gpt-4.1-mini", models)
        self.assertNotIn("text-embedding-3-small", models)
        self.assertNotIn("gpt-4o-mini-transcribe", models)
        self.assertEqual(
            urlopen.call_args.args[0].full_url,
            "https://openrouter.ai/api/v1/models",
        )

    def test_google_catalog_includes_verified_models_with_live_models(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"models":[{"name":"models/live-model",'
            b'"supportedGenerationMethods":["generateContent"]}]}'
        )
        with patch("main.urlopen", return_value=response):
            models = self.thinktank.list_available_models("google-gemini")

        self.assertIn("live-model", models)
        self.assertIn("gemini-3.1-flash-lite", models)
        self.assertEqual(len(models), len(set(models)))


class TestGoogleGeminiKeyFormats(unittest.TestCase):
    """Test support for standard and authorization-style Gemini API keys."""

    def test_authorization_key_format_is_valid(self):
        from utils.key_manager import validate_api_key

        valid, message = validate_api_key("google-gemini", "AQ." + "a" * 48)

        self.assertTrue(valid, message)

    def test_authorization_key_is_detected_as_google_gemini(self):
        from utils.key_manager import get_active_provider

        provider, model = get_active_provider(
            api_key="AQ." + "a" * 48,
            model_name="gemini-3-flash-preview",
        )

        self.assertEqual(provider, "google-gemini")
        self.assertEqual(model, "gemini-3-flash-preview")

    def test_google_default_model_uses_primary_gemini_model(self):
        from utils.key_manager import get_active_provider

        provider, model = get_active_provider(
            provider="google-gemini",
            api_key="AIza" + "a" * 40,
        )

        self.assertEqual(provider, "google-gemini")
        self.assertEqual(model, "gemini-3.1-flash-lite")


class TestConfiguration(unittest.TestCase):
    """Test suite for configuration management."""

    def test_config_defaults(self):
        """Test default configuration values."""
        from utils.config import Config

        self.assertIsNotNone(Config.MODEL_NAME)
        self.assertGreaterEqual(Config.TEMPERATURE, 0.0)
        self.assertLessEqual(Config.TEMPERATURE, 1.0)
        self.assertGreater(Config.MAX_TOKENS, 0)
        self.assertGreaterEqual(Config.CRITIC_PASS_THRESHOLD, 0.0)
        self.assertLessEqual(Config.CRITIC_PASS_THRESHOLD, 10.0)

    def test_config_validation(self):
        """Test configuration validation logic."""
        from utils.config import Config

        problems = Config.validate()
        self.assertIsInstance(problems, list)


if __name__ == "__main__":
    unittest.main()
