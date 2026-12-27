import json
import base64
import io
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from utils.image_generation import (
    IMAGE_MODEL,
    ImageGenerationError,
    generate_image_bytes,
    load_user_image,
    store_generated_image,
)


def create_test_png():
    output = io.BytesIO()
    Image.new("RGB", (4, 3), color=(30, 120, 200)).save(output, format="PNG")
    return output.getvalue()


def parse_sse_events(response_bytes):
    events = []
    for block in response_bytes.decode("utf-8").strip().split("\n\n"):
        if not block:
            continue
        event_name = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class TestImageGenerationService(unittest.TestCase):
    def test_calls_google_image_model_and_decodes_real_png_bytes(self):
        image_bytes = create_test_png()
        response = SimpleNamespace(
            output_image=SimpleNamespace(data=base64.b64encode(image_bytes).decode("ascii"))
        )
        client = SimpleNamespace(
            interactions=SimpleNamespace(create=Mock(return_value=response))
        )

        with patch("utils.image_generation.Config.get_api_key", return_value="configured"), \
                patch("utils.image_generation.genai.Client", return_value=client) as client_factory:
            generated = generate_image_bytes("An educational concept illustration")

        self.assertTrue(generated.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(Image.open(io.BytesIO(generated)).size, (4, 3))
        call = client.interactions.create.call_args
        self.assertEqual(call.kwargs["model"], IMAGE_MODEL)
        self.assertEqual(call.kwargs["input"], "An educational concept illustration")
        self.assertEqual(call.kwargs["response_format"]["mime_type"], "image/jpeg")
        self.assertFalse(call.kwargs["store"])
        self.assertEqual(call.kwargs["timeout"], 120)
        self.assertEqual(
            client_factory.call_args.kwargs["http_options"].retry_options.attempts,
            1,
        )

    def test_rejects_missing_or_invalid_image_output(self):
        client = SimpleNamespace(
            interactions=SimpleNamespace(
                create=Mock(return_value=SimpleNamespace(output_image=None))
            )
        )
        with patch("utils.image_generation.Config.get_api_key", return_value="configured"), \
                patch("utils.image_generation.genai.Client", return_value=client):
            with self.assertRaisesRegex(ImageGenerationError, "returned no image"):
                generate_image_bytes("A test prompt")

        invalid_response = SimpleNamespace(
            output_image=SimpleNamespace(data="not-base64")
        )
        client.interactions.create.return_value = invalid_response
        with patch("utils.image_generation.Config.get_api_key", return_value="configured"), \
                patch("utils.image_generation.genai.Client", return_value=client):
            with self.assertRaisesRegex(ImageGenerationError, "invalid image data"):
                generate_image_bytes("A test prompt")

    def test_image_storage_is_scoped_to_the_authenticated_user(self):
        with tempfile.TemporaryDirectory() as storage_root:
            image_id = store_generated_image(create_test_png(), "user-a", storage_root)

            stored = load_user_image(image_id, "user-a", storage_root)
            other_user = load_user_image(image_id, "user-b", storage_root)

        self.assertTrue(stored.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIsNone(other_user)

    def test_rejects_invalid_image_bytes_before_storage(self):
        with tempfile.TemporaryDirectory() as storage_root:
            with self.assertRaisesRegex(ImageGenerationError, "not a valid image"):
                store_generated_image(b"not an image", "user-a", storage_root)


class TestAuthenticatedImageRoute(unittest.TestCase):
    def create_handler(self, authenticated_user):
        from web_app import ThinkTankHandler

        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/images/" + "a" * 32
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value=authenticated_user)
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        return handler

    def test_image_route_requires_auth_and_uses_verified_user_id(self):
        image_bytes = create_test_png()
        handler = self.create_handler({"uid": "verified-user"})

        with patch("web_app.load_user_image", return_value=image_bytes) as load_image:
            handler.do_GET()

        load_image.assert_called_once_with("a" * 32, "verified-user")
        handler.send_response.assert_called_once_with(200)
        self.assertIn(b"PNG", handler.wfile.getvalue()[:32])

        unauthorized = self.create_handler(False)
        with patch("web_app.load_user_image") as load_image:
            unauthorized.do_GET()
        load_image.assert_not_called()
        unauthorized.send_response.assert_not_called()

    def test_query_route_passes_csv_to_pipeline_and_returns_visuals(self):
        from web_app import ThinkTankHandler

        query = "Compare monthly sales and plot the trend"
        request_body = json.dumps({
            "query": query,
            "provider": "google-gemini",
            "model": "gemini-3.1-flash-lite",
            "dataset_csv": "Month,Sales (USD)\nJan,10\nFeb,15\n",
        }).encode("utf-8")
        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/query"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value={"uid": "verified-user"})
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()

        chart = {"version": 1, "type": "line", "title": "Monthly sales"}
        generated_image = {
            "image_id": "b" * 32,
            "image_url": "/api/images/" + "b" * 32,
            "mime_type": "image/png",
        }
        pipeline_result = SimpleNamespace(
            query=query,
            plan="plan",
            research="research",
            draft="draft",
            critique="critique",
            final_score=9,
            revision_count=0,
            final_output="Sales increased.",
            elapsed_seconds=1.2,
            success=True,
            chart=chart,
            illustration_plan={
                "prompt": "A conceptual illustration",
                "title": "Sales illustration",
                "alt_text": "An illustration",
                "explanation": "A caption",
            },
            visual_message=None,
        )
        thinktank = Mock()
        def process_query(query, dataset=None, progress_callback=None):
            progress_callback({"stage": "Planning", "status": "running"})
            progress_callback({
                "stage": "Planning",
                "status": "completed",
                "elapsed_seconds": 0.3,
            })
            return pipeline_result

        thinktank.process_query.side_effect = process_query
        stored_record = {"query_id": "query-id", "result_id": "result-id"}

        def save_record(*args, **kwargs):
            self.assertIn(b"event: result", handler.wfile.getvalue())
            return stored_record

        with patch("web_app.ThinkTank", return_value=thinktank), \
                patch("web_app.generate_and_store_image") as image_generation_factory, \
                patch("web_app.save_query_result_to_firestore", side_effect=save_record), \
                patch("web_app.render_answer_markdown", return_value="<p>Sales increased.</p>"):
            handler.do_POST()

        supplied_dataset = thinktank.process_query.call_args.kwargs["dataset"]
        self.assertEqual(supplied_dataset["rows"][1]["Sales (USD)"], "15")
        image_generation_factory.assert_not_called()
        events = parse_sse_events(handler.wfile.getvalue())
        self.assertEqual([event for event, _ in events], [
            "progress",
            "progress",
            "result",
            "history",
        ])
        self.assertEqual(events[0][1]["status"], "running")
        self.assertEqual(events[1][1]["elapsed_seconds"], 0.3)
        response = events[2][1]
        self.assertEqual(response["chart"], chart)
        self.assertEqual(response["illustration_plan"]["prompt"], "A conceptual illustration")
        self.assertIsNone(response["generated_image"])
        self.assertTrue(events[3][1]["history_saved"])
        self.assertEqual(events[3][1]["query_id"], "query-id")

    def test_query_connection_error_does_not_blame_the_api_key(self):
        from web_app import ThinkTankHandler

        query = "What is 2 + 2?"
        request_body = json.dumps({
            "query": query,
            "provider": "nvidia-nim",
            "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        }).encode("utf-8")
        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/query"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value={"uid": "verified-user"})
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        thinktank = Mock()
        thinktank.process_query.side_effect = ConnectionError("Connection error.")

        with patch("web_app.ThinkTank", return_value=thinktank), \
                patch("web_app.render_answer_markdown", return_value="<p>Connection error</p>"):
            handler.do_POST()

        events = parse_sse_events(handler.wfile.getvalue())
        response = next(payload for event, payload in events if event == "result")
        self.assertFalse(response["success"])
        self.assertIn("selected AI provider", response["error"])
        self.assertIn("DNS/proxy settings", response["error"])
        self.assertNotIn("API key", response["error"])

    def test_text_answer_does_not_wait_for_image_generation(self):
        from web_app import ThinkTankHandler

        request_body = json.dumps({
            "query": "Explain a software architecture",
            "provider": "google-gemini",
            "model": "gemini-3.1-flash-lite",
        }).encode("utf-8")
        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/query"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value={"uid": "verified-user"})
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()

        pipeline_result = SimpleNamespace(
            query="Explain a software architecture",
            plan="plan",
            research="research",
            draft="draft",
            critique="critique",
            final_score=9,
            revision_count=0,
            final_output="A software architecture has connected components.",
            elapsed_seconds=1.2,
            success=True,
            chart=None,
            illustration_plan={
                "prompt": "A software system diagram",
                "title": "Architecture",
                "alt_text": "System architecture illustration",
                "explanation": "A conceptual illustration.",
            },
            visual_message=None,
        )
        thinktank = Mock()
        thinktank.process_query.return_value = pipeline_result

        with patch("web_app.ThinkTank", return_value=thinktank), \
                patch("web_app.generate_and_store_image") as image_generation_factory, \
                patch(
                    "web_app.save_query_result_to_firestore",
                    return_value={"query_id": "query-id", "result_id": "result-id"},
                ), \
                patch("web_app.render_answer_markdown", return_value="<p>Answer</p>"):
            handler.do_POST()

        events = parse_sse_events(handler.wfile.getvalue())
        response = next(payload for event, payload in events if event == "result")
        self.assertTrue(response["success"])
        self.assertIn("software architecture has connected components", response["final_output"])
        image_generation_factory.assert_not_called()
        self.assertIsNone(response["generated_image"])

    def test_image_generation_runs_in_separate_authenticated_request(self):
        from web_app import ThinkTankHandler

        query_id = "12345678-1234-1234-1234-123456789abc"
        request_body = json.dumps({
            "query_id": query_id,
            "illustration_plan": {
                "prompt": "A software system diagram",
                "title": "Architecture",
                "alt_text": "System architecture illustration",
                "explanation": "A conceptual illustration.",
            },
        }).encode("utf-8")
        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/image-generation"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value={"uid": "verified-user"})
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        generated_image = {
            "image_id": "b" * 32,
            "image_url": "/api/images/" + "b" * 32,
            "mime_type": "image/png",
        }

        with patch("web_app.generate_and_store_image", return_value=generated_image) as generate, \
                patch("web_app.update_query_visuals_in_firestore") as save_visual:
            handler.do_POST()

        generate.assert_called_once_with("A software system diagram", "verified-user")
        save_visual.assert_called_once_with("verified-user", query_id, {
            **generated_image,
            "title": "Architecture",
            "alt_text": "System architecture illustration",
            "explanation": "A conceptual illustration.",
        })
        response = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertTrue(response["success"])
        self.assertTrue(response["history_updated"])
        self.assertEqual(response["generated_image"]["image_id"], "b" * 32)

    def test_image_generation_failure_is_reported_without_affecting_query_result(self):
        from web_app import ThinkTankHandler

        request_body = json.dumps({
            "illustration_plan": {
                "prompt": "A software system diagram",
                "title": "Architecture",
                "alt_text": "System architecture illustration",
                "explanation": "A conceptual illustration.",
            },
        }).encode("utf-8")
        handler = ThinkTankHandler.__new__(ThinkTankHandler)
        handler.path = "/api/image-generation"
        handler.headers = {"Content-Length": str(len(request_body))}
        handler.rfile = io.BytesIO(request_body)
        handler.wfile = io.BytesIO()
        handler._require_firebase_user = Mock(return_value={"uid": "verified-user"})
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()

        with patch(
            "web_app.generate_and_store_image",
            side_effect=ImageGenerationError("Image quota is unavailable."),
        ):
            handler.do_POST()

        handler.send_response.assert_called_once_with(502)
        response = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertFalse(response["success"])
        self.assertEqual(response["error"], "Image quota is unavailable.")

if __name__ == "__main__":
    unittest.main()
