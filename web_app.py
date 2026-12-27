"""
ThinkTank - Modern Local Web Interface with Multi-Provider Support


"""

import http.server
import json
import logging
import re
import socketserver
import sys
import threading
import time
from urllib.error import HTTPError, URLError
import urllib.parse
from urllib.request import Request, urlopen
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import utils.config
from utils.config import Config
from utils.answer_format import render_answer_markdown
from main import ThinkTank
from agents.planner import create_planner_agent
from agents.researcher import create_researcher_agent
from agents.executor import create_executor_agent
from agents.critic import create_critic_agent
from agents.orchestrator import create_orchestrator_agent
from utils.chart_data import extract_dataset
from utils.image_generation import ImageGenerationError, generate_and_store_image, load_user_image

PORT = 8505
MAX_QUERY_BODY_BYTES = 3 * 1024 * 1024
MAX_IMAGE_REQUEST_BYTES = 16 * 1024
_firebase_admin_lock = threading.Lock()
logger = logging.getLogger(__name__)


def build_query_record(query, provider, model, result_payload):
    """Create a Firestore-friendly record with unique IDs for the query and result."""
    timestamp = datetime.now(timezone.utc).isoformat()
    query_id = str(uuid.uuid4())
    result_id = str(uuid.uuid4())

    record = {
        "query_id": query_id,
        "result_id": result_id,
        "query": query,
        "provider": provider,
        "model": model,
        "created_at": timestamp,
        "status": "completed" if result_payload.get("success", True) else "failed",
        "result": {
            "final_output": result_payload.get("final_output"),
            "final_score": result_payload.get("final_score"),
            "revision_count": result_payload.get("revision_count", 0),
            "elapsed_seconds": result_payload.get("elapsed_seconds", 0.0),
            "success": result_payload.get("success", True),
            "plan": result_payload.get("plan"),
            "research": result_payload.get("research"),
            "draft": result_payload.get("draft"),
            "critique": result_payload.get("critique"),
            "chart": result_payload.get("chart"),
            "illustration_plan": result_payload.get("illustration_plan"),
            "generated_image": result_payload.get("generated_image"),
            "image_error": result_payload.get("image_error"),
            "visual_message": result_payload.get("visual_message"),
        },
    }
    return record


def build_history_entry(record):
    """Normalize a Firestore query record into a compact history entry."""
    result = record.get("result", {}) or {}
    return {
        "query_id": record.get("query_id"),
        "query": record.get("query", ""),
        "provider": record.get("provider", ""),
        "model": record.get("model", ""),
        "created_at": record.get("created_at"),
        "status": record.get("status", "completed"),
        "final_output": result.get("final_output"),
        "plan": result.get("plan"),
        "research": result.get("research"),
        "draft": result.get("draft"),
        "critique": result.get("critique"),
        "final_html": render_answer_markdown(
            result.get("final_output", ""),
            record.get("query", ""),
        ),
        "final_score": result.get("final_score"),
        "revision_count": result.get("revision_count", 0),
        "elapsed_seconds": result.get("elapsed_seconds", 0.0),
        "success": result.get("success", True),
        "chart": result.get("chart"),
        "generated_image": result.get("generated_image"),
        "image_error": result.get("image_error"),
        "visual_message": result.get("visual_message"),
    }


def get_public_model_catalog():
    """Return curated model IDs that can be shown before a user signs in."""
    return {
        "google-gemini": ThinkTank._load_selectable_models("google-gemini"),
        "nvidia-nim": ThinkTank._load_verified_models("nvidia-nim"),
        "openrouter": [Config.OPENROUTER_MODEL] if Config.OPENROUTER_MODEL else [],
    }


def fetch_user_query_history(user_uid, limit=10):
    """Fetch the most recent query records saved for a signed-in user."""
    if not Config.FIREBASE_PROJECT_ID:
        raise RuntimeError("FIREBASE_PROJECT_ID is not configured on the server")

    app = ensure_firebase_admin_app()
    from firebase_admin import firestore

    database_id = Config.FIRESTORE_DATABASE_ID
    client = firestore.client(app=app, database_id=database_id) if database_id and database_id != "(default)" else firestore.client(app=app)
    user_doc = client.collection("users").document(user_uid)
    query = user_doc.collection("query_results").order_by("created_at", direction=firestore.Query.DESCENDING).limit(limit)
    return [build_history_entry(doc.to_dict()) for doc in query.stream()]


def ensure_firebase_admin_app():
    """Initialize the Firebase Admin SDK once so Firestore is available."""
    try:
        import firebase_admin
        from firebase_admin import credentials
    except ImportError as error:
        raise RuntimeError("Install the firebase-admin dependency to enable Firestore storage") from error

    if not firebase_admin._apps:
        options = {"projectId": Config.FIREBASE_PROJECT_ID}
        if Config.GOOGLE_APPLICATION_CREDENTIALS:
            credential_path = Path(Config.GOOGLE_APPLICATION_CREDENTIALS).expanduser()
            if not credential_path.is_absolute():
                credential_path = Path(__file__).resolve().parent / credential_path
            options["credential"] = credentials.Certificate(str(credential_path))
        firebase_admin.initialize_app(options=options)

    return firebase_admin.get_app()


def save_query_result_to_firestore(user_uid, query, provider, model, result_payload):
    """Persist the query and final answer to Firestore under the signed-in user."""
    if not Config.FIREBASE_PROJECT_ID:
        raise RuntimeError("FIREBASE_PROJECT_ID is not configured on the server")

    app = ensure_firebase_admin_app()
    from firebase_admin import firestore

    database_id = Config.FIRESTORE_DATABASE_ID
    client = firestore.client(app=app, database_id=database_id) if database_id and database_id != "(default)" else firestore.client(app=app)

    record = build_query_record(query, provider, model, result_payload)
    user_doc = client.collection("users").document(user_uid)
    batch = client.batch()
    batch.set(user_doc.collection("query_results").document(record["query_id"]), record)
    batch.set(user_doc.collection("results").document(record["result_id"]), {
        "result_id": record["result_id"],
        "query_id": record["query_id"],
        "final_output": record["result"]["final_output"],
        "final_score": record["result"]["final_score"],
        "created_at": record["created_at"],
    })
    batch.commit()
    return record


def update_query_visuals_in_firestore(user_uid, query_id, generated_image, image_error=None):
    """Attach the asynchronously generated image to the owner's saved query."""
    if not Config.FIREBASE_PROJECT_ID:
        raise RuntimeError("FIREBASE_PROJECT_ID is not configured on the server")

    app = ensure_firebase_admin_app()
    from firebase_admin import firestore

    database_id = Config.FIRESTORE_DATABASE_ID
    client = firestore.client(app=app, database_id=database_id) if database_id and database_id != "(default)" else firestore.client(app=app)
    query_ref = client.collection("users").document(user_uid).collection("query_results").document(query_id)
    query_ref.update({
        "result.generated_image": generated_image,
        "result.image_error": image_error,
    })


def verify_firebase_id_token(id_token):
    """Validate a Firebase ID token through Identity Toolkit without Admin credentials."""
    if not Config.FIREBASE_API_KEY:
        raise RuntimeError("FIREBASE_API_KEY is not configured on the server")
    if not id_token:
        raise ValueError("Firebase login token is missing")

    url = "https://identitytoolkit.googleapis.com/v1/accounts:lookup?" + urllib.parse.urlencode({
        "key": Config.FIREBASE_API_KEY,
    })
    request = Request(
        url,
        data=json.dumps({"idToken": id_token}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        if error.code == 400:
            raise ValueError("Firebase login token is invalid or expired") from error
        if error.code in {401, 403}:
            raise RuntimeError(
                f"Firebase Authentication rejected the server request with HTTP {error.code}; check the Firebase web API key and its restrictions"
            ) from error
        raise RuntimeError(
            f"Firebase Authentication token lookup failed with HTTP {error.code}"
        ) from error
    except URLError as error:
        raise RuntimeError(
            f"Could not reach Firebase Authentication: {error.reason}"
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Firebase Authentication returned invalid JSON") from error

    users = payload.get("users", [])
    if not users or not isinstance(users[0], dict) or not users[0].get("localId"):
        raise ValueError("Firebase login token is invalid or expired")

    user = users[0]
    if user.get("disabled"):
        raise ValueError("This Firebase account has been disabled")
    return {
        "uid": user["localId"],
        "email": user.get("email"),
        "email_verified": user.get("emailVerified", False),
        "name": user.get("displayName"),
    }

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ThinkTank </title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #08121d;
            --bg-2: #0d1726;
            --panel: rgba(15, 23, 36, 0.85);
            --panel-strong: rgba(12, 19, 30, 0.95);
            --panel-soft: rgba(19, 30, 44, 0.9);
            --border: rgba(148, 163, 184, 0.18);
            --border-strong: rgba(56, 189, 248, 0.4);
            --text: #e6f1ff;
            --muted: #8aa4c4;
            --cyan: #38bdf8;
            --cyan-strong: #06b6d4;
            --violet: #a855f7;
            --green: #34d399;
            --amber: #fbbf24;
            --danger: #f87171;
            --shadow: rgba(3, 7, 18, 0.7);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        html, body { height: 100%; }
        body {
            background:
                radial-gradient(circle at top left, rgba(56, 189, 248, 0.12), transparent 30%),
                radial-gradient(circle at top right, rgba(168, 85, 247, 0.12), transparent 28%),
                linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
            color: var(--text);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }

        .topbar {
            position: sticky;
            top: 0;
            z-index: 20;
            backdrop-filter: blur(18px);
            background: rgba(8, 18, 29, 0.76);
            border-bottom: 1px solid var(--border);
            box-shadow: 0 12px 24px rgba(0,0,0,0.18);
        }
        .header-content {
            max-width: 1440px;
            margin: 0 auto;
            padding: 1rem 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.8rem;
        }
        .brand-badge {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--cyan), var(--violet));
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.9);
        }
        .header-title h1 {
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #eff7ff;
        }
        .account-controls { display: flex; align-items: center; gap: 0.85rem; }
        .account-controls #signedInUser { color: var(--muted); font-size: 0.8rem; }
        .account-controls button {
            border: 1px solid rgba(148,163,184,0.3);
            border-radius: 8px;
            background: rgba(15,23,36,0.7);
            color: var(--text);
            padding: 0.5rem 0.8rem;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
        }

        .workspace-shell {
            max-width: 1440px;
            width: 100%;
            margin: 1.25rem auto 0;
            padding: 0 1.25rem 2rem;
            display: grid;
            grid-template-columns: 220px minmax(0, 1fr);
            gap: 1.25rem;
            flex: 1;
        }
        .workspace-shell > * { min-width: 0; }

        .sidebar {
            background: rgba(15, 23, 36, 0.8);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 0.8rem;
            box-shadow: 0 18px 36px rgba(2,6,23,0.35);
            height: fit-content;
            position: sticky;
            top: 88px;
        }
        .sidebar-header {
            font-weight: 700;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--muted);
            margin: 0.25rem 0.55rem 0.8rem;
        }
        .nav-list { display: grid; gap: 0.4rem; }
        .nav-item {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.72rem 0.75rem;
            border-radius: 12px;
            color: var(--muted);
            background: transparent;
            border: 1px solid transparent;
            font-size: 0.85rem;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s ease, border-color 0.2s ease, color 0.2s ease;
        }
        .nav-item:hover {
            background: rgba(56, 189, 248, 0.08);
            border-color: rgba(56, 189, 248, 0.18);
            color: var(--text);
        }
        .nav-item.active {
            background: linear-gradient(135deg, rgba(56,189,248,0.12), rgba(168,85,247,0.12));
            border-color: rgba(56, 189, 248, 0.2);
            color: var(--text);
        }
        .nav-bullet {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--cyan);
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.9);
        }
        .nav-item:nth-child(2) .nav-bullet { background: var(--violet); }
        .nav-item:nth-child(3) .nav-bullet { background: var(--green); }
        .nav-item:nth-child(4) .nav-bullet { background: var(--amber); }
        .sidebar-card {
            margin-top: 1.2rem;
            background: linear-gradient(180deg, rgba(15,23,36,0.8), rgba(10,16,24,0.95));
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.9rem;
        }
        .mini-kpi {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 0.8rem;
            font-size: 0.76rem;
            color: var(--muted);
        }
        .mini-kpi strong { color: var(--text); font-size: 0.9rem; }

        .container {
            width: 100%;
            margin: 0;
            padding: 0;
            display: flex;
            flex-direction: column;
            gap: 1rem;
        }

        .view-section {
            display: flex;
            flex-direction: column;
            gap: 1rem;
            width: 100%;
        }

        .hero-panel {
            padding: 1.2rem 1.3rem;
            background: linear-gradient(180deg, rgba(12, 19, 30, 0.94), rgba(19, 30, 44, 0.92));
            border: 1px solid var(--border);
            border-radius: 18px;
            box-shadow: 0 22px 36px rgba(2,6,23,0.3);
        }
        .hero-panel h2 {
            font-size: 1.2rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        .hero-panel p {
            color: var(--muted);
            font-size: 0.85rem;
            line-height: 1.6;
        }
        .hero-grid {
            margin-top: 1rem;
            display: grid;
            grid-template-columns: repeat(4, minmax(120px, 1fr));
            gap: 0.75rem;
        }
        .stat-card {
            background: rgba(15, 23, 36, 0.68);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.8rem;
        }
        .stat-card .label {
            color: var(--muted);
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .stat-card .value {
            margin-top: 0.45rem;
            font-size: 1.2rem;
            font-weight: 800;
            color: var(--text);
        }
        .stat-card .delta {
            margin-top: 0.2rem;
            font-size: 0.72rem;
            color: var(--green);
        }

        .config-card, .card {
            background: rgba(15, 23, 36, 0.78);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1.15rem;
            box-shadow: 0 18px 30px rgba(4, 7, 18, 0.18);
        }
        .config-header {
            font-weight: 700;
            font-size: 0.95rem;
            margin-bottom: 0.8rem;
            color: #edf7ff;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .config-header span:last-child {
            color: var(--muted);
            font-size: 0.72rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-weight: 700;
        }
        .config-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
        .form-group { display: flex; flex-direction: column; gap: 0.38rem; }
        .form-group label { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
        .form-control {
            padding: 0.72rem 0.8rem;
            border: 1px solid var(--border);
            border-radius: 10px;
            font-size: 0.9rem;
            outline: none;
            background: rgba(9, 15, 22, 0.8);
            color: var(--text);
        }
        .form-control:focus { border-color: var(--border-strong); box-shadow: 0 0 0 3px rgba(56,189,248,0.18); }
        .agent-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }

        .agents-strip {
            display: grid;
            grid-template-columns: repeat(6, minmax(120px, 1fr));
            gap: 0.8rem;
        }
        .agent-card {
            background: linear-gradient(180deg, rgba(15,23,36,0.82), rgba(10,17,27,0.92));
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.95rem 0.75rem;
            text-align: center;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .agent-icon { font-size: 1.5rem; margin-bottom: 0.3rem; }
        .agent-name { font-weight: 700; color: var(--text); }
        .agent-desc { color: var(--muted); font-size: 0.72rem; margin-top: 0.18rem; margin-bottom: 0.5rem; }
        .agent-card select.form-control {
            width: 100%;
            padding: 0.5rem;
            font-size: 0.78rem;
            text-overflow: ellipsis;
            white-space: nowrap;
            overflow: hidden;
        }

        .card { padding: 1.2rem; }
        .input-group { display: flex; flex-direction: column; gap: 0.8rem; }
        textarea {
            width: 100%;
            height: 110px;
            padding: 0.9rem 1rem;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: rgba(9, 15, 22, 0.75);
            color: var(--text);
            font-size: 0.96rem;
            resize: vertical;
            outline: none;
        }
        textarea:focus { border-color: var(--border-strong); box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18); }
        .dataset-upload {
            display: grid;
            gap: 0.4rem;
            padding: 0.85rem;
            border: 1px solid var(--border);
            border-radius: 12px;
            background: rgba(9, 15, 22, 0.45);
        }
        .dataset-upload label { color: var(--text); font-size: 0.85rem; font-weight: 650; }
        .dataset-upload input { max-width: 100%; color: var(--muted); font-size: 0.82rem; }
        .dataset-upload small { color: var(--muted); line-height: 1.5; }

        .action-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.8rem; }
        .quick-tags { display: flex; gap: 0.5rem; flex-wrap: wrap; }
        .quick-btn {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 0.45rem 0.75rem;
            font-size: 0.73rem;
            color: var(--muted);
            cursor: pointer;
        }
        .quick-btn:hover { border-color: rgba(56,189,248,0.35); color: var(--text); }

        .btn-primary {
            background: linear-gradient(135deg, var(--cyan), var(--violet));
            color: #03111b;
            border: none;
            padding: 0.8rem 1.4rem;
            border-radius: 12px;
            font-weight: 800;
            font-size: 0.92rem;
            cursor: pointer;
            box-shadow: 0 10px 18px rgba(56,189,248,0.22);
        }
        .btn-primary:disabled { opacity: 0.55; cursor: not-allowed; }

        .progress-box {
            display: none;
            margin-top: 0.8rem;
            background: linear-gradient(180deg, #101b2d, #0b1424);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.24);
        }
        .progress-box.active { display: block; }
        .progress-header {
            font-weight: 700;
            margin-bottom: 0.7rem;
            color: #e2e8f0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
            font-size: 0.88rem;
        }
        .progress-activity {
            color: #94a3b8;
            font-size: 0.72rem;
            font-weight: 500;
            text-align: right;
        }
        .progress-box > .visual-note {
            margin: 0 0 0.65rem;
            color: #94a3b8;
            font-size: 0.72rem;
            line-height: 1.35;
        }
        .step-list { display: grid; gap: 0.35rem; }
        .step-item {
            display: grid;
            grid-template-columns: 4.7rem 1.25rem minmax(0, 1fr) auto;
            align-items: center;
            gap: 0.6rem;
            min-height: 40px;
            padding: 0.42rem 0.65rem;
            color: #cbd5e1;
            background: rgba(15, 23, 42, 0.58);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 8px;
            transition: background 0.2s ease, border-color 0.2s ease;
        }
        .step-phase {
            color: #8293ab;
            font: 600 0.62rem/1.2 ui-monospace, SFMono-Regular, Consolas, monospace;
            white-space: nowrap;
        }
        .step-agent-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 20px;
            height: 20px;
            font-size: 0.88rem;
        }
        .step-agent-name {
            min-width: 0;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .step-meta {
            display: flex;
            align-items: center;
            justify-self: end;
            gap: 0.45rem;
            white-space: nowrap;
        }
        .step-state-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 14px;
            height: 14px;
            color: #64748b;
            font-size: 0.75rem;
            font-weight: 800;
        }
        .step-item[data-status="waiting"] .step-state-icon::before {
            content: "•";
            font-size: 1rem;
        }
        .step-item[data-status="running"] {
            background: rgba(37, 99, 235, 0.1);
            border-color: rgba(96, 165, 250, 0.35);
        }
        .step-item[data-status="running"] .step-state-icon {
            border: 2px solid rgba(96, 165, 250, 0.35);
            border-top-color: #60a5fa;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }
        .step-item[data-status="completed"] {
            background: rgba(22, 101, 52, 0.12);
            border-color: rgba(74, 222, 128, 0.22);
        }
        .step-item[data-status="completed"] .step-state-icon::before {
            content: "✓";
            color: #4ade80;
        }
        .step-item[data-status="failed"] {
            background: rgba(127, 29, 29, 0.12);
            border-color: rgba(248, 113, 113, 0.28);
        }
        .step-item[data-status="failed"] .step-state-icon::before {
            content: "!";
            color: #f87171;
        }
        .step-status {
            min-width: 5rem;
            color: #9aa9bd;
            font-size: 0.7rem;
            text-align: right;
        }
        .step-item[data-status="running"] .step-status { color: #93c5fd; }
        .step-item[data-status="completed"] .step-status { color: #86efac; }
        .step-item[data-status="failed"] .step-status { color: #fca5a5; }
        .step-duration {
            min-width: 2.8rem;
            color: #cbd5e1;
            font: 0.68rem/1.2 ui-monospace, SFMono-Regular, Consolas, monospace;
            text-align: right;
        }
        @media (max-width: 520px) {
            .progress-header { align-items: flex-start; flex-direction: column; gap: 0.25rem; }
            .progress-activity { text-align: left; }
            .step-item {
                grid-template-columns: 4.2rem 1.15rem minmax(0, 1fr) auto;
                gap: 0.4rem;
                padding: 0.42rem 0.45rem;
            }
            .step-meta { gap: 0.3rem; }
            .step-status { min-width: 4.4rem; }
        }
        .spinner {
            width: 16px;
            height: 16px;
            border: 2px solid rgba(56, 189, 248, 0.3);
            border-top-color: var(--cyan);
            border-radius: 50%;
            animation: spin 0.7s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        .results-box { display: none; }
        .results-box.active { display: block; }
        .metrics-row { display: grid; grid-template-columns: repeat(4, minmax(100px, 1fr)); gap: 0.8rem; margin-bottom: 1.1rem; }
        .metrics-row.without-score { grid-template-columns: repeat(3, minmax(100px, 1fr)); }
        .metrics-row[hidden] { display: none; }
        .metric-card { background: rgba(10, 16, 24, 0.7); border: 1px solid var(--border); border-radius: 12px; padding: 0.75rem; text-align: center; }
        .metric-card[hidden] { display: none; }
        .metric-val { font-size: 1.3rem; font-weight: 800; color: var(--text); }
        .metric-label { font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-top: 0.25rem; }
        .score-green { color: var(--green); }

        .results-actions { display: flex; justify-content: flex-end; margin-bottom: 1rem; }
        .download-btn { background: rgba(9, 27, 25, 0.9); border: 1px solid rgba(52,211,153,0.4); color: var(--green); border-radius: 10px; padding: 0.7rem 1rem; font-weight: 700; cursor: pointer; }
        .download-btn:hover:not(:disabled) { background: rgba(11, 36, 32, 0.98); }
        .download-btn:disabled { opacity: 0.45; cursor: not-allowed; }

        .tabs { display: flex; border-bottom: 1px solid var(--border); margin-bottom: 1rem; gap: 0.5rem; overflow-x: auto; }
        .tabs [hidden], .tab-content[hidden] { display: none; }
        .tab-btn { background: transparent; border: none; padding: 0.7rem 0.9rem; font-size: 0.82rem; font-weight: 700; color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent; white-space: nowrap; }
        .tab-btn.active { color: var(--text); border-bottom-color: var(--cyan); }

        .tab-content {
            display: none;
            background: rgba(9, 15, 22, 0.75);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1rem;
            white-space: pre-wrap;
            line-height: 1.7;
            max-height: 420px;
            overflow-y: auto;
            color: #e2edf9;
        }
        .tab-content.active { display: block; }
        .tab-content.answer-content {
            max-height: none;
            overflow: visible;
            white-space: normal;
            overflow-wrap: anywhere;
            line-height: 1.75;
        }
        .answer-content > :first-child { margin-top: 0; }
        .answer-content h1, .answer-content h2, .answer-content h3,
        .answer-content h4 { line-height: 1.3; margin: 1.35em 0 0.55em; color: #f3f8ff; }
        .answer-content h1 { font-size: 1.55rem; }
        .answer-content h2 { font-size: 1.28rem; }
        .answer-content h3 { font-size: 1.08rem; }
        .answer-content p, .answer-content ul, .answer-content ol,
        .answer-content blockquote, .answer-content table { margin: 0.75em 0; }
        .answer-content ul, .answer-content ol { padding-left: 1.5rem; }
        .answer-content li + li { margin-top: 0.3rem; }
        .answer-content a { color: #7dd3fc; text-decoration-thickness: 1px; }
        .answer-content blockquote {
            border-left: 3px solid var(--cyan);
            margin-left: 0;
            padding: 0.2rem 0 0.2rem 1rem;
            color: #bfd0e4;
        }
        .answer-content pre {
            max-width: 100%;
            overflow-x: auto;
            padding: 0.9rem 1rem;
            margin: 0.85rem 0;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: rgba(3, 8, 14, 0.9);
            white-space: pre;
        }
        .answer-content :not(pre) > code {
            padding: 0.12em 0.35em;
            border-radius: 5px;
            background: rgba(148, 163, 184, 0.14);
            font-family: Consolas, monospace;
        }
        .answer-content pre code { font-family: Consolas, monospace; }
        .answer-content table {
            display: block;
            width: max-content;
            max-width: 100%;
            overflow-x: auto;
            border-collapse: collapse;
        }
        .answer-content th, .answer-content td {
            border: 1px solid var(--border);
            padding: 0.55rem 0.7rem;
            text-align: left;
            vertical-align: top;
        }
        .answer-content th { background: rgba(56, 189, 248, 0.1); color: #f3f8ff; }
        .answer-content tr:nth-child(even) td { background: rgba(148, 163, 184, 0.05); }
        .answer-content .visual-chart { max-width: 100%; margin: 1rem 0; }
        .answer-content .visual-chart-canvas { height: 320px; max-width: 100%; }
        .answer-content .visual-image {
            max-width: 900px;
            margin: 1.25rem auto;
            padding: 0.8rem;
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(3, 8, 14, 0.65);
        }
        .answer-content .visual-image img {
            display: block;
            width: 100%;
            max-height: 600px;
            object-fit: contain;
            border-radius: 9px;
        }
        .answer-content .visual-image figcaption { margin-top: 0.7rem; color: var(--muted); font-size: 0.88rem; }
        .answer-content .visual-loading { color: var(--muted); text-align: center; padding: 1rem; }
        .answer-content .visual-note {
            color: var(--muted);
            font-size: 0.85rem;
            margin: 0.8rem 0;
            padding: 0.65rem 0.8rem;
            border-left: 3px solid var(--cyan);
            background: rgba(56, 189, 248, 0.06);
        }
        .answer-content .visual-fallback { width: 100%; }
        .answer-content .visual-diagram {
            max-width: 100%;
            overflow-x: auto;
            margin: 1rem 0;
            padding: 0.75rem;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: rgba(3, 8, 14, 0.75);
        }
        .answer-content .visual-diagram svg { display: block; max-width: 100%; height: auto; margin: auto; }
        .answer-content .visual-note { color: var(--muted); font-size: 0.85rem; }

        .history-list { display: grid; gap: 0.75rem; }
        .saved-session-list { display: grid; gap: 0.5rem; max-width: 100%; min-width: 0; }
        .history-item {
            display: block;
            width: 100%;
            box-sizing: border-box;
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
            background: rgba(9, 15, 22, 0.6);
            cursor: pointer;
            transition: 0.2s ease;
            overflow: hidden;
            text-align: left;
            min-width: 0;
        }
        .history-item:hover { border-color: rgba(56,189,248,0.4); background: rgba(13, 22, 34, 0.8); }
        .saved-session-list .history-item { padding: 0.65rem 0.75rem; }
        .history-topline { display: flex; justify-content: space-between; gap: 0.75rem; align-items: center; margin-bottom: 0.4rem; flex-wrap: wrap; min-width: 0; }
        .history-query {
            font-weight: 700;
            color: var(--text);
            min-width: 0;
            overflow-wrap: anywhere;
            word-break: break-word;
        }
        .history-meta { font-size: 0.72rem; color: var(--muted); }
        .history-preview {
            font-size: 0.8rem;
            color: #dbeafc;
            line-height: 1.5;
            max-height: 3.4em;
            overflow: hidden;
            overflow-wrap: anywhere;
            word-break: break-word;
        }
        .history-empty { color: var(--muted); font-size: 0.84rem; padding: 0.4rem 0; }

        .auth-gate { position: fixed; inset: 0; z-index: 30; display: grid; place-items: center; padding: 1rem; background: rgba(3,7,18,0.76); backdrop-filter: blur(10px); }
        .auth-gate[hidden] { display: none; }
        .auth-panel {
            width: min(420px, 100%);
            padding: 1.5rem;
            border: 1px solid var(--border);
            border-radius: 18px;
            background: rgba(11, 17, 27, 0.94);
            box-shadow: 0 20px 42px rgba(0,0,0,0.35);
        }
        .auth-panel h2 { margin-bottom: 0.5rem; font-size: 1.45rem; }
        .auth-panel p { margin-bottom: 1rem; color: var(--muted); font-size: 0.9rem; }
        .auth-form { display: grid; gap: 0.8rem; }
        .auth-form input {
            width: 100%;
            padding: 0.8rem 0.9rem;
            border: 1px solid var(--border);
            border-radius: 10px;
            background: rgba(9,15,22,0.7);
            color: var(--text);
            font-size: 0.95rem;
        }
        .auth-form button, .auth-switch { min-height: 42px; border-radius: 10px; cursor: pointer; font-weight: 700; }
        .auth-form button { background: linear-gradient(135deg, var(--cyan), var(--violet)); color: #02101d; border: none; }
        .auth-switch { margin-top: 0.75rem; background: transparent; border: 1px solid var(--border); color: var(--text); }
        .auth-divider { margin: 1rem 0; color: var(--muted); text-align: center; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.12em; }
        .auth-google { width: 100%; min-height: 42px; border-radius: 10px; background: rgba(10, 16, 24, 0.85); border: 1px solid var(--border); color: var(--text); cursor: pointer; font-weight: 700; }
        .auth-google:disabled { opacity: 0.5; cursor: not-allowed; }
        .auth-status { min-height: 1.3em; margin-top: 0.75rem !important; color: #fca5a5 !important; }

        footer { text-align: center; padding: 1.2rem; color: var(--muted); font-size: 0.8rem; }

        @media (max-width: 1100px) {
            .workspace-shell { grid-template-columns: minmax(0, 1fr); }
            .sidebar { position: static; }
            .agents-strip { grid-template-columns: repeat(2, minmax(140px, 1fr)); }
        }

        @media (max-width: 720px) {
            .header-content { flex-wrap: wrap; }

            .config-grid, .metrics-row, .hero-grid { grid-template-columns: 1fr; }
            .agents-strip { grid-template-columns: 1fr; }
            .action-row { align-items: stretch; }
            .quick-tags { width: 100%; }
            .btn-primary { width: 100%; justify-content: center; }
        }
    </style>
</head>
<body>

<header class="topbar">
    <div class="header-content">
        <div class="brand-wrap">
            <span class="brand-badge"></span>
            <div class="header-title">
                <h1>ThinkTank</h1>
            </div>
        </div>

        <div class="account-controls">
            <span id="signedInUser"></span>
            <button id="signOutButton" type="button" hidden>Sign out</button>
        </div>
    </div>
</header>

<section id="authGate" class="auth-gate" aria-labelledby="authTitle">
    <div class="auth-panel">
        <h2 id="authTitle">Sign in to ThinkTank</h2>
        <p>Use your Firebase Authentication account to continue.</p>
        <form id="authForm" class="auth-form">
            <input id="authEmail" type="email" autocomplete="email" placeholder="Email address" required>
            <input id="authPassword" type="password" autocomplete="current-password" placeholder="Password" minlength="6" required>
            <button id="authSubmit" type="submit">Sign in</button>
        </form>
        <div class="auth-divider">or</div>
        <button id="googleSignInButton" class="auth-google" type="button">Continue with Google</button>
        <button id="authModeButton" class="auth-switch" type="button">Create an account</button>
        <p id="authStatus" class="auth-status" role="status" aria-live="polite"></p>
    </div>
</section>

<div class="workspace-shell">
    <aside class="sidebar">
        <div class="sidebar-header">Workspace</div>
        <div class="nav-list">
            <div class="nav-item active" id="activePipelinesNav" role="button" tabindex="0" aria-controls="progressBox"><span class="nav-bullet"></span> Active Pipelines</div>
            <div class="nav-item" id="savedSessionsNav" role="button" tabindex="0" aria-controls="savedSessionsList"><span class="nav-bullet"></span> Saved Sessions</div>
        </div>


    </aside>

    <div class="container">

    <!-- Active Pipelines View -->
    <div id="activePipelinesView" class="view-section">

    <!-- Model Provider & Key Configuration -->
    <div class="config-card">
        <div class="config-header">
            <span>⚙️ LLM Provider & Model Selection</span>
           
        </div>
        <div class="config-grid">
            <div class="form-group">
                <label>Provider</label>
                <select id="providerSelect" class="form-control" onchange="updateModelOptions()">
                    <option value="nvidia-nim" selected>NVIDIA</option>
                    <option value="google-gemini">Google Gemini </option>
                    <option value="openrouter">OpenRouter</option>
                </select>
            </div>
            <div class="form-group">
                <label>Model Architecture</label>
                <select id="modelSelect" class="form-control">
                    <!-- Populated dynamically -->
                </select>
            </div>
        </div>
    </div>

    <!-- Agent Configuration -->
    <div class="config-card" style="margin-top: 1rem;">
        <div class="config-header">
            <span>🧠 Agent Configuration</span>
            <span style="font-size: 0.75rem; color: #7c3aed; font-weight: 500;">Choose a model for each agent in your pipeline</span>
        </div>
        <div class="agents-strip">
            <div class="agent-card">
                <div class="agent-icon">📋</div>
                <div class="agent-name">Planner</div>
                <div class="agent-desc">Task Breakdown</div>
                <select id="plannerModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
            <div class="agent-card">
                <div class="agent-icon">🔍</div>
                <div class="agent-name">Researcher</div>
                <div class="agent-desc">Knowledge Retrieval</div>
                <select id="researcherModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
            <div class="agent-card">
                <div class="agent-icon">✍️</div>
                <div class="agent-name">Executor</div>
                <div class="agent-desc">Drafting Engine</div>
                <select id="executorModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
            <div class="agent-card">
                <div class="agent-icon">📊</div>
                <div class="agent-name">Analyst</div>
                <div class="agent-desc">Data & Visuals</div>
                <select id="analystModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
            <div class="agent-card">
                <div class="agent-icon">🎯</div>
                <div class="agent-name">Critic</div>
                <div class="agent-desc">Scoring & QA (0-10)</div>
                <select id="criticModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
            <div class="agent-card">
                <div class="agent-icon">🎭</div>
                <div class="agent-name">Orchestrator</div>
                <div class="agent-desc">Final Polish</div>
                <select id="orchestratorModelSelect" class="form-control" style="margin-top: 0.75rem; font-size: 0.8rem;"></select>
            </div>
        </div>
    </div>

    <!-- Query Box -->
    <div class="card">
        <div class="input-group">
            <label for="queryInput" style="font-weight: 600; font-size: 0.95rem;">Enter your query or research problem:</label>
            <textarea id="queryInput" placeholder="e.g. Compare Multi-Agent Systems with monolithic AI architectures in terms of bias reduction and fault tolerance."></textarea>
            <div class="dataset-upload">
                <label for="datasetFile">Optional data for charts (CSV, up to 2 MB)</label>
                <input id="datasetFile" type="file" accept=".csv,text/csv">
                <small>Charts use values from this file or a table/CSV in your question. No data will be invented.</small>
            </div>

            <div class="action-row">
                <div class="quick-tags">
                    <span style="font-size: 0.8rem; color: #64748b; margin-right: 0.2rem;">Quick Prompts:</span>
                    <button class="quick-btn" onclick="setQuery('Explain how Multi-Agent Systems solve the problem of single-model bias in AI.')">AI Bias & MAS</button>
                    <button class="quick-btn" onclick="setQuery('Design a resilient microservices architecture for an e-commerce platform.')">Microservices</button>
                    <button class="quick-btn" onclick="setQuery('Explain the principles of Zero-Trust Network Architecture.')">Zero-Trust</button>
                    <button class="quick-btn" onclick="setQuery('Explain how MetaGPT and Blackboard architectures enable autonomous AI coordination.')">MetaGPT & Blackboard</button>
                </div>
                <button class="btn-primary" id="runBtn" onclick="submitQuery()">
                    <span>🚀 Run ThinkTank</span>
                </button>
            </div>
        </div>
    </div>

    <!-- Progress Indicator -->
    <div class="progress-box" id="progressBox">
        <div class="progress-header">
            <span>ThinkTank Agents Collaborating in Real-Time</span>
            <span class="progress-activity" id="progressActivity" aria-live="polite"></span>
        </div>
        <div class="visual-note">If an illustration is useful, image generation may take longer. The text answer remains available if it fails.</div>
        <div class="step-list" id="stepList" aria-label="Agent workflow progress" aria-live="polite">
            <div class="step-item" data-workflow-step="planner" data-status="waiting" data-elapsed-seconds="0">
                <span class="step-phase">Phase 1/5</span>
                <span class="step-agent-icon" aria-hidden="true">📋</span>
                <strong class="step-agent-name">Planner Agent</strong>
                <span class="step-meta">
                    <span class="step-state-icon" aria-hidden="true"></span>
                    <span class="step-status">Waiting</span>
                    <span class="step-duration">—</span>
                </span>
            </div>
            <div class="step-item" data-workflow-step="researcher" data-status="waiting" data-elapsed-seconds="0">
                <span class="step-phase">Phase 2/5</span>
                <span class="step-agent-icon" aria-hidden="true">🔍</span>
                <strong class="step-agent-name">Research Specialist</strong>
                <span class="step-meta">
                    <span class="step-state-icon" aria-hidden="true"></span>
                    <span class="step-status">Waiting</span>
                    <span class="step-duration">—</span>
                </span>
            </div>
            <div class="step-item" data-workflow-step="executor" data-status="waiting" data-elapsed-seconds="0">
                <span class="step-phase">Phase 3/5</span>
                <span class="step-agent-icon" aria-hidden="true">✍️</span>
                <strong class="step-agent-name">Executor Agent</strong>
                <span class="step-meta">
                    <span class="step-state-icon" aria-hidden="true"></span>
                    <span class="step-status">Waiting</span>
                    <span class="step-duration">—</span>
                </span>
            </div>
            <div class="step-item" data-workflow-step="critic" data-status="waiting" data-elapsed-seconds="0">
                <span class="step-phase">Phase 4/5</span>
                <span class="step-agent-icon" aria-hidden="true">🎯</span>
                <strong class="step-agent-name">Critic Agent</strong>
                <span class="step-meta">
                    <span class="step-state-icon" aria-hidden="true"></span>
                    <span class="step-status">Waiting</span>
                    <span class="step-duration">—</span>
                </span>
            </div>
            <div class="step-item" data-workflow-step="orchestrator" data-status="waiting" data-elapsed-seconds="0">
                <span class="step-phase">Phase 5/5</span>
                <span class="step-agent-icon" aria-hidden="true">🎭</span>
                <strong class="step-agent-name">Orchestrator Agent</strong>
                <span class="step-meta">
                    <span class="step-state-icon" aria-hidden="true"></span>
                    <span class="step-status">Waiting</span>
                    <span class="step-duration">—</span>
                </span>
            </div>
        </div>
    </div>

    <!-- Results Area -->
    <div class="results-box card" id="resultsBox">
        <div class="metrics-row" id="metricsRow">
            <div class="metric-card" id="scoreMetricCard">
                <div class="metric-val score-green" id="scoreVal">8.7 / 10</div>
                <div class="metric-label">Quality Score</div>
            </div>
            <div class="metric-card">
                <div class="metric-val" id="revVal">0</div>
                <div class="metric-label">Revision Cycles</div>
            </div>
            <div class="metric-card">
                <div class="metric-val" id="timeVal">1.2s</div>
                <div class="metric-label">Execution Time</div>
            </div>
            <div class="metric-card">
                <div class="metric-val" id="modelBadge" style="color: #2563eb; font-size: 0.95rem; line-height: 1.8;">meta/llama-3.1-8b</div>
                <div class="metric-label">Active Model</div>
            </div>
        </div>

        <div class="tabs">
            <button class="tab-btn active" data-tab-name="final" onclick="showTab('final')">🎭 Final Synthesized Deliverable</button>
            <button class="tab-btn" data-detail-tab data-tab-name="plan" onclick="showTab('plan')">📋 Planner Breakdown</button>
            <button class="tab-btn" data-detail-tab data-tab-name="research" onclick="showTab('research')">🔍 Research Notes</button>
            <button class="tab-btn" data-detail-tab data-tab-name="draft" onclick="showTab('draft')">✍️ Executor Draft</button>
            <button class="tab-btn" data-detail-tab data-tab-name="critique" onclick="showTab('critique')">🎯 Critic Evaluation</button>
        </div>

        <div class="results-actions">
            <button id="downloadResultBtn" class="download-btn" type="button" onclick="downloadCurrentResult()" disabled>Download Result</button>
        </div>

        <div id="tab-final" class="tab-content active answer-content"></div>
        <div id="tab-plan" class="tab-content" data-detail-content></div>
        <div id="tab-research" class="tab-content" data-detail-content></div>
        <div id="tab-draft" class="tab-content" data-detail-content></div>
        <div id="tab-critique" class="tab-content" data-detail-content></div>
    </div>


    </div>

    <!-- Saved Sessions View -->
    <div id="savedSessionsView" class="view-section" style="display: none;">
        <div class="hero-panel">
            <h2>📁 Saved Sessions</h2>
            <p>View and reload previous query executions stored in Firebase.</p>
        </div>
        
        <div id="savedSessionsList" class="history-list" style="margin-top: 1rem;">
            <div class="history-empty">Loading saved sessions...</div>
        </div>
    </div>

</div>



<script src="https://www.gstatic.com/firebasejs/10.14.1/firebase-app-compat.js"></script>
<script src="https://www.gstatic.com/firebasejs/10.14.1/firebase-auth-compat.js"></script>
<script>
let firebaseAuth = null;
let createAccountMode = false;
let currentFinalMarkdown = '';
let generatedImageUrls = [];
let activeFinalRenderId = 0;

function loadVisualLibrary(src, globalName) {
    return new Promise(resolve => {
        const script = document.createElement('script');
        script.src = src;
        script.onload = () => resolve(window[globalName] || null);
        script.onerror = () => resolve(null);
        document.head.appendChild(script);
    });
}

const mermaidLibrary = loadVisualLibrary(
    'https://cdn.jsdelivr.net/npm/mermaid@10.9.3/dist/mermaid.min.js',
    'mermaid'
);
const chartLibrary = loadVisualLibrary(
    'https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js',
    'Chart'
);

function getQuestionNumbers(query) {
    const matches = String(query || '').match(/(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?!\d)/g) || [];
    return new Set(matches.map(value => Number(value.replace(/,/g, '').replace(/%$/, ''))));
}

function chartValuesAreGrounded(chart, query) {
    if (!chart || !['bar', 'line', 'pie'].includes(chart.type) ||
        typeof chart.title !== 'string' || !chart.title.trim() ||
        !Array.isArray(chart.labels) || !chart.labels.length ||
        !Array.isArray(chart.datasets) || !chart.datasets.length ||
        (chart.type === 'pie' && chart.datasets.length !== 1)) return false;

    const questionNumbers = getQuestionNumbers(query);
    const questionText = String(query || '');
    const normalizeWords = value =>
        ` ${String(value || '').toLocaleLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim()} `;
    const normalizedQuestion = normalizeWords(questionText);
    const includesLabel = label => {
        const normalizedLabel = normalizeWords(label);
        return normalizedLabel.trim().length > 0 && normalizedQuestion.includes(normalizedLabel);
    };
    if (!chart.labels.every(includesLabel)) return false;
    return chart.datasets.every(dataset =>
        dataset && typeof dataset.label === 'string' &&
        includesLabel(dataset.label) &&
        Array.isArray(dataset.values) && dataset.values.length === chart.labels.length &&
        dataset.values.every(value =>
            typeof value === 'number' && Number.isFinite(value) &&
            questionNumbers.has(value) && (chart.type !== 'pie' || value >= 0)
        )
    );
}

function structuredChartIsValid(chart) {
    if (!chart || chart.version !== 1 ||
        !['bar', 'line', 'area', 'pie', 'doughnut', 'scatter'].includes(chart.type) ||
        typeof chart.title !== 'string' || !chart.title.trim() ||
        !chart.x_axis || typeof chart.x_axis.label !== 'string' ||
        !chart.y_axis || typeof chart.y_axis.label !== 'string' ||
        !Array.isArray(chart.datasets) || !chart.datasets.length) return false;

    if (chart.type === 'scatter') {
        return chart.datasets.every(dataset =>
            dataset && typeof dataset.label === 'string' &&
            Array.isArray(dataset.data) && dataset.data.length >= 2 &&
            dataset.data.every(point =>
                point && Number.isFinite(point.x) && Number.isFinite(point.y)
            )
        );
    }

    if (!Array.isArray(chart.labels) || chart.labels.length < 2 ||
        (['pie', 'doughnut'].includes(chart.type) && chart.datasets.length !== 1)) return false;
    return chart.datasets.every(dataset =>
        dataset && typeof dataset.label === 'string' &&
        Array.isArray(dataset.data) && dataset.data.length === chart.labels.length &&
        dataset.data.every(value => Number.isFinite(value))
    );
}

function createChartFallback(chart) {
    const table = document.createElement('table');
    table.className = 'visual-fallback';
    const head = document.createElement('thead');
    const headerRow = document.createElement('tr');
    const formatHeader = axis =>
        axis.unit && !axis.label.toLocaleLowerCase().includes(axis.unit.toLocaleLowerCase())
            ? `${axis.label} (${axis.unit})`
            : axis.label;
    const headers = [
        formatHeader(chart.x_axis),
        ...chart.datasets.map(dataset =>
            dataset.unit && !dataset.label.toLocaleLowerCase().includes(dataset.unit.toLocaleLowerCase())
                ? `${dataset.label} (${dataset.unit})`
                : dataset.label
        ),
    ];
    headers.forEach(label => {
        const cell = document.createElement('th');
        cell.textContent = label;
        headerRow.appendChild(cell);
    });
    head.appendChild(headerRow);
    table.appendChild(head);

    const body = document.createElement('tbody');
    const rowCount = chart.type === 'scatter'
        ? Math.min(...chart.datasets.map(dataset => dataset.data.length))
        : chart.labels.length;
    for (let index = 0; index < rowCount; index++) {
        const row = document.createElement('tr');
        const xValue = chart.type === 'scatter'
            ? chart.datasets[0].data[index].x
            : chart.labels[index];
        [xValue, ...chart.datasets.map(dataset =>
            chart.type === 'scatter' ? dataset.data[index].y : dataset.data[index]
        )].forEach(value => {
            const cell = document.createElement('td');
            cell.textContent = String(value);
            row.appendChild(cell);
        });
        body.appendChild(row);
    }
    table.appendChild(body);
    return table;
}

function chartAxisTitle(axis) {
    const label = axis.label.trim();
    const unit = typeof axis.unit === 'string' ? axis.unit.trim() : '';
    return unit && !label.toLocaleLowerCase().includes(unit.toLocaleLowerCase())
        ? `${label} (${unit})`
        : label;
}

function renderStructuredChart(container, chart, Chart) {
    if (!structuredChartIsValid(chart)) {
        throw new Error('The chart data did not pass validation.');
    }

    const figure = document.createElement('figure');
    figure.className = 'visual-chart';
    const title = document.createElement('strong');
    title.textContent = chart.title;
    figure.appendChild(title);
    const canvasContainer = document.createElement('div');
    canvasContainer.className = 'visual-chart-canvas';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', chart.title);
    canvasContainer.appendChild(canvas);
    figure.appendChild(canvasContainer);
    const caption = document.createElement('figcaption');
    caption.className = 'visual-note';
    caption.textContent = `${chart.explanation || ''}${chart.source ? ` Source: ${chart.source}.` : ''}`.trim();
    figure.appendChild(caption);

    if (!Chart) {
        figure.replaceChild(createChartFallback(chart), canvasContainer);
        container.appendChild(figure);
        return;
    }

    const colors = Array.from({length: Math.max(chart.labels.length, chart.datasets.length)}, (_, index) =>
        `hsla(${190 + index * 36}, 82%, 62%, 0.72)`
    );
    const datasets = chart.datasets.map((dataset, index) => ({
        label: dataset.label,
        data: dataset.data,
        unit: dataset.unit || '',
        backgroundColor: ['pie', 'doughnut'].includes(chart.type)
            ? colors
            : colors[index % colors.length],
        borderColor: ['pie', 'doughnut'].includes(chart.type)
            ? colors
            : colors[index % colors.length],
        borderWidth: 2,
        tension: 0.25,
        fill: chart.type === 'area',
        pointRadius: chart.type === 'scatter' ? 4 : undefined,
    }));

    container.appendChild(figure);
    try {
        new Chart(canvas, {
            type: chart.type === 'area' ? 'line' : chart.type,
            data: {
                labels: chart.type === 'scatter' ? undefined : chart.labels,
                datasets,
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {labels: {color: '#e6f1ff'}},
                    tooltip: {
                        callbacks: {
                            label(context) {
                                const value = chart.type === 'scatter'
                                    ? context.raw.y
                                    : context.raw;
                                const unit = context.dataset.unit;
                                return `${context.dataset.label}: ${value}${unit ? ` ${unit}` : ''}`;
                            }
                        }
                    }
                },
                scales: ['pie', 'doughnut'].includes(chart.type) ? {} : {
                    x: {
                        type: chart.type === 'scatter' ? 'linear' : 'category',
                        title: {display: true, text: chartAxisTitle(chart.x_axis), color: '#cbd5e1'},
                        ticks: {color: '#cbd5e1'},
                        grid: {color: 'rgba(148,163,184,0.12)'},
                    },
                    y: {
                        type: 'linear',
                        beginAtZero: chart.type !== 'scatter' &&
                            chart.datasets.every(dataset => dataset.data.every(value => value >= 0)),
                        title: {display: true, text: chartAxisTitle(chart.y_axis), color: '#cbd5e1'},
                        ticks: {color: '#cbd5e1'},
                        grid: {color: 'rgba(148,163,184,0.12)'},
                    },
                },
            },
        });
    } catch (error) {
        console.warn('Could not render a ThinkTank chart:', error);
        figure.replaceChild(createChartFallback(chart), canvasContainer);
    }
}

async function renderGeneratedImage(container, metadata) {
    if (!metadata || !metadata.image_url) return;
    const figure = document.createElement('figure');
    figure.className = 'visual-image';
    const title = document.createElement('strong');
    title.textContent = metadata.title || 'Generated illustration';
    figure.appendChild(title);
    const loading = document.createElement('div');
    loading.className = 'visual-loading';
    loading.textContent = 'Loading generated illustration…';
    figure.appendChild(loading);
    const image = document.createElement('img');
    image.alt = metadata.alt_text || metadata.title || 'AI-generated illustration';
    image.hidden = true;
    const caption = document.createElement('figcaption');
    caption.textContent = metadata.explanation || '';
    figure.append(image, caption);
    container.appendChild(figure);

    if (typeof metadata.image_url !== 'string' ||
        !/^\/api\/images\/[0-9a-f]{32}$/.test(metadata.image_url)) {
        loading.textContent = 'The generated image reference is invalid.';
        return;
    }

    try {
        const response = await fetch(metadata.image_url, {headers: await getAuthHeaders()});
        if (!response.ok) throw new Error(`Image request failed (HTTP ${response.status}).`);
        const blob = await response.blob();
        if (blob.type !== 'image/png') throw new Error('The server did not return a valid PNG image.');
        const objectUrl = URL.createObjectURL(blob);
        generatedImageUrls.push(objectUrl);
        image.onload = () => {
            loading.remove();
            image.hidden = false;
        };
        image.onerror = () => {
            loading.textContent = 'The generated illustration could not be displayed.';
        };
        image.src = objectUrl;
    } catch (error) {
        loading.textContent = error.message || 'The generated illustration could not be loaded.';
    }
}

async function renderFinalVisuals(container, query, visualPayload = {}) {
    const diagramBlocks = Array.from(container.querySelectorAll('pre code.language-mermaid'));
    if (diagramBlocks.length) {
        const mermaid = await mermaidLibrary;
        if (mermaid) {
            mermaid.initialize({startOnLoad: false, securityLevel: 'strict', theme: 'dark'});
            for (const [index, code] of diagramBlocks.entries()) {
                try {
                    const rendered = await mermaid.render(
                        `thinktank-diagram-${Date.now()}-${index}`,
                        code.textContent,
                    );
                    const diagram = document.createElement('div');
                    diagram.className = 'visual-diagram';
                    diagram.innerHTML = rendered.svg;
                    code.closest('pre').replaceWith(diagram);
                } catch (error) {
                    console.warn('Could not render a ThinkTank diagram:', error);
                }
            }
        }
    }

    if (visualPayload.chart) {
        try {
            renderStructuredChart(container, visualPayload.chart, await chartLibrary);
        } catch (error) {
            console.warn('Could not render the structured ThinkTank chart:', error);
            const note = document.createElement('div');
            note.className = 'visual-note';
            note.textContent = 'The chart could not be displayed, but the answer is available.';
            container.appendChild(note);
        }
    }

    const chartBlocks = Array.from(container.querySelectorAll('pre code.language-thinktank-chart'));
    if (chartBlocks.length) {
        const Chart = await chartLibrary;
        for (const code of chartBlocks) {
            try {
                const chart = JSON.parse(code.textContent);
                if (!chartValuesAreGrounded(chart, query)) continue;
                if (!Chart) continue;
                const wrapper = document.createElement('div');
                wrapper.className = 'visual-chart';
                const canvas = document.createElement('canvas');
                wrapper.appendChild(canvas);
                const colors = chart.labels.map((_, index) =>
                    `hsla(${190 + index * 36}, 82%, 62%, 0.72)`
                );
                const datasets = chart.datasets.map((dataset, index) => ({
                    label: dataset.label,
                    data: dataset.values,
                    backgroundColor: chart.type === 'pie' ? colors : colors[index % colors.length],
                    borderColor: chart.type === 'pie' ? colors : colors[index % colors.length],
                    borderWidth: 2,
                    tension: 0.25,
                }));
                code.closest('pre').replaceWith(wrapper);
                new Chart(canvas, {
                    type: chart.type,
                    data: {labels: chart.labels, datasets},
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            title: {display: true, text: chart.title, color: '#e6f1ff'},
                            legend: {labels: {color: '#e6f1ff'}},
                        },
                        scales: chart.type === 'pie' ? {} : {
                            x: {ticks: {color: '#cbd5e1'}, grid: {color: 'rgba(148,163,184,0.12)'}},
                            y: {
                                beginAtZero: chart.datasets.every(dataset =>
                                    dataset.values.every(value => value >= 0)
                                ),
                                ticks: {color: '#cbd5e1'},
                                grid: {color: 'rgba(148,163,184,0.12)'},
                            },
                        },
                    },
                });
            } catch (error) {
                console.warn('Could not render a ThinkTank chart:', error);
            }
        }
    }

    if (visualPayload.generated_image) {
        await renderGeneratedImage(container, visualPayload.generated_image);
    }
    [visualPayload.visual_message, visualPayload.image_error].filter(Boolean).forEach(message => {
        const note = document.createElement('div');
        note.className = 'visual-note';
        note.textContent = message;
        container.appendChild(note);
    });
}

function renderFinalAnswer(markdown, renderedHtml, query, visualPayload = {}) {
    const container = document.getElementById('tab-final');
    generatedImageUrls.forEach(url => URL.revokeObjectURL(url));
    generatedImageUrls = [];
    activeFinalRenderId++;
    currentFinalMarkdown = String(markdown || '');
    if (typeof renderedHtml === 'string') {
        container.innerHTML = renderedHtml;
    } else {
        container.textContent = currentFinalMarkdown;
    }
    void renderFinalVisuals(container, query, visualPayload).catch(error => {
        console.warn('Could not render final-answer visuals:', error);
    });
    return activeFinalRenderId;
}

async function generateIllustration(plan, queryId, renderId) {
    const container = document.getElementById('tab-final');
    const status = document.createElement('div');
    status.className = 'visual-note';
    status.textContent = 'Generating illustration…';
    container.appendChild(status);

    try {
        const response = await fetch('/api/image-generation', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', ...await getAuthHeaders()},
            body: JSON.stringify({illustration_plan: plan, query_id: queryId || null})
        });
        const data = await response.json();
        if (!response.ok || !data.success) {
            throw new Error(data.error || 'The illustration could not be generated.');
        }
        if (renderId !== activeFinalRenderId) return;
        status.remove();
        await renderGeneratedImage(container, data.generated_image);
        if (data.history_updated === false) {
            console.warn('The illustration was generated but could not be saved to query history.');
        }
        await loadUserHistory();
    } catch (error) {
        if (renderId !== activeFinalRenderId) return;
        status.textContent = `Illustration unavailable: ${error.message}`;
    }
}

function formatAuthErrorMessage(error) {
    const code = error && error.code ? error.code : '';
    const messageMap = {
        'auth/invalid-email': 'Please enter a valid email address.',
        'auth/user-disabled': 'This account has been disabled.',
        'auth/user-not-found': 'No account found for that email.',
        'auth/wrong-password': 'Incorrect password.',
        'auth/invalid-credential': 'Incorrect email or password.',
        'auth/email-already-in-use': 'An account with this email already exists.',
        'auth/weak-password': 'Your password is too weak. Use at least 6 characters.',
        'auth/network-request-failed': 'Network error. Please try again.',
        'auth/too-many-requests': 'Too many attempts. Please try again later.',
        'auth/requires-recent-login': 'Please sign in again and try once more.'
    };

    return messageMap[code] || (error && error.message ? error.message : 'Authentication failed. Please try again.');
}

async function initializeFirebaseAuth() {
    const status = document.getElementById('authStatus');
    try {
        const response = await fetch('/api/firebase-config');
        const data = await response.json();
        if (!response.ok || !data.configured) {
            throw new Error(data.error || 'Firebase web configuration is missing on the server.');
        }

        firebase.initializeApp(data.firebase_config);
        firebaseAuth = firebase.auth();
        firebaseAuth.onAuthStateChanged(async user => {
            document.getElementById('authGate').hidden = Boolean(user);
            document.getElementById('signedInUser').textContent = user ? (user.email || user.displayName || 'Signed in') : '';
            document.getElementById('signOutButton').hidden = !user;
            if (user) {
                await updateModelOptions();
                await loadUserHistory();
            } else if (document.getElementById('savedSessionsList')) {
                document.getElementById('savedSessionsList').innerHTML = '<div class="history-empty">Sign in to view your saved sessions.</div>';
            }
        });
    } catch (error) {
        status.textContent = error.message;
        document.getElementById('authSubmit').disabled = true;
        document.getElementById('googleSignInButton').disabled = true;
        document.getElementById('authModeButton').disabled = true;
    }
}

document.getElementById('authForm').addEventListener('submit', async event => {
    event.preventDefault();
    const email = document.getElementById('authEmail').value.trim();
    const password = document.getElementById('authPassword').value;
    const status = document.getElementById('authStatus');
    const submit = document.getElementById('authSubmit');
    status.textContent = '';
    submit.disabled = true;
    try {
        if (createAccountMode) {
            await firebaseAuth.createUserWithEmailAndPassword(email, password);
        } else {
            await firebaseAuth.signInWithEmailAndPassword(email, password);
        }
    } catch (error) {
        status.textContent = formatAuthErrorMessage(error);
    } finally {
        submit.disabled = false;
    }
});

document.getElementById('authModeButton').addEventListener('click', () => {
    createAccountMode = !createAccountMode;
    document.getElementById('authTitle').textContent = createAccountMode ? 'Create a ThinkTank account' : 'Sign in to ThinkTank';
    document.getElementById('authSubmit').textContent = createAccountMode ? 'Create account' : 'Sign in';
    document.getElementById('authPassword').autocomplete = createAccountMode ? 'new-password' : 'current-password';
    document.getElementById('authModeButton').textContent = createAccountMode ? 'Back to sign in' : 'Create an account';
});

document.getElementById('googleSignInButton').addEventListener('click', async () => {
    const status = document.getElementById('authStatus');
    const button = document.getElementById('googleSignInButton');
    status.textContent = '';
    button.disabled = true;
    try {
        const provider = new firebase.auth.GoogleAuthProvider();
        await firebaseAuth.signInWithPopup(provider);
    } catch (error) {
        status.textContent = formatAuthErrorMessage(error);
    } finally {
        button.disabled = false;
    }
});

document.getElementById('signOutButton').addEventListener('click', () => firebaseAuth.signOut());

async function getAuthHeaders() {
    if (!firebaseAuth || !firebaseAuth.currentUser) throw new Error('Please sign in first.');
    return { Authorization: `Bearer ${await firebaseAuth.currentUser.getIdToken()}` };
}

const MODEL_PROVIDER_LABELS = {
    'google-gemini': 'Google Gemini',
    'nvidia-nim': 'NVIDIA',
    'openrouter': 'OpenRouter',
};

const PREFERRED_MODELS = {
    'google-gemini': 'gemini-3.1-flash-lite'
};

function getModelArchitectureGroup(modelId, provider) {
    const modelName = modelId.split('/').pop().toLowerCase();
    const providerLabel = MODEL_PROVIDER_LABELS[provider] || provider;
    let family;

    if (provider === 'google-gemini') {
        const gemini = modelName.match(/^(gemini)-(\d+(?:\.\d+)?)/);
        const gemma = modelName.match(/^(gemma)-(\d+(?:\.\d+)?)/);
        if (gemini) family = `Gemini ${gemini[2]} series`;
        else if (gemma) family = `Gemma ${gemma[2]} series`;
        else family = 'Other Google models';
    } else if (provider === 'nvidia-nim') {
        family = `${modelName.split('-')[0].replace(/^./, letter => letter.toUpperCase())} family`;
    } else {
        family = `${providerLabel} models`;
    }

    return `${providerLabel} · ${family}`;
}

function populateModelSelect(select, modelOptions, defaultModel, providerMap) {
    select.innerHTML = '';
    if (!modelOptions.length) {
        const emptyOption = document.createElement('option');
        emptyOption.value = '';
        emptyOption.textContent = 'No models available';
        select.appendChild(emptyOption);
        return;
    }

    const groups = new Map();
    modelOptions.forEach(modelId => {
        const provider = providerMap[modelId] || '';
        const groupLabel = getModelArchitectureGroup(modelId, provider);
        if (!groups.has(groupLabel)) {
            const group = document.createElement('optgroup');
            group.label = groupLabel;
            groups.set(groupLabel, group);
            select.appendChild(group);
        }

        const option = document.createElement('option');
        option.value = modelId;
        option.textContent = modelId;
        groups.get(groupLabel).appendChild(option);
    });

    if (defaultModel && modelOptions.includes(defaultModel)) {
        select.value = defaultModel;
    } else {
        select.value = modelOptions[0];
    }
}

const PROVIDER_ORDER = ['google-gemini', 'nvidia-nim', 'openrouter'];
let mergedModelProviderMap = {};
let modelCatalogRequestId = 0;

function buildModelProviderMap(catalog) {
    const providerMap = {};
    for (const provider of PROVIDER_ORDER) {
        catalog[provider].forEach(modelId => {
            providerMap[modelId] = provider;
        });
    }
    return providerMap;
}

function renderModelOptions(catalog, preferredProvider, preserveSelections = false) {
    const modelSelect = document.getElementById('modelSelect');
    const previousModel = modelSelect.value;
    const modelOptions = Array.from(new Set(Object.values(catalog).flat()));
    const preferredModel = PREFERRED_MODELS[preferredProvider];
    const defaultModel = preferredModel && catalog[preferredProvider]?.includes(preferredModel)
        ? preferredModel
        : catalog[preferredProvider]?.[0] || modelOptions[0] || '';

    populateModelSelect(modelSelect, modelOptions, defaultModel, mergedModelProviderMap);
    if (preserveSelections && modelOptions.includes(previousModel)) {
        modelSelect.value = previousModel;
    }

    const agentSelectIds = [
        'plannerModelSelect',
        'researcherModelSelect',
        'executorModelSelect',
        'criticModelSelect',
        'orchestratorModelSelect',
        'analystModelSelect',
    ];
    agentSelectIds.forEach(agentId => {
        const select = document.getElementById(agentId);
        if (!select) return;
        const previousAgentModel = select.value;
        populateModelSelect(select, modelOptions, defaultModel, mergedModelProviderMap);
        if (preserveSelections && modelOptions.includes(previousAgentModel)) {
            select.value = previousAgentModel;
        }
    });

    if (modelSelect.value && mergedModelProviderMap[modelSelect.value]) {
        document.getElementById('providerSelect').value = mergedModelProviderMap[modelSelect.value];
    }
    modelSelect.disabled = modelSelect.options.length === 0 || !modelSelect.value;
}

async function loadVerifiedModelCatalog() {
    const verifiedResponse = await fetch('/api/model-catalog');
    const verifiedData = await verifiedResponse.json();
    if (!verifiedResponse.ok) {
        throw new Error(verifiedData.error || 'Could not load the verified model catalog');
    }

    return Object.fromEntries(PROVIDER_ORDER.map(provider => [
        provider,
        Array.isArray(verifiedData.models[provider]) ? verifiedData.models[provider] : []
    ]));
}

async function refreshLiveModelCatalog(catalog, requestId) {
    if (firebaseAuth && firebaseAuth.currentUser) {
        try {
            const headers = await getAuthHeaders();
            const liveCatalogs = await Promise.all(PROVIDER_ORDER.map(async provider => {
                try {
                    const response = await fetch(`/api/models?provider=${encodeURIComponent(provider)}`, {
                        headers
                    });
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.error || 'Could not load models');
                    return {
                        provider,
                        models: Array.isArray(data.models) ? data.models : []
                    };
                } catch (error) {
                    console.warn(`Could not refresh ${provider} models; keeping verified models:`, error);
                    return null;
                }
            }));
            if (requestId !== modelCatalogRequestId || !firebaseAuth.currentUser) return;
            liveCatalogs.forEach(liveCatalog => {
                if (!liveCatalog) return;
                catalog[liveCatalog.provider] = Array.from(new Set([
                    ...liveCatalog.models,
                    ...catalog[liveCatalog.provider]
                ]));
            });
            mergedModelProviderMap = buildModelProviderMap(catalog);
            renderModelOptions(catalog, document.getElementById('providerSelect').value, true);
        } catch (error) {
            console.warn('Could not refresh live models; keeping verified models:', error);
        }
    }
}

async function updateModelOptions() {
    const requestId = ++modelCatalogRequestId;
    const provider = document.getElementById('providerSelect').value;
    const modelSelect = document.getElementById('modelSelect');
    modelSelect.innerHTML = '';
    modelSelect.disabled = true;

    const loadingOption = document.createElement('option');
    loadingOption.value = '';
    loadingOption.textContent = 'Loading models...';
    modelSelect.appendChild(loadingOption);

    try {
        const catalog = await loadVerifiedModelCatalog();
        if (requestId !== modelCatalogRequestId) return;
        mergedModelProviderMap = buildModelProviderMap(catalog);
        renderModelOptions(catalog, provider);
        void refreshLiveModelCatalog(catalog, requestId);
    } catch (error) {
        if (requestId !== modelCatalogRequestId) return;
        modelSelect.innerHTML = '';
        const errorOption = document.createElement('option');
        errorOption.value = '';
        errorOption.textContent = `Could not load models: ${error.message}`;
        modelSelect.appendChild(errorOption);
        modelSelect.disabled = true;
    }
}

function getSelectedAgentModels() {
    const agentNames = ['planner', 'researcher', 'executor', 'critic', 'orchestrator', 'analyst'];
    const mapping = {};
    for (const agentName of agentNames) {
        const select = document.getElementById(`${agentName}ModelSelect`);
        if (select && select.value) {
            mapping[agentName] = {
                provider: mergedModelProviderMap[select.value],
                model_name: select.value
            };
        }
    }
    return mapping;
}

updateModelOptions();
initializeFirebaseAuth();

function selectWorkspaceSection(navId, viewName) {
    document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
    const navItem = document.getElementById(navId);
    if (navItem) navItem.classList.add('active');
    
    // Hide all views
    const activePipelinesView = document.getElementById('activePipelinesView');
    const savedSessionsView = document.getElementById('savedSessionsView');
    
    if (viewName === 'activePipelines') {
        if (activePipelinesView) activePipelinesView.style.display = 'flex';
        if (savedSessionsView) savedSessionsView.style.display = 'none';
    } else if (viewName === 'savedSessions') {
        if (activePipelinesView) activePipelinesView.style.display = 'none';
        if (savedSessionsView) savedSessionsView.style.display = 'block';
        loadUserHistory();
    }
}

function bindWorkspaceNavigation() {
    const activePipelinesNav = document.getElementById('activePipelinesNav');
    const savedSessionsNav = document.getElementById('savedSessionsNav');
    const bindings = [
        [activePipelinesNav, 'activePipelinesNav', 'activePipelines'],
        [savedSessionsNav, 'savedSessionsNav', 'savedSessions'],
    ];

    bindings.forEach(([navItem, navId, targetId]) => {
        if (!navItem) return;
        navItem.addEventListener('click', () => selectWorkspaceSection(navId, targetId));
        navItem.addEventListener('keydown', event => {
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                selectWorkspaceSection(navId, targetId);
            }
        });
    });
}

bindWorkspaceNavigation();

function setQuery(text) {
    document.getElementById('queryInput').value = text;
}

function renderHistoryResult(entry) {
    // Switch to Active Pipelines view to show the result
    selectWorkspaceSection('activePipelinesNav', 'activePipelines');
    
    document.getElementById('queryInput').value = entry.query || '';
    document.getElementById('resultsBox').classList.add('active');
    const finalOutput = entry.final_output || 'No final output saved for this query.';
    updateScoreMetric(entry.final_score);
    updateResultTabs(entry.final_score !== null && entry.final_score !== undefined);
    document.getElementById('revVal').textContent = entry.revision_count || 0;
    document.getElementById('timeVal').textContent = (entry.elapsed_seconds || 0).toFixed(1) + 's';
    document.getElementById('modelBadge').textContent = entry.model || 'Saved model';

    renderFinalAnswer(finalOutput, entry.final_html, entry.query, {
        chart: entry.chart,
        generated_image: entry.generated_image,
        image_error: entry.image_error,
        visual_message: entry.visual_message,
    });
    document.getElementById('tab-plan').textContent = entry.plan || 'No planner breakdown was saved for this result.';
    document.getElementById('tab-research').textContent = entry.research || 'No research notes were saved for this result.';
    document.getElementById('tab-draft').textContent = entry.draft || 'No executor draft was saved for this result.';
    document.getElementById('tab-critique').textContent = entry.critique || 'No critic evaluation was saved for this result.';
    document.getElementById('providerSelect').value = entry.provider || document.getElementById('providerSelect').value;
    updateDownloadButtonState(finalOutput);
}

function updateScoreMetric(score) {
    const scoreCard = document.getElementById('scoreMetricCard');
    const hasScore = score !== null && score !== undefined && score !== '' && Number.isFinite(Number(score));
    scoreCard.hidden = !hasScore;
    scoreCard.closest('.metrics-row').classList.toggle('without-score', !hasScore);
    if (hasScore) {
        document.getElementById('scoreVal').textContent = Number(score).toFixed(1) + ' / 10';
    }
}

function updateResultTabs(showDetails) {
    document.getElementById('metricsRow').hidden = !showDetails;
    document.querySelectorAll('[data-detail-tab]').forEach(tab => { tab.hidden = !showDetails; });
    document.querySelectorAll('[data-detail-content]').forEach(tab => {
        tab.hidden = !showDetails;
        if (!showDetails) tab.classList.remove('active');
    });

    if (!showDetails) {
        document.querySelectorAll('.tab-btn').forEach(tab => tab.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
        document.querySelector('.tabs .tab-btn').classList.add('active');
        document.getElementById('tab-final').classList.add('active');
    }
}

function updateDownloadButtonState(content) {
    const button = document.getElementById('downloadResultBtn');
    const hasContent = Boolean((content || '').trim());
    button.disabled = !hasContent;
}

function downloadCurrentResult() {
    const finalText = currentFinalMarkdown.trim();
    if (!finalText) {
        alert('There is no result available to download yet.');
        return;
    }

    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    const fileName = `thinktank-result-${timestamp}.txt`;
    const blob = new Blob([finalText], { type: 'text/plain;charset=utf-8' });
    const link = document.createElement('a');
    const url = URL.createObjectURL(blob);

    link.href = url;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
}

function renderHistoryEntries(entries, targetList, emptyMessage) {
    targetList.innerHTML = '';

    if (!entries.length) {
        targetList.innerHTML = `<div class="history-empty">${emptyMessage}</div>`;
        return;
    }

    entries.forEach(entry => {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'history-item';
        item.style.width = '100%';
        item.style.textAlign = 'left';
        item.addEventListener('click', () => renderHistoryResult(entry));

        const date = entry.created_at ? new Date(entry.created_at).toLocaleString() : 'Unknown date';
        const preview = entry.final_output ? String(entry.final_output).slice(0, 160) : 'No final result saved.';
        item.innerHTML = `
            <div class="history-topline">
                <div class="history-query">${(entry.query || 'Untitled query').slice(0, 64)}</div>
                <div class="history-meta">${entry.final_score !== null && entry.final_score !== undefined ? Number(entry.final_score).toFixed(1) + '/10' : '—'}</div>
            </div>
            <div class="history-meta">${date} • ${entry.provider || 'unknown'} • ${entry.model || 'N/A'}</div>
            <div class="history-preview">${preview}</div>
        `;
        targetList.appendChild(item);
    });
}

async function loadUserHistory() {
    const historyList = document.getElementById('historyList');
    const savedSessionsList = document.getElementById('savedSessionsList');

    if (historyList) {
        historyList.innerHTML = '<div class="history-empty">Loading recent queries...</div>';
    }
    if (savedSessionsList) {
        savedSessionsList.innerHTML = '<div class="history-empty">Loading saved sessions...</div>';
    }

    try {
        const res = await fetch('/api/history', { headers: await getAuthHeaders() });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Could not load history');

        const entries = Array.isArray(data.history) ? data.history : [];
        if (historyList) {
            renderHistoryEntries(entries, historyList, 'No saved queries yet. Run your first ThinkTank workflow to create history.');
        }
        if (savedSessionsList) {
            renderHistoryEntries(entries, savedSessionsList, 'No saved sessions yet. Run a workflow to create one.');
        }
    } catch (error) {
        if (historyList) {
            historyList.innerHTML = '<div class="history-empty" style="color: #b91c1c;">' + error.message + '</div>';
        }
        if (savedSessionsList) {
            savedSessionsList.innerHTML = '<div class="history-empty" style="color: #b91c1c;">' + error.message + '</div>';
        }
    }
}

function showTab(name) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

    const trigger = document.querySelector(`.tab-btn[data-tab-name="${name}"]`);
    if (trigger) trigger.classList.add('active');
    const target = document.getElementById('tab-' + name);
    if (target) target.classList.add('active');
}

function updateWorkflowProgress(stage, status, elapsedSeconds) {
    const stageToStep = {
        'Planning': 'planner',
        'Research': 'researcher',
        'Execution': 'executor',
        'Orchestrator': 'orchestrator',
    };
    const stageLabels = {
        'Planning': 'Planner Agent',
        'Research': 'Research Specialist',
        'Execution': 'Executor Agent',
        'Orchestrator': 'Orchestrator Agent',
        'Analyst': 'Data & Visual Analyst',
        'Quick response': 'Quick Response',
    };
    const isCritiqueStage = /^Critique attempt [0-9]+$/.test(stage || '');
    const stepKey = isCritiqueStage ? 'critic' : stageToStep[stage];
    const label = isCritiqueStage ? 'Critic Agent' : stageLabels[stage] || stage || 'Workflow';
    const statusLabels = {
        running: 'In progress',
        completed: 'Completed',
        failed: 'Failed',
    };
    const statusLabel = statusLabels[status] || 'Waiting';
    const elapsed = Number(elapsedSeconds);
    const elapsedLabel = Number.isFinite(elapsed) && elapsed >= 0
        ? ` · ${elapsed.toFixed(1)}s`
        : '';
    const activity = document.getElementById('progressActivity');

    if (!stepKey) {
        activity.textContent = `${label} · ${statusLabel}${elapsedLabel}`;
        return;
    }

    const row = document.querySelector(`[data-workflow-step="${stepKey}"]`);
    if (!row) throw new Error(`The progress row for ${label} is missing.`);
    row.dataset.status = status;
    row.querySelector('.step-status').textContent = statusLabel;
    if ((status === 'completed' || status === 'failed') && Number.isFinite(elapsed) && elapsed >= 0) {
        const totalElapsed = Number(row.dataset.elapsedSeconds || 0) + elapsed;
        row.dataset.elapsedSeconds = String(totalElapsed);
        row.querySelector('.step-duration').textContent = `${totalElapsed.toFixed(1)}s`;
    }
    activity.textContent = `${label} · ${statusLabel}${elapsedLabel}`;
}

function resetWorkflowProgress() {
    document.querySelectorAll('#stepList .step-item').forEach(row => {
        row.dataset.status = 'waiting';
        row.dataset.elapsedSeconds = '0';
        row.querySelector('.step-status').textContent = 'Waiting';
        row.querySelector('.step-duration').textContent = '—';
    });
    document.getElementById('progressActivity').textContent = '';
}

async function consumeQueryEventStream(response, onEvent) {
    const contentType = response.headers.get('Content-Type') || '';
    if (!response.ok || !contentType.includes('text/event-stream')) {
        const body = await response.text();
        let errorMessage = body || `Request failed (HTTP ${response.status})`;
        try {
            const errorData = JSON.parse(body);
            errorMessage = errorData.error || errorMessage;
        } catch (error) {
            // Preserve a non-JSON server response as the visible error.
        }
        throw new Error(errorMessage);
    }
    if (!response.body) throw new Error('The server did not start a progress stream.');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const dispatch = async block => {
        let eventName = 'message';
        const dataLines = [];
        for (const line of block.split('\\n')) {
            if (line.startsWith('event:')) eventName = line.slice(6).trim();
            else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
        }
        if (dataLines.length) await onEvent(eventName, JSON.parse(dataLines.join('\\n')));
    };

    while (true) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), {stream: !done}).replace(/\\r\\n/g, '\\n');
        let boundary = buffer.indexOf('\\n\\n');
        while (boundary !== -1) {
            await dispatch(buffer.slice(0, boundary));
            buffer = buffer.slice(boundary + 2);
            boundary = buffer.indexOf('\\n\\n');
        }
        if (done) break;
    }
    if (buffer.trim()) await dispatch(buffer);
}

async function submitQuery() {
    const query = document.getElementById('queryInput').value.trim();
    if (!query) { alert('Please enter a query'); return; }
    const datasetFile = document.getElementById('datasetFile').files[0];
    if (datasetFile && datasetFile.size > 2 * 1024 * 1024) {
        alert('CSV uploads must be 2 MB or smaller.');
        return;
    }

    let dataset_csv;
    if (datasetFile) {
        try {
            dataset_csv = await datasetFile.text();
        } catch (error) {
            alert('The selected CSV file could not be read.');
            return;
        }
    }

    const model = document.getElementById('modelSelect').value;
    const provider = mergedModelProviderMap[model] || document.getElementById('providerSelect').value;
    const agent_models = getSelectedAgentModels();

    const runBtn = document.getElementById('runBtn');
    const progressBox = document.getElementById('progressBox');
    const resultsBox = document.getElementById('resultsBox');

    runBtn.disabled = true;
    resultsBox.classList.remove('active');
    progressBox.classList.add('active');
    resetWorkflowProgress();
    let resultData = null;
    let resultRenderId = null;

    try {
        const res = await fetch('/api/query', {
            method: 'POST',
            headers: {'Content-Type': 'application/json', ...await getAuthHeaders()},
            body: JSON.stringify({query, provider, model, agent_models, dataset_csv})
        });
        await consumeQueryEventStream(res, (eventName, eventData) => {
            if (eventName === 'progress') {
                updateWorkflowProgress(
                    eventData.stage,
                    eventData.status,
                    eventData.elapsed_seconds
                );
            } else if (eventName === 'result') {
                resultData = eventData;
                const finalOutput = eventData.final_output || eventData.error ||
                    'The task completed without a response. Please check the server logs and try again.';
                progressBox.classList.remove('active');
                resultsBox.classList.add('active');
                runBtn.disabled = false;

                updateScoreMetric(eventData.final_score);
                updateResultTabs(eventData.final_score !== null && eventData.final_score !== undefined);
                document.getElementById('revVal').textContent = eventData.revision_count || 0;
                document.getElementById('timeVal').textContent =
                    (eventData.elapsed_seconds || 1.4).toFixed(1) + 's';
                document.getElementById('modelBadge').textContent = model.split('/').pop();
                resultRenderId = renderFinalAnswer(finalOutput, eventData.final_html, query, {
                    chart: eventData.chart,
                    generated_image: eventData.generated_image,
                    image_error: eventData.image_error,
                    visual_message: eventData.visual_message,
                });
                document.getElementById('tab-plan').textContent =
                    eventData.plan || 'No planner breakdown was produced for this result.';
                document.getElementById('tab-research').textContent =
                    eventData.research || 'No research notes were produced for this result.';
                document.getElementById('tab-draft').textContent =
                    eventData.draft || 'No executor draft was produced for this result.';
                document.getElementById('tab-critique').textContent =
                    eventData.critique || 'No critic evaluation was produced for this result.';
                updateDownloadButtonState(finalOutput);
            } else if (eventName === 'history' && resultData) {
                Object.assign(resultData, eventData);
                if (eventData.history_warning) {
                    const warning = document.createElement('div');
                    warning.className = 'visual-note';
                    warning.textContent = eventData.history_warning;
                    document.getElementById('tab-final').appendChild(warning);
                }
                if (resultData.illustration_plan && resultRenderId === activeFinalRenderId) {
                    void generateIllustration(
                        resultData.illustration_plan,
                        resultData.query_id,
                        resultRenderId
                    );
                }
                void loadUserHistory();
            }
        });
        if (!resultData) throw new Error('The server closed the progress stream before returning a result.');

    } catch(err) {
        alert('Error: ' + err.message);
        progressBox.classList.remove('active');
        runBtn.disabled = false;
    }
}

</script>
</body>
</html>
"""


class ThinkTankHandler(http.server.SimpleHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _start_event_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.flush()

    def _send_sse_event(self, event_name, payload):
        event_data = json.dumps(payload, default=str, separators=(",", ":"))
        try:
            self.wfile.write(
                f"event: {event_name}\ndata: {event_data}\n\n".encode("utf-8")
            )
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            logger.info("Query client disconnected while streaming progress.")

    def _require_firebase_user(self):
        authorization = self.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            self._send_json(401, {"error": "Sign in to use ThinkTank."})
            return False

        try:
            user = verify_firebase_id_token(authorization.removeprefix("Bearer "))
            return user
        except ValueError as error:
            self._send_json(401, {"error": str(error)})
        except RuntimeError as error:
            self._send_json(503, {"error": str(error)})
        return False

    def do_GET(self):
        if self.path in ["/", "/index.html"]:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
        elif self.path == "/api/firebase-config":
            firebase_config = {
                "apiKey": Config.FIREBASE_API_KEY,
                "authDomain": Config.FIREBASE_AUTH_DOMAIN,
                "projectId": Config.FIREBASE_PROJECT_ID,
                "appId": Config.FIREBASE_APP_ID,
            }
            configured = all(firebase_config.values())
            response_data = {
                "configured": configured,
                "firebase_config": firebase_config if configured else None,
                "error": None if configured else "Firebase web configuration is missing on the server.",
            }
            self._send_json(200 if configured else 503, response_data)
        elif self.path == "/api/model-catalog":
            self._send_json(200, {"models": get_public_model_catalog()})
        elif self.path.startswith("/api/models?"):
            if not self._require_firebase_user():
                return
            provider = urllib.parse.parse_qs(
                urllib.parse.urlsplit(self.path).query
            ).get("provider", [""])[0]
            if provider not in {"google-gemini", "nvidia-nim", "openrouter"}:
                response_data = {"error": "Unsupported provider"}
                status = 400
            else:
                try:
                    thinktank = ThinkTank(provider=provider)
                    response_data = {
                        "models": thinktank.list_available_models(provider),
                        "default_model": thinktank.model,
                    }
                    status = 200
                except Exception as error:
                    response_data = {"error": str(error)}
                    status = 502

            self._send_json(status, response_data)
        elif self.path.startswith("/api/history"):
            firebase_user = self._require_firebase_user()
            if not firebase_user:
                return
            try:
                parsed = urllib.parse.urlsplit(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                limit = int(params.get("limit", ["10"])[0])
                limit = max(1, min(limit, 25))
                history = fetch_user_query_history(firebase_user.get("uid"), limit=limit)
                self._send_json(200, {"history": history})
            except Exception as error:
                self._send_json(500, {"error": str(error)})
        elif re.fullmatch(r"/api/images/[0-9a-f]{32}", urllib.parse.urlsplit(self.path).path):
            firebase_user = self._require_firebase_user()
            if not firebase_user:
                return
            image_id = urllib.parse.urlsplit(self.path).path.rsplit("/", 1)[-1]
            try:
                image_bytes = load_user_image(image_id, firebase_user.get("uid"))
            except ImageGenerationError as error:
                self._send_json(500, {"error": str(error)})
                return
            if image_bytes is None:
                self._send_json(404, {"error": "Generated image not found."})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(image_bytes)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(image_bytes)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/image-generation":
            firebase_user = self._require_firebase_user()
            if not firebase_user:
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 1:
                    raise ValueError("Request body is empty.")
                if length > MAX_IMAGE_REQUEST_BYTES:
                    self._send_json(413, {"error": "Image-generation request is too large."})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")

                illustration_plan = ThinkTank._normalize_illustration_plan(
                    payload.get("illustration_plan")
                )
                query_id = payload.get("query_id")
                if query_id is not None and (
                    not isinstance(query_id, str)
                    or not re.fullmatch(
                        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                        query_id,
                    )
                ):
                    raise ValueError("The saved query identifier is invalid.")

                generated_image = generate_and_store_image(
                    illustration_plan["prompt"],
                    firebase_user.get("uid"),
                )
                generated_image.update({
                    "title": illustration_plan["title"],
                    "alt_text": illustration_plan["alt_text"],
                    "explanation": illustration_plan["explanation"],
                })

                history_updated = None
                if query_id is not None:
                    try:
                        update_query_visuals_in_firestore(
                            firebase_user.get("uid"),
                            query_id,
                            generated_image,
                        )
                        history_updated = True
                    except Exception:
                        logger.exception("Could not save generated illustration to query history")
                        history_updated = False

                self._send_json(200, {
                    "success": True,
                    "generated_image": generated_image,
                    "history_updated": history_updated,
                })
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                self._send_json(400, {"success": False, "error": str(error)})
            except ImageGenerationError as error:
                logger.warning("Image generation was unavailable: %s", error)
                self._send_json(502, {"success": False, "error": str(error)})
            except Exception:
                logger.exception("Image-generation request failed")
                self._send_json(500, {
                    "success": False,
                    "error": "The illustration could not be generated. The text answer is still available.",
                })
        elif self.path == "/api/query":
            firebase_user = self._require_firebase_user()
            if not firebase_user:
                return
            stream_started = False
            response_sent = False
            history_completed = False
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 1:
                    raise ValueError("Request body is empty.")
                if length > MAX_QUERY_BODY_BYTES:
                    self._send_json(413, {"error": "Request is too large. CSV uploads are limited to 2 MB."})
                    return
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")

                query = payload.get("query", "")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("Enter a question before submitting.")
                provider = payload.get("provider", "")
                model = payload.get("model", "nvidia/nemotron-3.5-lightning-30b-a3b")
                agent_models = payload.get("agent_models") or {}
                dataset = extract_dataset(query, payload.get("dataset_csv"))

                # Initialize ThinkTank using .env API keys
                tt = ThinkTank(provider=provider, model_name=model, agent_models=agent_models)
                self._start_event_stream()
                stream_started = True
                pipeline_result = tt.process_query(
                    query,
                    dataset=dataset,
                    progress_callback=lambda event: self._send_sse_event("progress", event),
                )

                # Build response data using the PipelineResult
                response_data = {
                    "query": pipeline_result.query,
                    "plan": str(pipeline_result.plan) if pipeline_result.plan is not None else None,
                    "research": str(pipeline_result.research) if pipeline_result.research is not None else None,
                    "draft": str(pipeline_result.draft) if pipeline_result.draft is not None else None,
                    "critique": str(pipeline_result.critique) if pipeline_result.critique is not None else None,
                    "final_score": pipeline_result.final_score,
                    "revision_count": pipeline_result.revision_count,
                    "final_output": str(pipeline_result.final_output) if pipeline_result.final_output is not None else None,
                    "elapsed_seconds": pipeline_result.elapsed_seconds,
                    "success": pipeline_result.success,
                    "chart": pipeline_result.chart,
                    "illustration_plan": pipeline_result.illustration_plan,
                    "generated_image": None,
                    "image_error": None,
                    "visual_message": pipeline_result.visual_message,
                    "history_pending": True,
                }
                response_data["final_html"] = render_answer_markdown(
                    response_data.get("final_output", ""),
                    response_data.get("query", ""),
                )
                self._send_sse_event("result", response_data)
                response_sent = True

                try:
                    query_record = save_query_result_to_firestore(
                        user_uid=firebase_user.get("uid"),
                        query=query,
                        provider=provider,
                        model=model,
                        result_payload=response_data,
                    )
                except Exception:
                    logger.exception("Could not save generated task result to Firestore")
                    response_data["history_saved"] = False
                    response_data["history_warning"] = (
                        "The answer was generated, but could not be saved to history. "
                        "Configure Firestore credentials to enable saved history."
                    )
                else:
                    response_data["query_id"] = query_record["query_id"]
                    response_data["result_id"] = query_record["result_id"]
                    response_data["history_saved"] = True
                response_data["history_pending"] = False
                history_completed = True

            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as e:
                # API key validation error
                response_data = {
                    "success": False,
                    "error": f"Invalid request or configuration: {str(e)}",
                    "final_output": f"⚠️ Request Error\n\n{str(e)}",
                    "final_score": 0,
                    "revision_count": 0,
                    "elapsed_seconds": 0,
                    "query_id": str(uuid.uuid4()),
                    "result_id": str(uuid.uuid4()),
                }
            except ConnectionError:
                logger.warning("Could not connect to the selected AI provider after retries.")
                response_data = {
                    "success": False,
                    "error": (
                        "Could not connect to the selected AI provider. Check your internet connection "
                        "and DNS/proxy settings, then try again."
                    ),
                    "final_output": (
                        "⚠️ AI Provider Connection Error\n\n"
                        "Could not connect to the selected AI provider. "
                        "Check your internet connection and DNS/proxy settings, then try again."
                    ),
                    "final_score": 0,
                    "revision_count": 0,
                    "elapsed_seconds": 0,
                    "query_id": str(uuid.uuid4()),
                    "result_id": str(uuid.uuid4()),
                }
            except Exception as e:
                # Other errors
                response_data = {
                    "success": False,
                    "error": f"Pipeline Error: {str(e)}",
                    "final_output": (
                        f"⚠️ Processing Error\n\n{str(e)}\n\n"
                        "Please try again. If the problem persists, check your provider configuration "
                        "and server logs."
                    ),
                    "final_score": 0,
                    "revision_count": 0,
                    "elapsed_seconds": 0,
                    "query_id": str(uuid.uuid4()),
                    "result_id": str(uuid.uuid4()),
                }

            if not response_sent:
                response_data["final_html"] = render_answer_markdown(
                    response_data.get("final_output", ""),
                    response_data.get("query", ""),
                )
            if stream_started:
                if not response_sent:
                    self._send_sse_event("result", response_data)
                if history_completed:
                    self._send_sse_event("history", {
                        "query_id": response_data.get("query_id"),
                        "result_id": response_data.get("result_id"),
                        "history_saved": response_data.get("history_saved"),
                        "history_warning": response_data.get("history_warning"),
                    })
            else:
                self._send_json(200, response_data)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        pass


class ThinkTankHTTPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def run_server():
    # Fix Windows console encoding
    import sys
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except AttributeError:
            import codecs
            sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')

    server_address = ("", PORT)
    with ThinkTankHTTPServer(server_address, ThinkTankHandler) as httpd:
        print(f"🚀 ThinkTank Web Interface running at: http://localhost:{PORT}")
        print("🔑 API Key Management: All providers (Google Gemini, NVIDIA NIM) require valid API keys")
        print("📊 Status: Ready for secure API key validation and management")
        print("🔧 Commands available via CLI key manager")
        httpd.serve_forever()


if __name__ == "__main__":
    run_server()
