# ThinkTank - Multi-Agent System

A collaborative multi-agent system where specialized AI agents work together to solve complex problems.

## Features

- **Multiple Specialized Agents**: Planner, Researcher, Executor, Analyst, Critic, and Orchestrator
- **Quality Assurance Loop**: Automated critique and revision process
- **Web Interface**: Responsive, Firebase-authenticated browser dashboard
- **CLI Support**: Command-line interface for quick queries
- **Validated Charts**: Bar, line, area, pie, doughnut, and scatter charts from user-provided data
- **AI-Generated Illustrations**: Optional Gemini image generation when an illustration helps explain the answer

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your AI provider keys and Firebase web app configuration
```

4. Configure Firebase Authentication:
   - Create a Firebase project and register a web app in the Firebase console.
   - In **Authentication → Sign-in method**, enable **Email/Password**.
   - Copy the web app's API key, auth domain, project ID, and app ID into the `FIREBASE_*` entries in `.env`.
   - Sign-in token validation uses Firebase Authentication and does not require a service-account file.
   - To enable Firestore history, configure Firebase Admin credentials with Google Application Default Credentials, or set `GOOGLE_APPLICATION_CREDENTIALS` to a service-account JSON path. Never commit that JSON file. The app can still generate answers without Firestore credentials, but it cannot save query history.

The login page supports email/password sign-in and account creation. The server validates Firebase ID tokens before serving models or processing queries.

## Usage

### CLI Version
```bash
python main.py
```

### Web Interface
```bash
python web_app.py
```

## System Architecture

```
User Query → Planner → Researcher → Executor → Analyst → Critic → Orchestrator → Final Output
                                                   ↑       ↓
                                                   └─ Loop ┘
                                                (If revision needed)
```

The research and review stages receive the original question as well as prior
stage findings. The final agent synthesizes the relevant plan, research, draft,
and critique rather than joining agent responses together. Answers render as
Markdown in the web interface. When useful, process and architecture diagrams
can render from Mermaid blocks.

Simple greetings and similarly short requests use one Quick Response call;
complex requests continue through the full multi-agent workflow. The web
interface streams actual stage start/completion updates and displays the text
answer before optional illustration generation finishes.

The Analyst creates charts only from numerical data supplied in the question
(CSV blocks or Markdown tables) or an uploaded CSV. Uploads are limited to 2 MB;
values and units are validated, and missing or invented values are not plotted.
Supported chart types are bar, line, area, pie, doughnut, and scatter.

When an illustration would materially help, ThinkTank uses the Google Gen AI
SDK and the existing server-side Google API key to generate an actual image.
Generated images are stored outside the served project directory and are only
available to the signed-in user. Image-generation failures do not block the
text answer. Only the image prompt is sent for generation, and the request
disables server-side interaction storage. Google model access, quota, and
billing may apply.

## Configuration

Edit `utils/config.py` or `.env` file to adjust:
- Model parameters (temperature, max tokens)
- Quality thresholds
- Revision attempt limits

The model selectors group choices by provider and model family. Google Gemini defaults to
`gemini-3.1-flash-lite`; set `MODEL_NAME` in `.env` to override that default.
OpenRouter is available through `OPENROUTER_API_KEY` and defaults to
`openai/gpt-4o-mini`; set `OPENROUTER_MODEL` to use a different OpenRouter model ID.

# tinktang
