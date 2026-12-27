# ThinkTank - Quick Start Guide

## 🎉 ThinkTank is Ready!

ThinkTank can be started locally using the web interface or command-line interface.

## 🚀 How to Run ThinkTank

### Option 1: Web Interface (Recommended)
From the project directory, start the browser interface:
```bash
venv\Scripts\activate
python web_app.py
```
Then open http://localhost:8505 and sign in with Firebase Authentication.

### Option 2: Command Line Interface (CLI)
```bash
venv\Scripts\activate
python main.py
```

Then enter your queries when prompted.

## 🧠 What ThinkTank Does

ThinkTank is a Multi-Agent System where 6 specialized AI agents collaborate:

1. **📋 Planner** - Breaks down your query into subtasks
2. **🔍 Researcher** - Gathers relevant information
3. **✍️ Executor** - Creates initial draft responses
4. **📊 Analyst** - Validates supplied data and plans useful visuals
5. **🎯 Critic** - Reviews relevance, accuracy, and quality
6. **🎭 Orchestrator** - Synthesizes the final response

## 📝 Example Queries

Try asking ThinkTank:
- "Explain quantum computing in simple terms"
- "Write a business plan for a coffee shop"
- "Create a study guide for machine learning basics"
- "Explain blockchain technology to a 10-year-old"
- "Compare these monthly values: paste a CSV block or upload a CSV to plot them"

## ⚙️ Configuration

Your configuration is in `.env`:
- Add a provider key such as `GOOGLE_API_KEY`, `NVIDIA_API_KEY`, or `OPENROUTER_API_KEY`
- OpenRouter defaults to `openai/gpt-4o-mini`; set `OPENROUTER_MODEL` to select another model
- Quality threshold: 7/10 (adjustable in `utils/config.py`)
- Max revision attempts: 3

## 🛠️ Project Structure

```
ThinkTank/
├── agents/          # Agent definitions (planner, researcher, etc.)
├── tasks/           # Task definitions for each phase
├── utils/           # Configuration and utilities
├── app.py           # Streamlit web interface
├── main.py          # CLI interface
└── .env             # Environment configuration
```

## 📊 Features

✅ Multi-agent collaboration  
✅ Automated quality assurance loop  
✅ Web + CLI interfaces  
✅ Configurable quality thresholds  
✅ Works with multiple LLM providers  
✅ Responsive Markdown, Mermaid diagrams, and validated data charts  
✅ Optional Gemini-generated illustrations when useful  

## 🔧 Troubleshooting

If you encounter issues:
1. Make sure virtual environment is activated: `source venv/Scripts/activate`
2. Check dependencies: `pip list | grep -E "crewai|streamlit"`
3. View logs: Check `thinktank.log` file
4. Restart Streamlit: Stop with Ctrl+C and run `streamlit run app.py`

## 📚 More Information

See `ThinkTank_Project_Guide.md` for detailed documentation and architecture.

---

**Created:** September 25, 2026  
**Status:** ✅ Ready to Use
