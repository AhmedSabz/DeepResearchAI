# DeepResearch AI — Local UI

An interactive Streamlit dashboard for the DeepResearch AI
autonomous multi-agent research system.

## Features

- Interactive research workspace
- LangGraph execution tracking
- Citation-grounded research reports
- Evidence and quotation explorer
- Research history
- Markdown and JSON exports
- Interactive ML benchmark visualizations
- Backend health diagnostics
- Offline demonstration mode

## Installation

Activate the existing Python virtual environment.

```powershell
python -m pip install -r requirements-ui.txt
```

## Testing

```powershell
python test_ui_backend.py
python test_planner.py
python test_source_quality.py
python test_search_reliability.py
python test_citation_grounding.py
```

## Running the Application

Ensure Ollama is running and qwen2.5:3b is installed.

Configure TAVILY_API_KEY in the existing .env file.

```powershell
python -m streamlit run app.py
```

Open http://localhost:8501.

## Application Pages

### Research

Enter a research question, configure the maximum research
rounds, and execute the autonomous research workflow.

### History

Save, revisit, download, and delete locally stored reports.

### Benchmarks

Explore historical model training, SciFact retrieval,
CUDA inference, GPU memory, and research quality benchmarks.

### Backend Health

Inspect the PyTorch configuration, CUDA availability,
local model checkpoint, Ollama connection, and graph compilation.

## Offline Demo

The offline demo uses synthetic evidence to demonstrate
the interface without calling Ollama or Tavily.

## Limitations

- Automated verification does not guarantee factual accuracy.
- Citation identifier validity does not establish semantic support.
- Local LLM inference can take several minutes.
- Research quality may vary across questions.
- Optimized research quality regressed on the five-question benchmark.
- Historical GPU benchmarks do not represent current CPU performance.
- Research history is stored locally in plaintext.
- The application is intended for local use, not public deployment.
- The existing backend and trained models must be installed separately.

## Technology Stack

- Python
- Streamlit
- Plotly
- LangGraph
- PyTorch
- CUDA
- Hugging Face
- FAISS
- BM25
- Ollama
- Tavily