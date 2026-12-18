# PhishGuard AI - Phishing URL Detection (AI/ML Project)

PhishGuard AI is a phishing URL detection project that combines **machine learning models**, **rule-based URL/security analysis**, and an optional **local LLM (Ollama)** explanation layer.

## What this project includes (AI/ML)

### ML / DL models
- **RNN/LSTM URL classifier (TensorFlow/Keras)**  
  - Trained in `Phishing_Detect_RNN.ipynb` (Embedding + LSTM + structured features).
  - Artifacts: `rnn_phishing_model.h5`, `tokenizer.pkl`, `scaler.pkl`.
- **Custom PyTorch models (implemented in `novel/`)**
  - `url_bert.py` – URL-BERT style transformer (character-level) for URL classification.
  - `phish_llm.py` – PhishLLM (custom transformer for phishing URL/threat patterns).
  - `dna_embeddings.py` – DNA-inspired URL embedding model.
  - `phish_rag_v2.py` – experimental RAG/retrieval architecture (knowledge graph + DNA index).
- **Saved model artifacts (`models/`)**
  - `phish_llm_pretrained.pt`, `phish_llm_finetuned.pt`
  - `dna_embeddings.pt`
  - `phish_rag_v2/` (`model.pt`, `dna_vectors.npy`, `dna_metadata.json`, `knowledge_graph.json`)

### LLM used
- **Ollama `llama3.2:1b`** (local LLM) for human-readable risk explanation (`core/real_analyzer.py`, and optional RAG analysis in `novel/phish_rag.py`).

### Feature engineering / analysis components
- URL feature extraction (`core/feature_extractor.py`)
- DNA-style URL encoding (`novel/dna_encoder.py`)
- Rule-based + dataset-assisted URL risk analyzer (`core/real_analyzer.py`, `core/dataset_integration.py`)
- WAF-style input threat scanning (`core/waf.py`)

## How prediction works (current app)
- The Flask app (`app.py`) returns:
  - **Rule-based/security analysis** verdict (primary response)
  - **ML predictor output** (RNN/URL-BERT/DNA-feature based, when available)
  - **DNA encoding/evolution metadata**
  - **LLM explanation** (if Ollama is running)

This makes the system hybrid (ML + rules + LLM explanation), which is useful for both detection and explainability.

## Project structure (actual)

```text
Phishingdetectionok/
├── app.py                         # Flask app / API endpoints
├── core/
│   ├── predictor.py               # ML predictor (RNN/URL-BERT/DNA scoring)
│   ├── real_analyzer.py           # Rule-based + dataset + Ollama explanation
│   ├── feature_extractor.py       # URL feature extraction
│   ├── dataset_integration.py     # Dataset-driven pattern stats
│   ├── waf.py                     # WAF-style scanning
│   └── security.py                # Validation/rate-limit/audit helpers
├── novel/
│   ├── dna_encoder.py
│   ├── url_bert.py
│   ├── phish_llm.py
│   ├── dna_embeddings.py
│   ├── phish_rag.py
│   ├── phish_rag_v2.py
│   ├── evolution_engine.py
│   └── explainer.py
├── training/
│   ├── train_all.py
│   └── train_new_models.py
├── data/
│   └── dataset_phishing.csv
├── models/                        # Saved model artifacts
├── templates/                     # UI templates
├── static/                        # Frontend assets
├── Phishing_Detect_RNN.ipynb      # RNN/LSTM training notebook
├── rnn_phishing_model.h5          # Trained RNN model
├── tokenizer.pkl
├── scaler.pkl
└── requirements.txt
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Run Ollama for LLM explanations
```bash
ollama pull llama3.2:1b
```

### 3. Run the app
```bash
python app.py
```

Open: `http://localhost:5000`

## API endpoints
- `POST /analyze` – full analysis (rule-based + DNA + ML prediction + LLM explanation)
- `POST /quick-check` – quick analysis
- `POST /analyze-embeddings` – DNA embedding output for a URL
- `POST /waf/scan` – WAF-style scan
- `GET /evolution-report` – evolution/pattern report
- `GET /stats` – system stats

## Notes
- This repository contains both **working detection logic** and **experimental/custom model implementations**.
- If you submit this as an AI/ML project, include your training/evaluation results (accuracy, precision, recall, F1, confusion matrix) from the notebook/training scripts for the model you report.
- Some components depend on local environment/tools (e.g., Ollama, TensorFlow/PyTorch setup).
