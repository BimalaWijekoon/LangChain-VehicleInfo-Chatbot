# 🚗 LangChain VehicleInfo Chatbot

An AI-powered vehicle assistant that uses semantic embeddings and vector similarity search to answer vehicle questions, compare models, and provide recommendations.

This project includes:
- A **Streamlit web app** for interactive chat and analytics
- A **CLI launcher** for installing dependencies, running tests, and starting interfaces
- A **vector database layer** (ChromaDB + Sentence Transformers)
- A **sample vehicle dataset + FAQ knowledge base**

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [How to Run](#-how-to-run)
- [Testing](#-testing)
- [How It Works](#-how-it-works)
- [Known Limitations](#-known-limitations)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔍 Overview

The chatbot combines:
1. **Dataset-driven knowledge** (vehicle specs + FAQ entries)
2. **Vector embeddings** for semantic understanding
3. **Similarity search** to retrieve relevant context
4. **Intent detection + preference extraction** to tailor responses

Unlike static rule-based bots, it retrieves semantically related content from a vector store and formats answers based on user intent (recommendation, comparison, specifications, or general query).

---

## ✨ Features

### AI & Retrieval
- Semantic search using `sentence-transformers`
- Persistent vector storage via `ChromaDB`
- FAQ and vehicle knowledge retrieval
- Context-aware responses and conversation tracking

### Vehicle Assistant Capabilities
- Vehicle recommendations based on user needs
- Side-by-side comparison style outputs
- Specification and fuel-efficiency lookups
- Budget-aware guidance from extracted preferences

### User Interfaces
- **Streamlit UI** with:
  - Chat assistant
  - Vector search explorer
  - Dataset analytics
  - System stats
- **CLI launcher** (`run_chatbot.py`) for common workflows

---

## 🧰 Tech Stack

- **Language:** Python
- **NLP/Embeddings:** Sentence Transformers, Transformers, Torch
- **Vector DB:** ChromaDB
- **Data Processing:** Pandas, NumPy, scikit-learn
- **UI:** Streamlit, Plotly
- **Data Collection Utilities:** requests, BeautifulSoup4

See pinned and minimum versions in [`requirements.txt`](./requirements.txt).

---

## 📁 Project Structure

```text
LangChain-VehicleInfo-Chatbot/
├── advanced_vehicle_chatbot.py   # Chatbot logic (intent, preference extraction, responses)
├── vector_database.py            # ChromaDB manager and similarity search
├── vehicle_data_collector.py     # Sample dataset creation/loading + FAQ data
├── streamlit_app.py              # Streamlit web app
├── run_chatbot.py                # CLI menu launcher
├── test_advanced_chatbot.py      # End-to-end style test script
├── vehicle_dataset.csv           # Sample vehicle dataset
├── requirements.txt              # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python **3.8+**
- `pip`
- Recommended: virtual environment

### 1) Clone and enter project

```bash
git clone https://github.com/BimalaWijekoon/LangChain-VehicleInfo-Chatbot.git
cd LangChain-VehicleInfo-Chatbot
```

### 2) Create and activate virtual environment

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Option A: Streamlit web app (recommended)

```bash
streamlit run streamlit_app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

### Option B: Interactive console chatbot

```bash
python advanced_vehicle_chatbot.py
```

### Option C: Menu-driven launcher

```bash
python run_chatbot.py
```

The launcher provides options to:
1. Install requirements
2. Run tests
3. Run console chatbot
4. Run Streamlit app

---

## 🧪 Testing

This repository uses a script-based test flow:

```bash
python test_advanced_chatbot.py
```

The test script validates:
- Initialization of vector database + chatbot
- Intent detection behavior
- Preference extraction and response generation
- Vehicle and FAQ search retrieval

> Note: There is currently no `pytest`-based test suite; tests are executed through the script above.

---

## 🧠 How It Works

1. **Data Loading**
   - Vehicle data is loaded from CSV or generated from built-in sample records.
   - FAQ entries are defined in `VEHICLE_FAQ_DATA`.

2. **Embedding + Indexing**
   - Documents are embedded using `all-MiniLM-L6-v2`.
   - Vehicle and FAQ records are stored in a Chroma collection.

3. **Query Processing**
   - User input is analyzed for intent and preferences.
   - Semantic retrieval pulls relevant vehicles/FAQs.

4. **Response Generation**
   - Response handler formats recommendation, comparison, spec, or general answer.
   - Conversation history and learned preferences are retained in session memory.

---

## ⚠️ Known Limitations

- Some file paths in source code use Windows-style defaults (for dataset/vector persistence).
- Initial dependency installation can be heavy due to ML packages (`torch`, `transformers`, `sentence-transformers`).
- Data is sample/demo data and not connected to live automotive APIs.

---

## 🛠️ Troubleshooting

### `ModuleNotFoundError` (e.g., `chromadb`, `streamlit`)

Install dependencies in the active environment:

```bash
pip install -r requirements.txt
```

### Streamlit command not found

Use module form:

```bash
python -m streamlit run streamlit_app.py
```

### Slow first startup

First run may take longer while models are downloaded and cached.

### Vector DB reset

If you need to clear stored vector data:

```bash
python -c "from vector_database import VectorDatabase; VectorDatabase().clear_collection()"
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make focused changes
4. Validate by running `python test_advanced_chatbot.py`
5. Open a pull request

---

## 📝 License

This project is for educational and demonstration purposes. Vehicle data in this repository is simulated sample data.
