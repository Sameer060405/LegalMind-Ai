# LegalMind AI

An AI-powered legal analytics platform that lets you upload legal documents, ask questions about them using RAG, visualize crime statistics, and predict case outcomes using machine learning.

## Features

- **Document Q&A** — Upload PDF or TXT legal documents and ask natural language questions. Answers are grounded in the document using Retrieval-Augmented Generation (RAG), not AI hallucination.
- **Crime Analytics Dashboard** — Interactive charts (Bar, Line, Pie) visualizing crime data across Indian states, years, and crime types using real aggregations.
- **Case Outcome Prediction** — Random Forest model predicts Win / Lose / Settle for a case given evidence score, witness count, prior record, and case type, with feature importance breakdown.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Python 3.11 |
| AI / RAG | Gemini 1.5 Flash, LangChain, ChromaDB |
| ML | Scikit-learn (Random Forest), Joblib |
| Data | Pandas, NumPy, SQLite |
| Frontend | React 18, Vite, TailwindCSS, Recharts |
| PDF Parsing | PyPDF2, LangChain Text Splitters |

## Project Structure

```
LegalMind Ai/
├── backend/
│   ├── main.py               # FastAPI app, routes, lifespan
│   ├── rag.py                # RAG pipeline (embed, index, query)
│   ├── document_processor.py # PDF/TXT extraction and chunking
│   ├── analytics.py          # Crime data aggregations
│   ├── predictor.py          # Random Forest training and inference
│   ├── database.py           # SQLite CRUD
│   ├── utils.py              # File validation helpers
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── App.jsx           # Router and navbar
│       ├── Upload.jsx        # Document upload page
│       ├── Chat.jsx          # RAG Q&A page
│       └── Dashboard.jsx     # Analytics and prediction page
└── data/
    └── crime_data.csv        # Crime statistics dataset
```

## Setup

### Prerequisites
- Python 3.11
- Node.js 18+
- Gemini API key — get one free at [aistudio.google.com](https://aistudio.google.com/app/apikey)

### Backend

```bash
cd "LegalMind Ai"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate         # Mac/Linux

cd backend
pip install -r requirements.txt
```

Copy the example env file and add your Gemini API key:

```bash
copy .env.example .env              # Windows
# cp .env.example .env              # Mac/Linux
```

Edit `.env`:
```
GEMINI_API_KEY=AIzaSy...your_key_here
```

Start the backend:
```bash
# From the backend/ directory
..\.venv\Scripts\python.exe -m uvicorn main:app --reload   # Windows
# uvicorn main:app --reload                                 # Mac/Linux (with venv active)
```

Backend runs at `http://localhost:8000`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/documents` | List uploaded documents |
| POST | `/upload` | Upload a PDF or TXT file |
| POST | `/ask` | Ask a question about a document |
| GET | `/analytics` | Get crime statistics |
| POST | `/predict` | Predict case outcome |
| GET | `/model-info` | Random Forest model metadata |

## How RAG Works

1. Upload a document → text is extracted, cleaned, and split into 500-character chunks
2. On first question, chunks are embedded using Gemini `text-embedding-004` and stored in ChromaDB
3. The question is embedded and the 4 most similar chunks are retrieved via cosine similarity
4. Retrieved chunks are sent as context to Gemini 1.5 Flash, which generates a grounded answer
5. Source chunks are returned alongside the answer for transparency

## License

MIT
