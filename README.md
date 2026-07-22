# 🤖 MATBOT – MATLAB Intelligent Assistant

MATBOT is an AI-powered MATLAB assistant built with **Streamlit**, **Google Gemini**, **LangChain**, and **ChromaDB**. It helps users answer MATLAB-related questions using Retrieval-Augmented Generation (RAG), Wikipedia search, web search, and image-to-text extraction.

---

# Features

- 🔐 User Login & Signup Authentication
- 💬 MATLAB Question Answering
- 📚 RAG using Chroma Vector Database
- 🤖 Google Gemini Integration
- 🌐 Wikipedia Search
- 🔎 Tavily Web Search
- 🖼 Image-to-Text (OCR)
- 📝 Chat History
- ⚡ Streamlit Web Interface

---

# Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Backend |
| Streamlit | Web Application |
| Google Gemini | LLM |
| LangChain | AI Pipeline |
| ChromaDB | Vector Database |
| HuggingFace Embeddings | Text Embeddings |
| EasyOCR | Image Text Extraction |
| OpenCV | Image Processing |
| Wikipedia API | Knowledge Source |
| Tavily Search | Web Search |

---

# Project Structure

```
matbot_final/
│
├── app.py                     # AI pipeline (Gemini + RAG)
├── main.py                    # Streamlit application
├── functions.py               # Login & user management
├── Img2Txt.py                 # OCR module
├── nlp.py                     # NLP utilities
├── logo.png                   # Application logo
├── user_data.json             # User database
├── requirements.txt           # Dependencies
├── .env.example               # API key template
├── SETUP.md                   # Installation guide
├── DATA_ISSUE_README.md       # Dataset notes
│
└── ingestion_scripts/
    ├── embed_pdf.py
    └── embed_pdf_txt.py
```

---

# System Architecture

```
               User
                 │
                 ▼
         Streamlit Interface
                 │
        ┌────────┴────────┐
        │                 │
        ▼                 ▼
 Authentication      User Query
        │                 │
        ▼                 ▼
  User Database      Query Processing
                          │
         ┌────────────────┼────────────────┐
         │                │                │
         ▼                ▼                ▼
   Chroma VectorDB   Wikipedia API   Tavily Search
         │                │                │
         └────────────────┼────────────────┘
                          │
                          ▼
                    Google Gemini
                          │
                          ▼
                    Final Response
                          │
                          ▼
                       Streamlit
```

---

# Application Flow

```text
Start
  │
  ▼
Launch Streamlit
  │
  ▼
User Login / Signup
  │
  ▼
Home Dashboard
  │
  ▼
User enters MATLAB Question
  │
  ▼
Retrieve Relevant Documents
  │
  ├── Chroma Vector DB
  ├── Wikipedia
  └── Tavily Search
  │
  ▼
Context Generation
  │
  ▼
Google Gemini
  │
  ▼
Generate Final Answer
  │
  ▼
Display Response
  │
  ▼
End
```

---

# Installation

Clone the repository

```bash
git clone <repository-url>
cd matbot_final
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

### macOS/Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create `.env`

```
GEMINI_API_KEY=YOUR_API_KEY
TAVILY_API_KEY=YOUR_API_KEY
```

Run the project

```bash
streamlit run main.py
```


# Required API Keys

- Google Gemini API Key
- Tavily Search API Key


# Main Modules

### `main.py`

- Streamlit UI
- Session Management
- Authentication
- Application Flow


### `app.py`

- Embedding Model
- ChromaDB
- Gemini Integration
- Response Generation


### `functions.py`

- Login
- Signup
- Password Hashing
- User Storage


### `Img2Txt.py`

- OCR
- Image Processing
- Text Extraction


### `ingestion_scripts/`

Creates embeddings from PDF documents and stores them inside ChromaDB.


# Dependencies

- Streamlit
- LangChain
- LangChain Community
- LangChain HuggingFace
- LangChain Chroma
- ChromaDB
- Google Generative AI
- Sentence Transformers
- EasyOCR
- OpenCV
- Wikipedia
- Tavily Python
- bcrypt
- python-dotenv

---

# Future Improvements

- Conversation Memory
- Multiple LLM Support
- PDF Upload from UI
- Voice Input
- Chat Export
- User Profile Management
- Docker Deployment
- Cloud Deployment (Streamlit Cloud/AWS/Azure)

# Matbot
