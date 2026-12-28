# 🔍 Ask Your PDF – Powered by LangChain & OpenAI

A lightweight Question Answering (QA) system that lets you upload a PDF and ask questions about its content — built using **LangChain** and **OpenAI** for retrieval-augmented generation (RAG), with a simple **Streamlit** frontend.

## Run locally

Use Python 3.12 (the version tested here) and an OpenAI API key with access to the embedding and chat models. You can start the interface without a key. Processing a PDF and asking questions use the OpenAI API and may incur charges.

### First-time setup

If you already have the project, open a terminal in the folder containing `app.py`. If you also have a working `venv`, skip to [Start the app](#start-the-app). Otherwise, clone the repository if needed.

```bash
git clone https://github.com/vijendharv/doc-qa-bot.git
cd doc-qa-bot
```

Create a virtual environment to keep this project's dependencies separate from your other Python projects. Choose the commands for your system.

**macOS or Linux** (with Python 3.12 available as `python3`)

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Start the app

From the project folder, activate the environment in each new terminal with `source venv/bin/activate` on macOS or Linux, or `.\venv\Scripts\Activate.ps1` in Windows PowerShell. If you just completed setup, it is already active.

```bash
python -m streamlit run app.py --server.address localhost
```

Open [http://localhost:8501](http://localhost:8501) or the URL printed in the terminal. Leave the terminal running while you use the app.

1. Enter your **OpenAI API Key** in the sidebar. Keep it out of source files and Git.
2. Choose a PDF with selectable text. Processing sends the extracted text to OpenAI.
3. Click **Process Document** and wait for processing to finish.
4. Type a question in the chat box, then expand **Sources** to review the retrieved passages.

### Stop and restart

Press **Ctrl+C** in the terminal to stop Streamlit. Run `deactivate` to leave the virtual environment. Next time, repeat [Start the app](#start-the-app). The environment retains the installed packages, but a new session requires you to process the PDF again.

## Architecture

![Two parallel flows show how a PDF becomes a local FAISS index and how each question uses that index to retrieve passages for OpenAI.](docs/architecture.svg)

[Open the full-size diagram](docs/architecture.svg) · [Explore the implementation](app.py)

### 1. Process a PDF

When you click **Process Document**, Streamlit passes the upload to `DocumentQABot`. LangChain’s `PyPDFLoader` extracts text page by page. `RecursiveCharacterTextSplitter` splits it into chunks of up to 1,000 characters with a target overlap of 200 characters to preserve context across boundaries.

OpenAI’s `text-embedding-3-small` converts each chunk into a vector representing its meaning. The app keeps the FAISS index and associated text in memory for the Streamlit session. Subsequent questions reuse this index.

### 2. Ask a question

The same embedding model converts the question into a vector. FAISS finds up to three similar chunks, so a question about “paid leave” can retrieve a passage about “vacation days.” LangChain’s `RetrievalQA` combines those passages with the question in one prompt. The chat model defaults to `gpt-5.6-terra` and can be changed with `OPENAI_CHAT_MODEL`.

Streamlit shows the answer and the first 200 characters of each retrieved chunk under **Sources**. These excerpts show what the model received. Chat history is displayed in the session, but previous turns are not included in the next prompt.

### What leaves your computer?

When you run the app locally, PDF parsing and similarity search happen on your machine. **All extracted text chunks** go to OpenAI for embedding during processing. Each question goes to OpenAI for embedding and again with the retrieved text for answer generation.
