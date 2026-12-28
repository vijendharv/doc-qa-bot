# 🔍 Ask Your PDF – Powered by LangChain & OpenAI

A lightweight Question Answering (QA) system that lets you upload a PDF and ask questions about its content — built using **LangChain** and **OpenAI** for retrieval-augmented generation (RAG), with a simple **Streamlit** frontend.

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
