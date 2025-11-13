
# Local RAG with Dynamic Memory

This project demonstrates an advanced, 100% local Retrieval-Augmented Generation (RAG) agent. It uses LangChain to orchestrate a Streamlit chat application where a user interacts with an AI-powered NPC. The NPC's responses are grounded by querying two local ChromaDB vector stores in parallel: a static database for fixed lore and a dynamic database that saves summaries of each conversation, creating a persistent, evolving memory. All components, including the `llama3.2` LLM and `nomic-embed-text` embedding model, are served locally via Ollama, ensuring zero API costs and full data privacy.

## Features

* **Dual-Source Retrieval:** Queries run in parallel against two ChromaDB vector stores:
  * **Static (`lore_db`):** A persistent, pre-computed store for foundational knowledge (ingested via `build_db.py`).
  * **Dynamic (`memory_db`):** A persistent store for conversation history, implementing a feedback loop where new interactions are vectorized and added at runtime.
* **Local Execution:** Uses Ollama to serve both the embedding model (`nomic-embed-text`) and the generative LLM (`llama3.2`) locally.
* **Grounded Generation:** Utilizes a "Few-Shot" prompt template (`RAG_PROMPT_TEMPLATE`) to instruct the LLM on how to handle in-context vs. out-of-context queries, reducing hallucination.
* **Conversational Memory:** A separate `memory_writer_chain` summarizes the `(query, response)` pair after each turn and saves it to the `memory_db`, allowing the agent to reference past interactions.

## Tech Stack

* Python 3.10+
* Ollama
* Streamlit
* LangChain
* ChromaDB
* NumPy

## Installation

1. **Install Ollama:**

   * Download and run the Ollama application from `ollama.com`.
2. **Pull Models:**

   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
3. **Setup Environment:**

   ```bash
   git clone https://your-repo-url/living_lore_project.git
   cd living_lore_project
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## Usage

1. **Build Static Database:**
   (Only run this once, or after updating `lore.txt`)

   ```bash
   python build_db.py
   ```
2. **Run the Application:**
   (Make sure the Ollama application is running)

   ```bash
   streamlit run app.py
   ```

## RAG Architecture

### 1\. Ingestion (`build_db.py`)

* `lore.txt` is loaded via `TextLoader`.
* Text is chunked using `RecursiveCharacterTextSplitter`.
* Chunks are vectorized using `OllamaEmbeddings` (`nomic-embed-text`).
* Embeddings are persisted to `./chroma_db` using `Chroma.from_documents`.

### 2\. Runtime (`app.py`)

**On Query:**

1. User `prompt` is received.
2. `RunnableParallel` executes two retrievals simultaneously:
   * `lore_retriever` (k=5) queries `./chroma_db`.
   * `memory_retriever` (k=2) queries `./memory_db`.
3. Retrieved documents (`lore_docs`, `memory_docs`) are formatted and combined into a single `context`.
4. The `context` and `prompt` are passed to the `RAG_PROMPT_TEMPLATE`.
5. The final, augmented prompt is sent to the `Ollama` LLM (`llama3.2`) to generate a `response`.
6. The `response` is displayed to the user.

**On Memory Write (Post-Query):**

1. The `(prompt, response)` pair is sent to `memory_writer_chain`.
2. The LLM, guided by `MEMORY_PROMPT_TEMPLATE`, generates a brief summary (`new_memory`).
3. `new_memory` is vectorized and saved to the `./memory_db` collection, making it available for future retrievals.

---

## Project Structure

```
living_lore_project/
├── .gitignore
├── requirements.txt       # Python dependencies
├── lore.txt               # Static knowledge base file
├── build_db.py            # Ingestion script for lore_db
├── app.py                 # Main Streamlit application
│
├── chroma_db/             # (Generated) Static vector store
└── memory_db/             # (Generated) Dynamic memory vector store
```

### `requirements.txt`

```text
streamlit
langchain
langchain-community
langchain-ollama
chromadb==0.4.24
numpy==1.26.4
```


![1763035975558](image/README/1763035975558.png)