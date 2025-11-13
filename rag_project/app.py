import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM as Ollama
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda, RunnableParallel

LORE_DB_PATH = "./chroma_db"
MEMORY_DB_PATH = "./memory_db"
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
LORE_K_VALUE = 5
MEMORY_K_VALUE = 2

# --- Prompt Templates ---

# Few-Shot prompt to guide the RAG chain's behavior.
RAG_PROMPT_TEMPLATE = """
You are a nervous Village Guard. Your primary duty is to **answer the player's question using the context provided.**
You must be factual. Your *only* source of truth is the {context}.
Be brief, and you can still sound nervous.

---
**EXAMPLE 1 (Good Behavior - Answering a "Secret"):**
[CONTEXT]: Captain Valerius is secretly investigating the Great Ash Fire.
[PLAYER'S QUESTION]: Is the captain investigating anything in secret?
[YOUR ANSWER]: (Nervously) Uh... yes... I've heard he's... he's been looking into the 'Great Ash Fire' on his own time.

---
**EXAMPLE 2 (Good Behavior - Denying a Hallucination):**
[CONTEXT]: Matron Helga is the guild leader. Cinder is a mercenary.
[PLAYER'S QUESTION]: What about the dragon that attacked the town?
[YOUR ANSWER]: I... I don't know about that. Please don't ask me.

---
**EXAMPLE 3 (Bad Behavior - DO NOT DO THIS):**
[CONTEXT]: Captain Valerius is secretly investigating the Great Ash Fire.
[PLAYER'S QUESTION]: Is the captain investigating anything in secret?
[YOUR ANSWER]: I... I don't know about that. Please don't ask me.
---

Now, follow the examples.

**CONTEXT:**
{context}

**PLAYER'S QUESTION:**
{question}

Your Answer:
"""

# Hardened prompt for the memory writer.
MEMORY_PROMPT_TEMPLATE = """
You are a 'memory' archivist. You will be given a conversation.
Your job is to create a single, factual memory of what was said.
**DO NOT** add any information that was not in the conversation.
**DO_NOT** invent, fabricate, or elaborate.
Summarize the [Player's Question] and [Guard's Answer] into a 1-2 sentence memory.

Example:
[Player's Question]: What's Cinder up to?
[Guard's Answer]: Oh, him? He's a mercenary.
Memory: The player asked about Cinder, and I told them he is a mercenary.

Now, create a memory for this:
[Player's Question]: {question}
[Guard's Answer]: {answer}
Memory:
"""

# --- Helper Functions ---

def get_llm():
    """Initializes the Ollama LLM."""
    return Ollama(model=LLM_MODEL)

def get_embeddings():
    """Initializes the Ollama Embeddings."""
    return OllamaEmbeddings(model=EMBEDDING_MODEL)

def get_lore_retriever(embeddings):
    """Initializes the ChromaDB vector store for static lore."""
    vectorstore = Chroma(
        persist_directory=LORE_DB_PATH, 
        embedding_function=embeddings,
        collection_name="lore"
    )
    return vectorstore.as_retriever(k=LORE_K_VALUE)

def get_memory_vectorstore(embeddings):
    """Initializes the ChromaDB vector store for dynamic memory."""
    # This will create the directory if it doesn't exist
    return Chroma(
        persist_directory=MEMORY_DB_PATH,
        embedding_function=embeddings,
        collection_name="memory"
    )

def build_memory_writer_chain(llm):
    """Builds the chain responsible for summarizing conversations into memories."""
    prompt = PromptTemplate(
        input_variables=["question", "answer"],
        template=MEMORY_PROMPT_TEMPLATE
    )
    return prompt | llm | StrOutputParser()

def build_rag_chain(llm, lore_retriever, memory_retriever):
    """Builds the main RAG chain for answering questions."""
    
    # Helper for formatting docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Run both retrievers in parallel
    combined_retriever = RunnableParallel(
        lore=lore_retriever | format_docs,
        memory=memory_retriever | format_docs
    )

    # Helper for combining the context from both retrievers
    def combine_context(retrieved_docs):
        return f"**STATIC LORE:**\n{retrieved_docs['lore']}\n\n**RECENT MEMORIES:**\n{retrieved_docs['memory']}"

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # This is the final RAG "assembly line"
    rag_chain = (
        { "context": combined_retriever | combine_context, "question": RunnablePassthrough() }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# --- Main App Logic ---

@st.cache_resource
def load_components():
    """
    Loads and initializes all the RAG components.
    This is cached by Streamlit to avoid reloading on every message.
    """
    print("--- Loading all RAG components... ---")
    embeddings = get_embeddings()
    llm = get_llm()
    
    # Load retrievers and chains
    lore_retriever = get_lore_retriever(embeddings)
    memory_vectorstore = get_memory_vectorstore(embeddings)
    memory_retriever = memory_vectorstore.as_retriever(k=MEMORY_K_VALUE)
    
    memory_writer_chain = build_memory_writer_chain(llm)
    rag_chain = build_rag_chain(llm, lore_retriever, memory_retriever)
    
    print("✅ All components loaded.")
    
    # Return all the components the app will need
    return rag_chain, memory_writer_chain, memory_vectorstore

def main_app():
    st.set_page_config(
        page_title="Living Lore NPC", 
        page_icon="🛡️"
    )
    st.title("🛡️ Talk to the Emberwood Guard")

    # Load all components, handling potential errors (like Ollama not running)
    try:
        rag_chain, memory_writer_chain, memory_vectorstore = load_components()
    except Exception as e:
        st.error(f"Failed to load RAG components: {e}")
        st.error("🚨 **OLLAMA IS NOT RUNNING!** 🚨")
        st.error("Please make sure Ollama is running on your computer and restart the app.")
        st.stop()

    # Initialize chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Oh... hello there. Please, state your business. And be quick about it... makes me nervous, standing around."}
        ]

    # Display all past messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if user_prompt := st.chat_input("What do you want to say?"):
        
        # Add user's message to history and display it
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Get the guard's (assistant's) response
        with st.chat_message("assistant"):
            with st.spinner("Guard: Uhh... just a moment..."):
                response = rag_chain.invoke(user_prompt)
                st.markdown(response)
        
        # Add guard's response to history
        st.session_state.messages.append({"role": "assistant", "content": response})

        # Run the memory-writing step in the background
        with st.spinner("Guard: (Muttering to himself, trying to remember...)"):
            new_memory = memory_writer_chain.invoke(
                {"question": user_prompt, "answer": response}
            )
            
            # Add the new memory to our "memory bookshelf"
            memory_vectorstore.add_texts([new_memory])
            print(f"--- NEW MEMORY SAVED ---:\n{new_memory}\n")

if __name__ == "__main__":
    main_app()