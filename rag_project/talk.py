# --- File: phase3_talk.py ---

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import OllamaLLM as Ollama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough

# --- 1. Define Filepaths and Constants ---
# We point to the "bookshelf" we already built in Phase 2
DB_PATH = "./chroma_db"

def main():
    print("--- Starting 'Living Lore' NPC ---")
    
    # --- 2. "Get the Vibe Reader" (Embeddings) ---
    # We load the same "vibe reader" model we used to build the DB
    #
    # *** IMPORTANT: Make sure Ollama is running! ***
    #
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # --- 3. "Connect to the Existing Bookshelf" (VectorDB) ---
    # We load the "bookshelf" we saved in Phase 2
    vectorstore = Chroma(
        persist_directory=DB_PATH, 
        embedding_function=embeddings
    )

    # --- 4. "Get the 'Search' Tool" (Retriever) ---
    # We create a "retriever" tool. This is a special tool from LangChain
    # that knows how to "search" our "bookshelf" (vectorstore)
    # for the k=2 most relevant "pages."
    retriever = vectorstore.as_retriever(k=2)
    print("✅ 'Bookshelf' (ChromaDB) and 'Retriever' tool are ready.")

    # --- 5. "Get the 'Brain'" (LLM) ---
    # We fire up our local "brain" (Ollama + llama3 model)
    #
    # *** IMPORTANT: Make sure you have run 'ollama pull llama3' ***
    #
    llm = Ollama(model="llama3.2")
    print("✅ 'Brain' (Ollama Llama3) is ready.")

    # --- 6. "Write the 'Cheat Sheet'" (Prompt Template) ---
    # This is the "Augment" part of RAG. We create a "cheat sheet"
    # for the "brain" (LLM). It tells the LLM *how* to behave and
    # provides placeholders for the {context} we "Retrieve" and the
    # {question} from the user.
    #
    template = """
You are a nervous, slightly jumpy Village Guard in the town of Emberwood.
Your **single most important duty** is to answer the player's question using ONLY the {context} I provide.
You MUST provide the answer if it is in the context, even if it's a secret and it makes you nervous.
If the context doesn't have the answer, you MUST say "I... I don't know about that. Please don't ask me."
Be brief, and you can still sound nervous.

Here is the context:
{context}

Here is the player's question:
{question}

Your Answer:
"""
    
    prompt = ChatPromptTemplate.from_template(template)
    print("✅ 'Cheat Sheet' (Prompt) is ready.")

    # --- 7. "Build the RAG Chain" (The Magic!) ---
    # This is where we use the LangChain Expression Language (LCEL)
    # to "pipe" (the | symbol) all our pieces together into one
    # automated assembly line.
    
    # This helper function takes the list of "pages" (docs)
    # from the retriever and joins them into one single string.
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # This is the RAG "assembly line"
    rag_chain = (
        { "context": retriever | format_docs, "question": RunnablePassthrough() }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # --- 8. Run the Chat Loop ---
    print("---" * 20)
    print("✅ NPC is 'alive'! Type 'quit' or 'exit' to stop.")
    print("---" * 20)
    
    while True:
        try:
            # Get question from user
            question = input("You: ")
            
            if question.lower() in ["quit", "exit"]:
                print("Guard: Oh... you're leaving? Thank the gods. Be safe.")
                break
            
            # 1. "Retrieve": The retriever finds relevant docs.
            # 2. "Augment": The docs are formatted and put into the prompt.
            # 3. "Generate": The LLM generates an answer.
            #
            # The `invoke` command runs the *entire* chain for us.
            response = rag_chain.invoke(question)
            
            print(f"\nGuard: {response.strip()}\n")

        except KeyboardInterrupt:
            # Handle Ctrl+C to exit
            print("\nGuard: Wha-! Oh, alright. See you around.")
            break
        except Exception as e:
            print(f"A strange error occurred: {e}")
            break

if __name__ == "__main__":
    main()
    # test_query = "What is Captain Valerius secretly investigating?"