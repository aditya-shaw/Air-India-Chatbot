
import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
#from langchain_ollama import ChatOllama
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.prompts import PromptTemplate

# ─── Page Config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A with Gemini",
    page_icon="📄",
    layout="wide"
)

GEMINI_API_KEY = "YOUR-API"
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY

# ─── Configuration ─────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY") or st.secrets.get("GOOGLE_API_KEY", "")

if not GEMINI_API_KEY:
    st.error("GOOGLE_API_KEY not found. Please set it in environment variables or .streamlit/secrets.toml")
    st.stop()

# ─── PDF Directory Configuration ──────────────────────────────────────────

PDF_FOLDER = "pdfs"

GLOB_PATTERN = "**/*.pdf"     # Recursive search


# ─── Prompt ─────────────────────────────────────────────────────────────────
prompt_template = """You are a helpful assistant answering questions based **only** on the provided context.
If the information is not in the context, say "I don't have enough information in the documents".

Context:
{context}

Question: {question}

Answer concisely, clearly and naturally:"""

PROMPT = PromptTemplate.from_template(prompt_template)


# ─── Cache documents (load only once) ──────────────────────────────────────
@st.cache_resource(show_spinner="Loading and processing PDFs...")
def load_documents():

    try:

        if not os.path.isdir(PDF_FOLDER):
            raise FileNotFoundError(f"PDF folder not found: {PDF_FOLDER}")

        loader = DirectoryLoader(
            path=PDF_FOLDER,
            glob=GLOB_PATTERN,
            loader_cls=PyPDFLoader,
            show_progress=True,
            silent_errors=False
        )

        docs = loader.load()

        if not docs:
            st.warning(f"No PDF files were found in folder: '{PDF_FOLDER}'")
            return []

        total_pages = len(docs)

        st.success(f"Loaded {total_pages} pages from PDFs")

        return docs

    except Exception as e:

        st.error(f"Error loading documents:\n{str(e)}")

        return []


# ─── Cache LLM instance ────────────────────────────────────────────────────
@st.cache_resource
def get_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.15,
        max_tokens=2048,
        streaming=True
    )


# ─── Main Application ──────────────────────────────────────────────────────
def main():

    st.title("📄 AirIndia Chatbot")
    st.caption("Ask questions about Air India")

    # Load documents (cached)
    documents = load_documents()

    if not documents:
        st.stop()

    # Create context from PDF documents
    context_text = "\n\n".join(
        doc.page_content for doc in documents
    )

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    if question := st.chat_input("Ask a question about the documents..."):

        # Add user message to history
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        # Format prompt
        formatted_prompt = PROMPT.format(
            context=context_text,
            question=question
        )

        # Generate response with streaming
        with st.chat_message("assistant"):

            message_placeholder = st.empty()
            full_response = ""

            try:

                llm = get_llm()

                for chunk in llm.stream(formatted_prompt):

                    if hasattr(chunk, "content"):
                        delta = chunk.content
                    else:
                        delta = str(chunk)

                    # Handle Gemini text content
                    if isinstance(delta, list):

                        delta = "".join(
                            item.get("text", "")
                            for item in delta
                            if isinstance(item, dict)
                            and item.get("type") == "text"
                        )

                    if not isinstance(delta, str):
                        delta = str(delta)

                    full_response += delta

                    message_placeholder.markdown(
                        full_response + "▌"
                    )

                # Final response
                message_placeholder.markdown(full_response)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response
                })

            except Exception as e:

                st.error(f"Error during generation:\n{str(e)}")

    # Clear chat button
    if st.sidebar.button("Clear Chat History"):

        st.session_state.messages = []
        st.rerun()


if __name__ == "__main__":
    main()
