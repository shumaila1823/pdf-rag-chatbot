
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from rag import (
    extract_text,
    split_text,
    create_vector_store,
    search_documents
)

# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="PDF AI Workspace",
    page_icon="📚",
    layout="wide"
)

# Load API key safely
try:
    api_key = st.secrets.get("GROQ_API_KEY")
except Exception:
    api_key = None

api_key = api_key or os.getenv("GROQ_API_KEY")

if not api_key:
    st.error(
        "Groq API key not found. "
        "Please add GROQ_API_KEY to your .env file."
    )
    st.stop()

client = Groq(api_key=api_key)


# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "chunks": [],
    "vectorizer": None,
    "vectors": None,
    "bm25": None,
    "messages": [],
    "processed": False,
    "documents": [],
    "page_count": 0,
    "last_question": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #10233f;
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    padding: 30px;
    border-radius: 16px;
    background: linear-gradient(120deg, #10233f, #245b91);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #e0eaf7;
    font-size: 16px;
}

.source {
    padding: 12px;
    background: #eef4fb;
    border-left: 4px solid #2878c7;
    border-radius: 6px;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# GROQ AI RESPONSE
# =====================================================

def generate_answer(question, context):

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": """
You are an intelligent PDF assistant.

Answer questions using only the provided PDF context.

Instructions:
1. Give clear and accurate answers.
2. Never invent information.
3. Explain difficult concepts in simple language.
4. Use headings and bullet points where useful.
5. If information is missing, clearly say so.
6. Do not claim information is in a document
   unless it appears in the provided context.
"""
            },
            {
                "role": "user",
                "content": f"""
PDF CONTEXT:

{context}

QUESTION:

{question}

Answer using the PDF context.
"""
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# =====================================================
# SOURCE DISPLAY
# =====================================================

def show_sources(sources):

    if sources:
        st.markdown("**Sources:**")

        for source in sources:
            st.markdown(
                f"""
                <div class="source">
                    📄 <b>{source['document']}</b><br>
                    📍 Page {source['page']}
                </div>
                """,
                unsafe_allow_html=True
            )


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.title("📚 PDF AI Workspace")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Document Workspace",
            "AI Summary"
        ]
    )

    st.markdown("---")
    st.caption("Your intelligent document assistant")


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to PDF AI Workspace</h1>
        <p>
        Upload PDFs, explore information,
        and get intelligent answers.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Uploaded PDFs",
        len(st.session_state.documents)
    )

    col2.metric(
        "Text Sections",
        len(st.session_state.chunks)
    )

    col3.metric(
        "Workspace Status",
        "Ready" if st.session_state.processed else "Not Ready"
    )

    st.markdown("### Explore Your Workspace")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "📄 **Multiple PDF Upload**\n\n"
            "Upload and work with several PDFs."
        )

        st.info(
            "💬 **AI PDF Chat**\n\n"
            "Ask questions and receive contextual answers."
        )

    with col2:
        st.info(
            "🔎 **Source References**\n\n"
            "See which PDF and page support an answer."
        )

        st.info(
            "📝 **AI Summaries**\n\n"
            "Generate and download document summaries."
        )


# =====================================================
# DOCUMENT WORKSPACE
# =====================================================

elif page == "Document Workspace":

    st.title("📄 Document Workspace")

    st.write(
        "Upload your PDF documents and start exploring them."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("⚙️ Process Documents", type="primary"):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            with st.spinner("Extracting and indexing documents..."):

                try:
                    documents = extract_text(uploaded_files)

                    st.write(
                        "Pages containing readable text:",
                        len(documents)
                    )

                    if not documents:
                        st.error(
                            "No readable text was extracted. "
                            "Your PDF may be scanned or image-based."
                        )

                        st.session_state.processed = False

                    else:
                        with st.expander("Preview extracted PDF text"):

                            st.write(
                                "Document:",
                                documents[0]["document"]
                            )

                            st.write(
                                "Page:",
                                documents[0]["page"]
                            )

                            st.code(
                                documents[0]["text"][:1500]
                            )

                        chunks = split_text(documents)

                        if not chunks:
                            st.error(
                                "No searchable text sections were created."
                            )

                            st.session_state.processed = False

                        else:
                            (
                                vectorizer,
                                vectors,
                                chunks,
                                bm25
                            ) = create_vector_store(chunks)

                            st.session_state.documents = list(
                                dict.fromkeys(
                                    doc["document"]
                                    for doc in documents
                                )
                            )

                            st.session_state.page_count = len(documents)
                            st.session_state.chunks = chunks
                            st.session_state.vectorizer = vectorizer
                            st.session_state.vectors = vectors
                            st.session_state.bm25 = bm25
                            st.session_state.processed = True
                            st.session_state.messages = []

                            st.success(
                                f"Successfully processed "
                                f"{len(st.session_state.documents)} PDFs "
                                f"and created {len(chunks)} text sections."
                            )

                except Exception as error:
                    st.error(
                        f"Document processing failed: {error}"
                    )


    # =================================================
    # DOCUMENT LIST
    # =================================================

    if st.session_state.processed:

        st.markdown("---")
        st.subheader("📚 Your Documents")

        for document_name in st.session_state.documents:
            st.write(f"📄 {document_name}")

        st.caption(
            f"{st.session_state.page_count} readable pages | "
            f"{len(st.session_state.chunks)} text sections"
        )

        st.markdown("---")
        st.subheader("💬 Chat with Your PDFs")


        # =============================================
        # CHAT HISTORY
        # =============================================

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                show_sources(message.get("sources", []))


        # =============================================
        # USER QUESTION
        # =============================================

        question = st.chat_input(
            "Ask anything about your uploaded PDFs..."
        )

        if question:

            st.session_state.last_question = question

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner("Searching your documents..."):

                    try:
                        results = search_documents(
                            question,
                            st.session_state.vectorizer,
                            st.session_state.vectors,
                            st.session_state.chunks,
                            bm25=st.session_state.bm25,
                            top_k=5
                        )

                        if not results:

                            answer = (
                                "I couldn't find relevant information "
                                "in your uploaded PDFs."
                            )

                            sources = []

                            st.warning(answer)

                            # SEARCH DIAGNOSTICS
                            with st.expander(
                                "🔍 Troubleshoot search results",
                                expanded=True
                            ):

                                st.write(
                                    "**Question searched:**",
                                    question
                                )

                                st.write(
                                    "**Total text sections:**",
                                    len(st.session_state.chunks)
                                )

                                st.write(
                                    "**Uploaded documents:**",
                                    st.session_state.documents
                                )

                                if st.session_state.vectorizer is not None:
                                    st.write(
                                        "**Search vocabulary size:**",
                                        len(
                                            st.session_state.vectorizer.vocabulary_
                                        )
                                    )

                                if st.session_state.chunks:

                                    st.write(
                                        "**Sample extracted PDF text:**"
                                    )

                                    st.code(
                                        st.session_state.chunks[0]["text"][:1500]
                                    )

                                    st.info(
                                        "Check whether the sample above "
                                        "contains readable words from your PDF."
                                    )

                                else:
                                    st.error(
                                        "There are no text sections in memory. "
                                        "Process your PDF again."
                                    )

                        else:

                            context_parts = []

                            for result in results:

                                context_parts.append(
                                    f"""
Document: {result['document']}
Page: {result['page']}

Content:
{result['text']}
"""
                                )

                            context = "\n\n".join(context_parts)

                            answer = generate_answer(
                                question,
                                context
                            )

                            unique_sources = {}

                            for result in results:

                                key = (
                                    result["document"],
                                    result["page"]
                                )

                                unique_sources[key] = {
                                    "document": result["document"],
                                    "page": result["page"]
                                }

                            sources = list(unique_sources.values())

                            st.markdown(answer)
                            show_sources(sources)

                    except Exception as error:

                        answer = (
                            f"An error occurred while answering: {error}"
                        )

                        sources = []
                        st.error(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


# =====================================================
# AI SUMMARY
# =====================================================

elif page == "AI Summary":

    st.title("📝 AI Document Summary")

    st.write(
        "Generate an AI-powered summary of your PDFs."
    )

    if not st.session_state.processed:

        st.info(
            "Please upload and process PDFs in Document Workspace first."
        )

    else:

        selected_document = st.selectbox(
            "Choose a document",
            ["All Documents"] + st.session_state.documents
        )

        if st.button("✨ Generate Summary", type="primary"):

            if selected_document == "All Documents":

                selected_chunks = st.session_state.chunks

            else:

                selected_chunks = [
                    chunk
                    for chunk in st.session_state.chunks
                    if chunk["document"] == selected_document
                ]

            context = "\n\n".join(
                chunk["text"]
                for chunk in selected_chunks
            )[:18000]

            with st.spinner("Generating your summary..."):

                try:
                    summary = generate_answer(
                        """
                        Summarize this document.

                        Include:
                        - Main topic
                        - Important concepts
                        - Key points
                        - Important conclusions

                        Use simple and clear language.
                        """,
                        context
                    )

                    st.markdown("### Your Summary")
                    st.markdown(summary)

                    st.download_button(
                        "⬇️ Download Summary",
                        data=summary,
                        file_name="pdf_summary.txt",
                        mime="text/plain"
                    )

                except Exception as error:

                    st.error(
                        f"Summary generation failed: {error}"
                    )
