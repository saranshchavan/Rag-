import streamlit as st
import os 
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_community.llms import Ollama

st.set_page_config(page_title="C++ RAG Chatbot", layout="wide")
st.title("😁 C++ RAG Chatbot using ollama")

load_dotenv()

# 3️⃣ RAG Pipeline (Cached)
# -------------------------------
@st.cache_resource
def load_vectorstore():

    # Absolute path (safe for Streamlit)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "C++_Introduction.txt")

    # Check if file exists
    if not os.path.exists(file_path):
        st.error(f"File not found at: {file_path}")
        st.stop()

    # Load document with encoding fix
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    docs = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    db = FAISS.from_documents(docs, embeddings)

    return db

db = load_vectorstore()

#extra stop - load LLM(ollama)
llm = Ollama(model="gemma2:2b")

#last step 
user_question = st.text_input("Ask a question about C++:")
if user_question:
    with st.spinner("Processing your question..."):
        docs = db.similarity_search(user_question)

        #combine context (construction)
        #1.Extracts text from retrieved documents
        #2.Joins them into single string
        #3.This becomes context of llm

        context = "\n".join([doc.page_content for doc in docs])

        #prompt engineering -
        prompt = f"""answer the question using the context below.
                    Context: {context}
                    Question: {user_question}
                    Answer:"""  
        
        #created structure prompts
        #1.Provides context
        #2.Provides Question
        #3.Ask for answer

        #This is how hallucination effect is reduced

        response = llm.invoke(prompt)
        st.subheader("Answer from LLM:")