import streamlit as st
import os

#Load environment variables from .env file
#like api keys and other sensitive information
from dotenv import load_dotenv


#langchain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#Step 1: page configuration
st.set_page_config(page_title="C++ RAG Chatbot", page_icon="💭")
st.title("💭 C++ RAG Chatbot")
st.write("Ask questions about C++ programming")

#Step 2: load  environment variables
load_dotenv()

#Step 3: use cached (important for performance) to load and preprocess documents
@st.cache_resource
#streamlit decorator - run this function only once, not every refresh
#this is very important for embeddings _ FAISS speed


#MAIN RAG PIPELINE
def load_vectorstore():

    #load documents
    loader=TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    #split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs = text_splitter.split_documents(documents)

    #create embeddings
    embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    #create FAISS vectorstore
    db= FAISS.from_documents(final_docs, embeddings)
    return db

#step 4:load vector db(only once)

db = load_vectorstore()

#step 5: user input
query = st.text_input("Asl a question about C++ programming")

if query:
    #condition - find top 3 most similar chunks from FAISS
    docs=db.similarity_search(query, k = 3)
    st.subheader("Retrived context: 📔 ")
    for i, doc in enumerate(docs):
        st.markdown(f"**result{i+1}:")
        st.write(doc.page_content)