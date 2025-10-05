# Databricks notebook source
!pip install langchain_ollama langchain langchain-community langchain_core streamlit pdfplumber

# COMMAND ----------

import streamlit as st

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

# COMMAND ----------

template = """
You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
Question: {question} 
Context: {context} 
Answer:
"""


# COMMAND ----------


file_path = '/ChatWithMyDataLangchain/Local/Ollama/filename.pdf'

embeddings = OllamaEmbeddings(model="deepseek-r1:14b")
vector_store = InMemoryVectorStore(embeddings)

model = OllamaLLM(model="deepseek-r1:14b")

# COMMAND ----------


def load_pdf(file_path):
    loader = PDFPlumberLoader(file_path)
    documents = loader.load()

    return documents

def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    return text_splitter.split_documents(documents)

def index_docs(documents):
    vector_store.add_documents(documents)

def retrieve_docs(query):
    return vector_store.similarity_search(query)

def answer_question(question, documents):
    context = "\n\n".join([doc.page_content for doc in documents])
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | model

    return chain.invoke({"question": question, "context": context})

def process_pdf(pdf_file_path, query):
    """Processes a single PDF, answers a query, and returns the answer."""

    documents = load_pdf(pdf_file_path)
    chunked_documents = split_text(documents)
    index_docs(chunked_documents)
    related_documents = retrieve_docs(query)
    answer = answer_question(query, related_documents)
    return answer

# COMMAND ----------

question = "What is company’s paternity leave policy?"

answer = process_pdf(file_path, question)
print(f"Question: {question}")
print(f"Answer: {answer}")