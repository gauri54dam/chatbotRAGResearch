# Databricks notebook source
!pip install -r requirements.txt

# COMMAND ----------


import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PDFPlumberLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate

 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain import HuggingFaceHub



# COMMAND ----------

load_dotenv()

# COMMAND ----------

huggingfacehub_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") # Get Hugging Face API token from environment


# COMMAND ----------



template = """
You are a Senior HR Chatbot for question-answering tasks related to Global Travel Policy. You answer the employee questions based on the context of provided HR document called GlobalTravelPolicy and formulate a concise, polite and user-friendly answers. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer very short, crisp and concise:
Question: {question}
Context: {context}
Answer:
"""

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2") 

vector_store = InMemoryVectorStore(embeddings)

repo_id = "meta-llama/Llama-3.2-3B-Instruct"
model = HuggingFaceHub( 
        repo_id=repo_id, 
        huggingfacehub_api_token=huggingfacehub_api_token, # Pass API token if needed (for gated models or higher rate limits)
        task="text-generation", # Specify task for HuggingFaceHub
        model_kwargs={"max_new_tokens": 500, "temperature": 0.7} # Adjust model parameters here
    )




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


pdf_file_path = "/ChatWithMyDataLangchain/DatabricksCloud/InMemoryVectorStore/GlobalTravelPolicy.pdf" 


while True:
        question = input("Ask your HR question (or type 'exit' to quit): ")
        if question.lower() == 'exit':
            break

        answer = process_pdf(pdf_file_path, question)
        print(f"Question: {question}")
        print(f"Answer: {answer}")