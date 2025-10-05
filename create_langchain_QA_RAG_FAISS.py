# Databricks notebook source
!pip install -r requirements.txt

"""
sentence-transformers
dotenv
huggingface_hub
langchain 
langchain-community
faiss-cpu
pdfplumber
"""

# COMMAND ----------

# Step 1: Install and import Libraries 

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PDFPlumberLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain

# NEW: Import HuggingFaceHub and HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain_community.embeddings import HuggingFaceEmbeddings

# COMMAND ----------



load_dotenv()



# COMMAND ----------

huggingfacehub_api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") # Get Hugging Face API token from environment



# COMMAND ----------



def create_langchain_hr_chatbot(pdf_paths):
    """
    Creates an HR chatbot using Langchain libraries and HuggingFaceHub.
    """

    # Step 2: PDF Loading and Processing 
    documents = []
    for pdf_path in pdf_paths:
        try:
            loader = PDFPlumberLoader(pdf_path)
            documents.extend(loader.load())
            print(f"Successfully loaded document: {pdf_path}")
        except Exception as e:
            print(f"Error loading document: {pdf_path}. Skipping. Error: {e}")
            continue

    if not documents:
        print("No documents loaded successfully. Chatbot cannot be created.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(documents)

    # Step 3: Create FAISS vector store using HuggingFaceEmbeddings (OPEN-SOURCE)
    embeddings = HuggingFaceEmbeddings( # Using HuggingFaceEmbeddings - OPEN SOURCE!
        model_name="sentence-transformers/all-mpnet-base-v2" # Choose a good sentence-transformers model
    )
    db = FAISS.from_documents(texts, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Step 4: Initialize HuggingFaceHub LLM (OPEN-SOURCE Llama model)
    llm = HuggingFaceHub( # Using HuggingFaceHub directly for Llama model
        repo_id="meta-llama/Llama-3.2-3B-Instruct", # Or "meta-llama/Llama-2-7b-chat-hf" if Llama 3 is still giving issues
        huggingfacehub_api_token=huggingfacehub_api_token, # Pass API token if needed (for gated models or higher rate limits)
        task="text-generation", # Specify task for HuggingFaceHub
        model_kwargs={"max_new_tokens": 500, "temperature": 0.7} # Adjust model parameters here
    )

    

    template = """
    You are a Senior HR Chatbot for question-answering tasks related to Global Travel Policy. You answer the employee questions based on the context of provided HR documents and formulate a concise, polite and user-friendly answers. If you don't know the answer, just say that you don't know. Use less sentences and keep the answer very short, crisp and concise:
    
    {context}

    Question: {question}
    
    Answer:
    """
    prompt = ChatPromptTemplate.from_template(template)

    memory = ConversationBufferWindowMemory(k=5, memory_key="chat_history", return_messages=True, output_key="answer")
                                            
    # Step 5: ConversationalRetrieval chain 
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,  # Use the HuggingFaceHub LLM here
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
        memory=memory
        
    )

    return qa_chain



# COMMAND ----------

def main():
    pdf_files = [ "/ChatWithMyDataLangchain/DatabricksCloud/FAISSVectorStore/EmployeeHandbook.pdf" , "/ChatWithMyDataLangchain/DatabricksCloud/FAISSVectorStore/GlobalTravelPolicy.pdf"]

    valid_pdf_files = []
    for file in pdf_files:
        if os.path.exists(file):
            valid_pdf_files.append(file)
        else:
            print(f"Warning: File '{file}' not found. Skipping.")

    if not valid_pdf_files:
        print("Error: No valid PDF files found. Please ensure the file paths are correct and files exist.")
        return

    hr_qa_chain = create_langchain_hr_chatbot(valid_pdf_files)

    if hr_qa_chain is None:
        print("HR Chatbot could not be initialized.")
        return

    while True:
        question = input("Ask your HR question (or type 'exit' to quit): ")
        if question.lower() == 'exit':
            break

        answer = hr_qa_chain.invoke(question)
        print("\nAnswer:", answer['answer'])

        if 'source_documents' in answer and answer['source_documents']:
            print("\nSource Documents:")
            for doc in answer['source_documents']:
                print(f"- {os.path.basename(doc.metadata['source'])} (Page {doc.metadata['page'] + 1})")
        print("\n" + "-"*50 + "\n")




# COMMAND ----------

if __name__ == "__main__":
    main()