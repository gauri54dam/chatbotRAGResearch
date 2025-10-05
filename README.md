# ChaBotRAGResearch



This repository contains intitial research work for building an HR chatbot on Databricks platform. The goal is to develop PDF RAG processing chatbot for HR documents namely global travel policy, referral policy, and employee handbook.



Initial idea is to use **no agent** approach with retrieval-based question answer (QA chain) with accurate context to employee questions based on context of HR documents.


**Libraries** - LangChain, langchain-community

**Models** -  open-source Hugging Face model Llama 3

**Embeddings** - open-source Hugging Face sentence-transformers 

**vectorstores** -  FAISS and InMemoryVectorStore


#### Detailed comparison of InMemory vector store vs a FAISS (Facebook AI Similarity Search) vector store

- **InMemory** vector store is suitable for fast prototyping PoC where latency is critical, say 1 week. However, it is limited by the available RAM and zero persistence.
- For **FAISS**, as the size of input documents and the complexity of Employee questions increase, k (Nearest Neighbors) value between 3-5, is set for efficient similarity search and clustering of vectors. So it is a strong option for production-level, scalable apps.

#### ChatPromptTemplate  - 

template = """
You are a Senior HR Chatbot for question-answering tasks related to Global Employee Travel Policy, Employee Handbook and Employee referral policy.
You answer the employee questions based on the context of the provided HR documents and formulate a concise, polite, and user-friendly answer.
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer very short, crisp, and concise:  {context}
Question: {question}
Answer:
"""

