from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()
from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)
from langchain_community.embeddings import HuggingFaceEmbeddings
embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformer/all-MiniLLM-L6-V2"
)
from langchain_community.vectorstores import FAISS
vectorstores=FAISS.from_documents(docs, embedding_model)
retriever = vectorstores.retriever()
from langchain_openai import ChatOpenAI

llm = chatOpenAI(
    model="gpt-3.5-turbo",
    temperature = 0
)
from langchain_community.chains import RetrievalQA
qa_chain=RetrievalQA(
    llm=llm,
    retriever =retriever
)
query="What is Rag?"
response=qa_chain.run(query)
