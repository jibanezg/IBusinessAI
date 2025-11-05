import os

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel


class OutputResult(BaseModel):
    result: str
    type: str

if __name__ == '__main__':

    load_dotenv()
    model_name = os.getenv('LLM_MODEL_NAME')
    api_key = os.getenv('LLM_API_KEY')
    os.environ['OPENAI_API_KEY'] = api_key

    loader = DirectoryLoader('tickets.txt', '*/*.py')
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={'k':3})
    llm = ChatOpenAI(model_name=model_name)

    prompt = PromptTemplate(
        template=(
            ""
        )
    )




