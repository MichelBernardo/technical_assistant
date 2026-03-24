import os
import yaml
from langchain_community.document_loaders import PyPDFLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# from langchain.chains import create_history_aware_retriever, create_retrieval_chain
# from langchain.chains.combine_documents import create_stuff_documents_chain
import gradio as gr

from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


# Settings
with open('config.yaml') as config_file:
    config_data = yaml.safe_load(config_file)
os.environ['NVIDIA_API_KEY'] = config_data['NVIDIA_API_KEY']

# Load documents
loader = PyPDFLoader("data/nobreak_fxp2000.pdf")
documents = loader.load()
embedder = NVIDIAEmbeddings(model='nvidia/nv-embed-v1')

# VectorStore
vectorstore = FAISS.from_documents(documents, embedder)
retriever = vectorstore.as_retriever()

# LLM
chat = ChatNVIDIA(model="mistralai/mixtral-8x22b-instruct-v0.1")

# Contextualization chain
context_prompt = ChatPromptTemplate.from_messages([
    ("system", "Dada um histórico de chat e a última pergunta do usuário, reformule a pergunta para que possa ser entendida sem o histórico."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(chat, retriever, context_prompt)

# Response chain
qa_system_prompt = (
    "Você é um assistente virtual especializado no nobreak FXP-2000. "
    "Responda dúvidas técnicas com base no contexto abaixo. "
    "Se a pergunta for irrelevante, recuse educadamente.\n\n"
    "{context}"
)
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(chat, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# Persistent memory
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer"
)