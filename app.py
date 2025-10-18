import nest_asyncio
nest_asyncio.apply()

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools.retriever import create_retriever_tool
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor

# --- PDF Processing & Vector Store Creation ---

@st.cache_resource
def load_detection_paper():
    """Loads and processes the paraphrase detection paper."""
    loader = PyPDFLoader("data/Paraphrase_Detection.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    docs = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
    # Tuned k=7 to retrieve more context for synthesis-based questions.
    return vectorstore.as_retriever(search_kwargs={"k": 7})

@st.cache_resource
def load_generation_paper():
    """Loads and processes the paraphrase generation paper."""
    loader = PyPDFLoader("data/Paraphrase_Generation.pdf")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    docs = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
    # Tuned k=7 to retrieve more context for synthesis-based questions.
    return vectorstore.as_retriever(search_kwargs={"k": 7})


# --- Agent Tool Definition ---

retriever_detection = load_detection_paper()
retriever_generation = load_generation_paper()

# Define the tool's name and a description for the agent to understand its purpose.
tool_detection = create_retriever_tool(
    retriever_detection,
    "search_paraphrase_detection_paper",
    "Searches and returns information about the paper on paraphrase detection in Kannada using classic ML models like Decision Trees and SVM."
)

tool_generation = create_retriever_tool(
    retriever_generation,
    "search_paraphrase_generation_paper",
    "Searches and returns information about the paper on paraphrase generation and deep learning models for paraphrase detection in Kannada, which uses T5 and PyTorch."
)

tools = [tool_detection, tool_generation]


# --- Agent Creation ---

# Use a standard ReAct prompt designed for conversational agents.
prompt = hub.pull("hwchase17/react-chat")

# Use gemini-2.5-flash for its balance of speed and strong reasoning capabilities.
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=st.secrets["GOOGLE_API_KEY"], temperature=0)

# Create the core agent reasoning logic.
agent = create_react_agent(llm, tools, prompt)

# Create the agent executor, which runs the main ReAct loop.
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)


# --- Streamlit App UI ---

st.set_page_config(page_title="Karthik's AI Research Assistant", layout="wide")
st.title("Karthik's AI Research Assistant 🤖")
st.write("Ask questions about one or both of my NLP research papers.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("e.g., Compare the methodologies of both papers..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Invoke the agent with the user's input and current chat history.
            response = agent_executor.invoke({
                "input": prompt,
                "chat_history": st.session_state.chat_history
            })

            answer = response["output"]
            st.markdown(answer)

            # Update session state with the new response.
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})