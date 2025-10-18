# AI Research Assistant 🤖

This project is an advanced web application that acts as an AI research assistant, capable of reading, comparing, and synthesizing information from my two NLP research papers. It moves beyond a simple Q&A bot by using a **LangChain Agent** that can autonomously decide which document to consult to answer complex, comparative, and conversational questions.

The core of this project is a **ReAct (Reasoning and Acting)** agent that can use multiple tools—one for each research paper—to gather information before formulating a final, synthesized answer.



## Features

-   **Multi-Document Reasoning:** The agent can access and reason across two different research papers to answer comparative questions.
-   **Agentic Decision-Making:** Instead of following a fixed chain, the agent uses an LLM to decide which "tool" (i.e., which paper's knowledge base) to use based on the user's query.
-   **Interactive Chat Interface:** A conversational UI built with Streamlit that maintains chat history, allowing for follow-up questions.
-   **Grounded Answers:** All responses are grounded in the text of the source documents, leveraging a Retrieval-Augmented Generation (RAG) pipeline to prevent hallucination.
-   **Transparent Thought Process:** The agent's reasoning steps are printed in the terminal (`verbose=True`), making it easy to see its "chain of thought" as it decides which tools to use.

## Tech Stack

-   **Frontend:** Streamlit
-   **AI Frameworks:** LangChain, LangChain Agents (ReAct)
-   **Language Model:** Google Gemini (`gemini-2.5-flash`)
-   **Vector Store:** ChromaDB
-   **Embeddings:** Hugging Face Sentence Transformers (`all-MiniLM-L6-v2`)
-   **PDF Processing:** PyPDF

## Local Setup and Installation

Follow these steps to run the application on your local machine.

### 1. Clone the Repository


### 2. Create and Activate a Virtual Environment

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up API Key

The application requires a Google AI API key to function.

1.  Create a folder named `.streamlit` in the root of the project directory.
2.  Inside this folder, create a file named `secrets.toml`.
3.  Add your Google API key to this file in the following format:

    ```toml
    GOOGLE_API_KEY = "YOUR_API_KEY_HERE"
    ```

### 5. Run the Application

```bash
streamlit run agent_app.py
```


## How to Use

Simply type a question into the chat input box. You can ask about a single paper or ask the assistant to compare them.

**Example Prompts:**
-   **Single Document Query:** "What was the accuracy of the Decision Tree model?"
-   **Comparative Query:** "Compare the methodologies of both papers."
-   **Synthesizing Query:** "What is done in the first paper that is not being done in the second?"
-   **Follow-up Question:** "Can you elaborate on the ensemble methods you just mentioned?"