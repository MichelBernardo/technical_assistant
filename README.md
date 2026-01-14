# FXP-2000 Technical Assistant

Hi! This is a project I developed to demonstrate how Generative Artificial Intelligence can be applied in the real world, especially in technical support.

The idea is simple: instead of flipping through a 50-page UPS manual to find information, you ask the assistant. They read the document to you and answer your questions as if they were a product expert, maintaining the context of the entire conversation.

## What's Under the Hood?

For this project, I used a technique called **RAG (Retrieval-Augmented Generation)**. This allows the language model to consult the official manual in real time before generating a response, ensuring technical accuracy.

* **Brain (LLM):** Mistral-8x22b (via NVIDIA AI Endpoints).
* **Vectorization:** NVIDIA Embeddings to transform text into mathematical data.
* **Database:** FAISS for instant search within the PDF.
* **Orchestration:** LangChain (v0.3) to manage data flow and memory.

* **Interface:** A modern and user-friendly chat screen made with Gradio.

## Repository Structure

* `main.py`: Entry point that integrates the logic and the interface.
* `src/rag.py`: All the search, memory, and LLM connection intelligence.
* `ui/gradio.py`: Visual chat interface settings.
* `data/`: Folder where the PDF manual, which serves as a knowledge source, is located.

## How to run it on your machine

### 1. Preparing the Ground
First, clone the repository and enter the folder:

```bash
git clone [https://github.com/your-username/technical_assistant.git](https://github.com/your-username/technical_assistant.git)
cd technical_assistant
```

I recommend creating a virtual environment to keep the libraries organized:

```bash
python -m venv venv
source venv/bin/activate
```

### 2. Installing the dependencies

```bash
pip install -r requirements.txt
```

### 3. Setting up your keys

```bash
NVIDIA_API_KEY: "your_key_here"
```

### 4. Running

```bash
python main.py
```

The terminal will generate a local link (something like http://127.0.0.1:7860). Just open it in your browser!

Developed by Michel Bernardo as an exploratory project in Generative AI and Agents. EOF