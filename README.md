# Logistics agent

[![CI](https://github.com/Parthyyyy/Logistics-AI-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Parthyyyy/Logistics-AI-Agent/actions/workflows/ci.yml)

Ask a supply chain question and the agent decides where to look: in your own documents, on the live web, or both. It shows each step, so you can see why it gave that answer.

| Question | Where it should look |
|---|---|
| What is our returns policy? | Documents |
| Are there port delays today? | Web |
| Do today's port delays affect our delivery times? | Both |

```mermaid
flowchart LR
  Q[Question] --> A{Agent}
  A -->|our own rules| D[Document search]
  A -->|live information| W[Web search]
  D --> A
  W --> A
  A --> R[Answer with sources]
```

## Run it

You need Python 3.12 and a free [Groq API key](https://console.groq.com/keys).

```
pip install -r requirements.txt
cp .env.example .env        # then add your key
streamlit run app.py
```

Press **Use the sample handbook**, then try the questions above. The first start downloads a 90 MB search model.

With Docker:

```
docker build -t logistics-agent .
docker run -p 8501:8501 -e GROQ_API_KEY=your-key -v documents:/app/data logistics-agent
```

## How it works

- `agent.py` builds the agent with LangChain and LangGraph and gives it two tools. It stops an agent that keeps calling tools without reaching an answer.
- `library.py` reads PDFs and finds passages by meaning, using ChromaDB and an embedding model that runs on your computer. It is the same code as in [logistics-rag-system](https://github.com/Parthyyyy/logistics-rag-system).
- `app.py` is the Streamlit page.

## Check a change

```
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests play back scripted model replies, so they check the routing code without a key. They don't measure how well the real model chooses.

## Limits

Questions and passages are sent to Groq, and searches to public search engines. Free web search is sometimes refused when it is used a lot. There is no sign-in.

## Background

Made during the Datagami skill course at Medi-Caps University, 2026. It brings the course's three topics together: generative AI, agents and DevOps.
