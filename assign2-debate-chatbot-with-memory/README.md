# Assignment 2: Real-Time Multi-Agent Debate Chatbot with Memory

LangGraph debate with **Moderator** (round flow + verdict), **Pro** and **Con** agents, **streaming** status lines, and **Chroma** archive of past debates.

## Setup

From repo root, use the course `.venv` kernel.

```bash
cd assign2-debate-chatbot-with-memory
# If chromadb is missing:
python -m pip install -r requirements-extra.txt
```

Copy `.env` from repo root if needed. **Default LLM is Ollama** (even if `OPENAI_API_KEY` is set but has no credits):

- `LLM_PROVIDER=ollama` (default) or `openai` to use OpenAI
- `OLLAMA_CHAT_MODEL=llama3.1`
- `OLLAMA_BASE_URL=http://localhost:11434/v1`

Optional: delete `chroma_db/` to reset debate memory.

## Run

Open **`debate_chatbot.ipynb`** and run all cells, or:

```python
from debate_graph import stream_debate, run_debate

for chunk in stream_debate("AI in hiring"):
    print(chunk)
```

## Flow

1. **Retrieve** similar past debates from Chroma → hidden context for Pro/Con  
2. **Opening** → Pro → Con  
3. **Rebuttal** → Pro → Con  
4. **Closing** → Pro → Con  
5. **Moderator verdict** → **persist** summary to Chroma  

## Demo script (≤5 min recording)

1. Show empty or fresh `chroma_db/`.  
2. Run **Topic 1:** `AI in hiring` — stream status + transcript + verdict.  
3. Run **Topic 2:** `Should AI replace recruiters?` — point out retrieval finds Topic 1 and agents should **avoid repeating** the same points.  
4. Show Chroma search cell / stored summaries.  

## Deliverables checklist

- [x] Working chatbot demo (notebook + `debate_graph.py`)  
- [x] Opening → Rebuttal → Closing → Verdict  
- [x] Streaming (`custom` status + optional `updates`)  
- [x] Vector DB storage (Chroma)  
- [x] Two related topics demo  
- [ ] README (this file)  
- [ ] ≤5 min demo recording (you)  

## Rubric mapping

| Area | Points | Where |
|------|--------|--------|
| Flow | 3 | `debate_graph.py` graph edges + rounds |
| Streaming | 2 | `get_stream_writer` + notebook stream loop |
| Memory | 3 | Chroma retrieve at start + persist after verdict |
| Code/README | 2 | This README + notebook notes |

## Learning topics covered

- State: `topic`, `round_index`, `transcript`, `word_limit`, `retrieved_memory`  
- Moderator nodes + conditional edges after each **Con** turn  
- Pro/Con read opponent `pro_last` / `con_last`  
- Streaming status (`Pro Agent is rebutting…`)  
- Save/search debate summaries in Chroma  

## When not to use this pattern

- Single-shot Q&A (no multi-round structure)  
- Strictly factual lookup (use RAG only, not debate agents)  
- High-stakes decisions without human review  