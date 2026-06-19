# Agentic Research Assistant — RAG with LangGraph

An intelligent AI research assistant that combines **LangChain**, **LangGraph**, **ChromaDB**, and **GPT-4o-mini** to answer document-specific questions through conditional tool-calling, while bypassing retrieval for general knowledge queries — built following the Discovery-to-Action (DTA) framework.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER QUERY                                   │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     AGENT NODE (GPT-4o-mini)                        │
│  • Reads full conversation history from State                       │
│  • Applies system prompt (grounding + routing rules)                │
│  • Decides: call tool OR respond directly                           │
└──────────────────┬──────────────────────────────────────────────────┘
                   │
         tools_condition edge
                   │
        ┌──────────┴──────────┐
        │ tool_calls present? │
        └────┬──────────┬─────┘
            YES         NO
             │           │
             ▼           ▼
    ┌──────────────┐  ┌──────────────┐
    │  TOOL NODE   │  │    __end__   │
    │  ChromaDB    │  │  (response   │
    │  retrieval   │  │   to user)   │
    └──────┬───────┘  └──────────────┘
           │
           │  (always loops back)
           ▼
    ┌──────────────┐
    │  AGENT NODE  │  ← reads retrieved context, generates final answer
    └──────────────┘
```

**State** accumulates all messages (Human, AI, Tool) across graph steps using the `add_messages` reducer. **MemorySaver** persists state across invocations for multi-turn conversations.

---

## DTA Framework Walkthrough

### Discovery Phase — The Brain & Memory

| Step | What Happens | Key Implementation |
|---|---|---|
| Load PDF | `PyPDFLoader` reads `ai_ethics_reference.pdf` (11 pages, ~25k chars) | `langchain_community.document_loaders` |
| Chunk | `RecursiveCharacterTextSplitter` splits into ~500-char segments with 75-char overlap | Respects paragraph/sentence boundaries |
| Embed | `text-embedding-3-small` converts each chunk to a 1536-dim vector | OpenAI Embeddings API |
| Persist | Vectors + text stored in ChromaDB under `./chroma_db/` | `langchain_chroma.Chroma` |
| Tool | `@tool knowledge_base_search(query)` wraps semantic search | Returns top-4 chunks with page citations |

**Why 500-char chunks with 75-char overlap?**
Chunks large enough to capture a complete idea (a paragraph), but small enough to retrieve precisely. The 15% overlap prevents context loss at boundaries — a sentence that spans two chunks is captured in at least one.

### Technical Phase — The Workflow

```python
# State definition
class State(TypedDict):
    messages: Annotated[list, add_messages]  # accumulates, never overwrites

# Graph assembly
builder = StateGraph(State)
builder.add_node("agent", agent_node)          # LLM decision-maker
builder.add_node("tools", tool_node)           # ChromaDB executor
builder.set_entry_point("agent")
builder.add_conditional_edges("agent", tools_condition, {...})  # routing
builder.add_edge("tools", "agent")             # always loop back
graph = builder.compile(checkpointer=MemorySaver())
```

**`tools_condition`** is a LangGraph built-in that inspects the last `AIMessage`:
- If `tool_calls` is non-empty → route to `"tools"`
- Otherwise → route to `"__end__"` (direct response)

### Action Phase — Test Results

| Test | Query | Routing Path | Result |
|---|---|---|---|
| Retrieval Test | "What are the three main risks of bias?" | Agent → Tool → Agent → End | Named all 3 types with page citations |
| Logic Test | "What is 2+2?" | Agent → End (direct) | "4" — no retrieval triggered |
| Grounding Test | "What AI ethics policies did Google announce in 2024?" | Agent → Tool → Agent → End | "I don't know based on the available documentation." |

---

## Prompt Design Strategy

The system prompt is the primary mechanism for three critical behaviours:

```
SYSTEM PROMPT DESIGN GOALS:
┌─────────────────────────────────────────────────────────────┐
│ 1. RETRIEVAL TRIGGER                                        │
│    "For questions about AI ethics ... ALWAYS use the tool"  │
│    → Ensures knowledge-intensive queries hit ChromaDB       │
├─────────────────────────────────────────────────────────────┤
│ 2. HALLUCINATION PREVENTION                                 │
│    "Respond with 'I don't know' when context insufficient"  │
│    → Removes incentive to confabulate missing information   │
├─────────────────────────────────────────────────────────────┤
│ 3. ROUTING BYPASS                                           │
│    "For simple factual questions ... answer directly"       │
│    → Enables efficient handling of trivial queries          │
└─────────────────────────────────────────────────────────────┘
```

**Why `temperature=0`?** Deterministic responses make the routing logic predictable and testable. Tool-calling decisions should not vary between identical queries.

---

## State Management

The `State` TypedDict uses LangGraph's `add_messages` reducer, which appends new messages rather than replacing them:

```python
# Without add_messages (wrong):
state["messages"] = [new_message]        # ❌ loses history

# With add_messages (correct):
state["messages"] = [*old_messages, new_message]  # ✅ accumulates
```

This accumulation is what enables the agent to "remember" what the tool returned when it loops back for the final answer generation step.

---

## Business Use Case — Legal Contract Review

### Problem
Large law firms review thousands of contracts annually. Junior associates spend 60–80% of billable time on routine document review — checking clauses against policy, flagging non-standard terms, summarising obligations. This work is expensive, slow, and error-prone under deadline pressure.

### Agentic RAG Solution

```
Contract PDFs → ChromaDB (indexed by section) → LangGraph Agent
                                                       │
Attorney: "Does Section 12 cap our liability below the 5× standard?"
                                                       │
                    knowledge_base_search("liability cap Section 12")
                                                       │
                    Result: "Section 12.3: liability capped at 2× annual fees"
                                                       │
                    Agent: "Yes — Section 12.3 caps at 2×, below the 5×
                            company standard. FLAGGED for renegotiation."
```

### Why This Architecture Reduces Human Overhead

| Task | Traditional | Agentic RAG |
|---|---|---|
| Initial contract review (50 pages) | 3–4 hours | 8–12 minutes |
| Policy compliance check | 1–2 hours | Automated |
| Summary memo | 45 minutes | Auto-generated |
| **Senior review time** | **5–6 hours** | **30–45 minutes** |

**Conditional routing** is critical in this context: standard clause queries go to retrieval, but simple questions ("Who are the parties?") are answered directly without unnecessary vector search. **Grounding enforcement** via the "I don't know" instruction prevents confabulation of clause language — catastrophic in a legal setting. **Stateful memory** allows follow-up questions like "Which of those flagged clauses affects our indemnification exposure?" without re-reading the document.

The agent eliminates mechanical reading work, allowing senior lawyers to focus on judgment, negotiation strategy, and client advice.

---

## Project Structure

```
agentic-rag/
├── agentic_rag_langgraph.ipynb   # Main notebook (all cells executed)
├── ai_ethics_reference.pdf       # Knowledge base source document (11 pages)
├── chroma_db/                    # Persisted ChromaDB vector store
│   └── ai_ethics/                # Collection: chunked + embedded document
├── colab_launcher.ipynb          # Self-contained Colab execution notebook
├── requirements.txt              # All Python dependencies
└── README.md                     # This file
```

---

## Ethics and Resources

### VRAM / Compute Implications

This project uses the OpenAI API for both embeddings and LLM inference, so there is no local GPU requirement. However, understanding the resource trade-offs is important for production deployment decisions:

| Approach | VRAM Required | Latency | Cost Model |
|---|---|---|---|
| OpenAI API (this project) | 0 GB (cloud) | 1–3s/query | Per-token pricing |
| Local LLM (Llama 3 8B) | ~10 GB VRAM | 2–8s/query | Infrastructure cost |
| Local LLM (Llama 3 70B) | ~80 GB VRAM | 10–30s/query | High infrastructure |
| Distilled model (Phi-3) | ~4 GB VRAM | 1–4s/query | Infrastructure cost |

For enterprise RAG deployments, the choice between API-based and self-hosted models involves a privacy / cost / latency trade-off. Organisations handling confidential documents (legal contracts, medical records) often prefer self-hosted models to avoid sending sensitive text to third-party APIs — even when this means accepting higher infrastructure costs and lower raw performance.

### Ethical Considerations in RAG Systems

- **Attribution and hallucination**: RAG reduces but does not eliminate hallucination. Always cite retrieved sources and implement grounding instructions ("I don't know" when context is insufficient).
- **Knowledge base currency**: Vector stores become outdated as the underlying domain evolves. Production systems need scheduled re-indexing and change detection.
- **Retrieval bias**: If the source documents themselves contain biased information, the RAG system will faithfully retrieve and amplify that bias. Document curation is an ethical responsibility.
- **Access control**: In multi-user deployments, retrieval must respect document-level access controls — a user should not retrieve content they are not authorised to see, even indirectly through an agent's response.

---

## Dependencies

```
langchain              # Document loading, text splitting, tool abstraction
langchain-openai       # OpenAI LLM and embeddings integration
langchain-community    # PyPDFLoader and community integrations
langchain-chroma       # ChromaDB vector store integration
langgraph              # Stateful graph workflow engine
chromadb               # Vector database
pypdf                  # PDF parsing
sentence-transformers  # (fallback embedding option)
```

---

## Author

Hassan ([@iamzaksz](https://github.com/zaksz1991)) · RuffNeck Entertainment  
Darey.io AI Engineering Programme — Agentic RAG Module
