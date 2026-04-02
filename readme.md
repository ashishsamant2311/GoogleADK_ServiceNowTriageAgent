# IT Incident Triage — Multi-Agent System

An intelligent IT helpdesk triage system built on **Google Agent Development Kit (ADK)** and **Gemini**, using a sequential multi-agent pipeline to automatically triage IT support tickets against historical incident data.

---

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Setup](#setup)
- [Running the System](#running-the-system)
- [Assumptions](#assumptions)
- [Known Limitations](#known-limitations)
- [Future Upgrades](#future-upgrades)

---

## Overview

When a user submits an IT support ticket, the system:

1. Extracts structured information from the raw ticket text
2. Retrieves similar past incidents from a ChromaDB vector store
3. Makes a triage decision (priority, impact, assignment group, service offering)
4. Validates the decision for logical consistency
5. Outputs a final, corrected triage result with confidence score, next steps, and reasoning

Irrelevant support issues are detected early and rejected before any expensive LLM calls are made downstream.

---

## Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  SequentialAgent                    │
│                                                     │
│  ┌─────────────────┐                                │
│  │ ExtractorAgent  │  gemini-2.0-flash              │
│  │                 │  • Extracts issue_type,        │
│  │                 │    systems, urgency signals    │
│  │                 │  • Flags non-IT inputs         │
│  │                 │  • Triggers ChromaDB retrieval │
│  └───────┬─────────┘                                │
│          │  [GATE] is_relevant_input = false → STOP │
│          ▼                                          │
│  ┌─────────────────┐                                │
│  │  DecisionAgent  │  gemini-2.5-pro                │
│  │                 │  • Assigns priority & impact   │
│  │                 │  • Picks assignment group from │
│  │                 │    retrieved_context           │
│  │                 │  • Generates confidence score  │
│  └───────┬─────────┘                                │
│          ▼                                          │
│  ┌─────────────────┐                                │
│  │ ValidatorAgent  │  gemini-2.0-flash              │
│  │                 │  • Checks logical consistency  │
│  │                 │  • Corrects mismatched fields  │
│  │                 │  • Outputs final triage result │
│  └─────────────────┘                                │
└─────────────────────────────────────────────────────┘
    │
    ▼
Final Triage Output
```

### Thought Process Behind the Architecture

**Separation of concerns.** Each agent has one job - extract, decide, or validate. Prompt failures are isolated, if the decision agent underperforms, you tune only its prompt without touching extraction logic.

**Sequential pipeline matches natural triage workflow.** IT triage is inherently ordered. Extract before deciding, validate before outputting. A sequential agent mirrors this dependency chain exactly, making the flow predictable and debuggable.

**RAG via ChromaDB grounds decisions in real data.** The decision agent is anchored to your organisation's own past incidents rather than the LLM's general IT knowledge. `assignment_group` and `service_offering` reflect how your team actually resolves issues. Retriever embedding size has been reduced from 3072 to 768 dimensions for faster retrieval, reducing CPU Time by 2-20ms.

**Smarter model only where it matters.** `gemini-2.0-flash` handles extraction (a structured parsing task) while `gemini-2.5-pro` handles decision (a reasoning-heavy task). Deliberate cost-latency tradeoff.

**Early rejection gate prevents wasted compute.** The `is_relevant_input` check stops the pipeline immediately for non-IT inputs. Irrelevant queries never reach the more expensive downstream agents.

**Validator as a self-correction layer.** Rather than trying to make the decision agent perfect, a dedicated checker catches and corrects logical inconsistencies. This mirrors audit functions that exist as separate roles.

**Pydantic for validation.** Rather than relying on the LLM prompt for a well formed generated JSON, we have added validation using Pydantic which raises errors in the schema of the fields. 

### Key Components

| Component | Description |
|---|---|
| `agent.py` | Agent definitions, callbacks, pipeline setup |
| `chromadb_tool.py` | ChromaDB query using Vertex AI embeddings |
| ChromaDB | Persistent vector store of historical ServiceNow incidents |


### Callback Flow

```
before_agent_callback → capture_input()          — captures ticket, resets state
                        start_timer()             — starts latency clock
after_agent_callback  → validate_extractor()      — gates non-IT inputs
                        extractor_after()          — runs ChromaDB retrieval, merges into state
before_agent_callback → check_relevant_input()    — skips downstream agents if irrelevant
after_agent_callback  → print_final_output()      — merges validator corrections, prints result
```

---

## Setup

### Prerequisites
- Python 3.10+
- Google Cloud project with Vertex AI API enabled
- A populated ChromaDB collection (created independently)

### 1. Install Dependencies
```bash
pip install requirements.txt
```

### 2. Configure Environment
```bash
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
export GOOGLE_GENAI_USE_VERTEXAI=TRUE
```

### 3. Verify ChromaDB
Run your vector database creation script before starting the agent. Then confirm:
```python
import chromadb
client = chromadb.PersistentClient(path="/your/chroma/path")
print(client.list_collections())  # → [Collection(name=servicenow_snit_mp)]
print(collection.count())         # → > 0
```
Ensure ingestion uses `gemini-embedding-001` with `output_dimensionality=768` - mismatched dimensions will produce empty retrieval results.

---

## Running the System

```bash
adk run agents(Where agents is the agent folder)
```

Submit a ticket at the prompt:
```
[user]: My laptop needs a password reset
```

### Example Output
```json
[DECISION IS VALID]
{
  "ticket_id": "INC_481",
  "triage_decision": {
    "assignment_group": "solveit service desk - english",
    "service_offering": "active directory",
    "priority": "4 - Low",
    "impact": "3 - Low"
  },
  "clarifying questions": [
    "What is your username or email address?",
    "What is the operating system of your laptop (Windows, macOS, etc.)?"
  ],
  "recommended_actions": [
    "Ask the user for their username and the operating system of the laptop.",
    "Once the information is gathered, follow the standard procedure for password reset via Active Directory.",
    "Suggest the user try the self-service password reset portal if available."
  ],
  "confidence": 0.7,
  "time_to_respond": "72.09s",
  "reasoning_summary": "The triage decision is based on a strong match with past incidents. The issue is a standard 'password reset' for a 'laptop'. Historical data consistently shows these incidents are assigned to 'solveit service desk - english' with the service offering 'active directory'. The impact is '3 - Low' as it affects a single user. With no urgency signals, the priority is set to '4 - Low'. Confidence is reduced from maximum because essential information like username and OS is missing, requiring clarification before resolution can proceed."
}
```

---

## Assumptions

- **ChromaDB is pre-populated.** The system expects a populated collection at startup. It does not ingest incidents at runtime.
- **Retrieved context drives triage values.** `assignment_group` and `service_offering` are sourced exclusively from ChromaDB. The model is instructed not to invent values.
- **Ticket text is the sole input.** No attachments, screenshots, error logs, or structured metadata (device ID, employee ID) are processed. All decisions are made from free-text only.
- **One issue per ticket.** Although `multiple_issues_detected` is extracted, compound tickets are triaged as a single unit.
- **Gemini quota is sufficient.** No retry logic or fallback model is implemented. Quota exhaustion or a regional outage will halt the pipeline.
- **Vertex AI is the LLM backend.** The system uses `GOOGLE_GENAI_USE_VERTEXAI=TRUE` and is not configured for the public Gemini API.
- **CLI is the only interface.** No REST API, webhook, or ServiceNow integration layer is implemented yet.

---

## Known Limitations

- **Retrieval quality is a hard dependency.** Weak or biased historical data in ChromaDB directly degrades triage output.
- **Historical bias.** Priority and assignment group suggestions inherit any systematic biases present in past incident data.
- **LLM schema not enforced at model level.** Agents are instructed to return strict JSON but `output_schema` is not enforced - `parse_json_state()` handles occasional markdown fence violations as a workaround. While Pydantic based validation is implemented, no feedback loop to LLM to rectify the errors exists.
- **Irrelevant input gate is LLM-dependent.** The `is_relevant_input` check relies on the extractor model - it is not a rule-based filter and can misclassify ambiguous inputs.
- **No multi-turn clarification.** Clarifying questions are surfaced in the output but the pipeline does not pause and wait for user responses before proceeding.
- **In-memory session only.** `InMemorySessionService` means all state is lost on restart with no audit trail of past decisions.

---

## Future Upgrades

- **Reflection loop** - route validator corrections back to the decision agent for a second pass until `valid = true`
- **Multi-turn clarification agent** - pause pipeline, collect user answers, re-trigger from decision step
- **Confidence-based routing** - auto-resolve high-confidence decisions, escalate low-confidence ones to human analysts
- **Feedback ingestion pipeline** - capture resolved ticket outcomes, re-ingest corrections into ChromaDB for continuous improvement
- **Multi-language support** - language detection + translation agent before extraction for global IT support teams
