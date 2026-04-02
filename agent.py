import yaml
import os
import json
import time
import sys
import warnings

from google.adk.agents import SequentialAgent, LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.genai import types

import vertexai

from .chromadb_tool import query_chromadb
from schemas import TriageOutput
from pydantic import ValidationError

warnings.filterwarnings('ignore')

CONFIG_PATH = os.path.join(
    os.path.dirname(__file__),
    "agent_config.yaml"
)

# Loading the config file
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# Setting the environment variables for VERTEXAI authentication
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = config["env"]["google_genai_use_vertexai"]
os.environ["GOOGLE_CLOUD_PROJECT"] = config["env"]["project"]
os.environ["GOOGLE_CLOUD_LOCATION"] = config["env"]["location"]

vertexai.init(
    project=config["env"]["project"],
    location=config["env"]["location"],
    staging_bucket=config["env"]["staging_bucket"]
)

# LLM Assignments for agents
MODEL_EXTRACTOR = config["models"]["extractor"]
MODEL_DECISION = config["models"]["decision"]
MODEL_VALIDATOR = config["models"]["validator"]

# Callback methods

# Function to gate Non-relevant inputs for subsequent agents
def check_relevant_input(callback_context: CallbackContext):
    extracted_raw = callback_context.state.get("extracted_data", "{}")
    
    extracted_raw = extracted_raw.strip()
    if extracted_raw.startswith("```"):
        extracted_raw = extracted_raw.split("```")[1]
        if extracted_raw.startswith("json"):
            extracted_raw = extracted_raw[4:]
    
    try:
        extracted = json.loads(extracted_raw.strip())
    except json.JSONDecodeError:
        return None

    if str(extracted.get("is_relevant_input", True)).lower() == "false":
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Please submit a valid IT support ticket.")]
            )
        )
    return None

# Function to identify non relevant inputs   
def validate_extractor_output(callback_context: CallbackContext):
    extracted_raw = callback_context.state.get("extracted_data", "{}")
    
    extracted_raw = extracted_raw.strip()
    if extracted_raw.startswith("```"):
        extracted_raw = extracted_raw.split("```")[1] 
        if extracted_raw.startswith("json"):
            extracted_raw = extracted_raw[4:]         
    
    try:
        extracted = json.loads(extracted_raw.strip())
    except json.JSONDecodeError as e:
        print(f"[DEBUG] JSON parse failed: {e}, raw: {extracted_raw}")
        return None
    if str(extracted.get("is_relevant_input", True)).lower() == "false":
        print("Please submit a valid IT support ticket.Reverting back to main chat")
        global pipeline_start_time
    
        elapsed = round(time.time() - pipeline_start_time, 2) if pipeline_start_time else None
        time_taken = f"{elapsed}s" if elapsed else "unknown"
        print("time taken:",time_taken)

    return None
    
# Function to initiate the timer
def start_timer(callback_context: CallbackContext):
    global pipeline_start_time
    pipeline_start_time = time.time()
    sys.stderr.write(f"[Reviewing your input]\n")
    sys.stderr.flush()

    return None

# Input function for retrieval mechanism and empyting cache every run
def capture_input(callback_context, **kwargs):
    user_input = callback_context.user_content.parts[0].text
    callback_context.state["ticket_text"]       = user_input
    callback_context.state["extracted_data"]    = ""
    callback_context.state["retrieved_context"] = ""
    callback_context.state["decision_data"]     = ""
    callback_context.state["validator_data"]    = ""
    callback_context.state["sufficiency_data"]  = ""
    return None

# Function to perform retrieval    
def extractor_after_callback(callback_context, **kwargs):
    query = callback_context.state.get("ticket_text", "")

    retrieval = query_chromadb(
        ticket_text=query,
        top_k=config["retrieval"]["top_k"]
    )


    extracted_raw = callback_context.state.get("extracted_data", "{}")
    extracted_raw = extracted_raw.strip()
    if extracted_raw.startswith("```"):
        extracted_raw = extracted_raw.split("```")[1]
        if extracted_raw.startswith("json"):
            extracted_raw = extracted_raw[4:]
    try:
        extracted = json.loads(extracted_raw.strip())
    except json.JSONDecodeError:
        extracted = {}
    extracted["retrieved_context"] = json.loads(retrieval)
    callback_context.state["extracted_data"] = json.dumps(extracted)
    return None

# Function to parse json(used to modify final output)
def parse_json_state(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError as e:
        sys.stderr.write(f"[PARSE ERROR] {e} | raw: {raw[:200]}\n")
        return {}


# Function to get the final clean output 
def print_final_output(callback_context: CallbackContext):

    global pipeline_start_time
    
    elapsed = round(time.time() - pipeline_start_time, 2) if pipeline_start_time else None
    time_taken = f"{elapsed}s" if elapsed else "unknown"

    try:
        decision_raw  = callback_context.state.get("decision_data", "{}")
        validator_raw = callback_context.state.get("validator_data", "{}")
        
        decision  = parse_json_state(decision_raw)
        validator = parse_json_state(validator_raw)
        if str(validator.get("valid", True)).lower() == "false":
            corrected = validator.get("corrected_fields", {})
            decision.update(corrected)
            sys.stderr.write("\n[VALIDATOR CORRECTED THE DECISION]\n")
        else:
            sys.stderr.write("\n[DECISION IS VALID]\n")

        decision["time_to_respond"] = time_taken

        decision.setdefault("recommended_actions", [])
        decision.setdefault("confidence", 0.0)
        decision.setdefault("reasoning_summary", "")

        try:
            validated = TriageOutput.model_validate(decision)

            final_output = validated.model_dump(by_alias=True)

            sys.stderr.write("[PYDANTIC VALIDATION PASSED]\n")

        except ValidationError as e:
            sys.stderr.write("\n[PYDANTIC VALIDATION FAILED]\n")
            sys.stderr.write(str(e) + "\n")

            final_output = decision

        sys.stderr.write(json.dumps(final_output, indent=2) + "\n")
        sys.stderr.flush()

        pipeline_start_time = None

    except Exception as e:
        sys.stderr.write(f"[CALLBACK ERROR] {e}\n")
        sys.stderr.write(f"time_to_respond: {time_taken}\n")

    return None



# Agent Definitions
extractor_agent = LlmAgent(
    name="ExtractorAgent",
    instruction=config["prompts"]["extractor"],
    model=MODEL_EXTRACTOR,
    before_agent_callback=[capture_input, start_timer],
    after_agent_callback=[validate_extractor_output, extractor_after_callback],
    include_contents='none',
    output_key="extracted_data"
)

decision_agent = LlmAgent(
    name="DecisionAgent",
    instruction=config["prompts"]["decision"],
    model=MODEL_DECISION,
    before_agent_callback=check_relevant_input,
    include_contents='none',
    output_key="decision_data"
)

validator_agent = LlmAgent(
    name="ValidatorAgent",
    instruction=config["prompts"]["validator"],
    model=MODEL_VALIDATOR,
    before_agent_callback=check_relevant_input,
    after_agent_callback=print_final_output,
    include_contents='none',
    output_key="validator_data"
)

# Sequential Agent Pipeline
root_agent = SequentialAgent(
    name="IncidentTriagePipeline",
    sub_agents=[extractor_agent, decision_agent, validator_agent]
)

# Runner and session_service for managing execution and context
session_service = InMemorySessionService()

runner = Runner(
    agent=root_agent,
    app_name=config["app"]["name"],
    session_service=session_service
)