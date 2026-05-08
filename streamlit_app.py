import streamlit as st
import json
from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import hashlib
import re
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

# -------------------
# MeetingState
# -------------------
class MeetingState(TypedDict):
    transcript: str
    
    topics: List[str]
    summary: str
    
    action_items: List[Dict]  # [{task, owner}]
    priorities: Optional[List[str]]
    
    validated_tasks: Optional[List[Dict]]
    
    final_report: Dict

# -------------------
# Utility Functions
# -------------------
import json
import hashlib
import re
from pydantic import BaseModel, Field
from typing import Optional

# Schema
class TaskModel(BaseModel):
    task_id: str
    task: str
    owner: str = "Not specified"
    priority: Optional[str] = "Low"
    confidence: float = Field(ge=0, le=1)
    ambiguous: bool

# Normalize
def normalize_task(task: str) -> str:
    task = task.lower()
    task = re.sub(r"[^\w\s]", "", task)
    return task.strip()

# Deterministic ID
def generate_task_id(task: str) -> str:
    norm = normalize_task(task)
    return hashlib.md5(norm.encode()).hexdigest()[:8]

# Validation wrapper
def normalize_llm_output(response):
    if isinstance(response, tuple):
        response = response[0]
    if hasattr(response, "content"):
        return normalize_llm_output(response.content)
    if hasattr(response, "text") and not isinstance(response, str):
        return normalize_llm_output(response.text)
    if isinstance(response, dict):
        wrapper_keys = {"type", "text", "content", "role", "additional_kwargs"}
        if set(response.keys()) & wrapper_keys:
            if "text" in response:
                return normalize_llm_output(response["text"])
            if "content" in response:
                return normalize_llm_output(response["content"])
        return {k: normalize_llm_output(v) for k, v in response.items()}
    if isinstance(response, list):
        normalized = [normalize_llm_output(item) for item in response]
        flattened = []
        for item in normalized:
            if isinstance(item, list):
                flattened.extend(item)
            else:
                flattened.append(item)
        if all(isinstance(item, str) for item in flattened):
            joined = "\n".join(flattened)
            normalized_text = normalize_llm_output(joined)
            if not isinstance(normalized_text, list):
                return normalized_text
        return flattened
    if isinstance(response, str):
        stripped = response.strip()
        if not stripped:
            return stripped
        # strip markdown code fences like ```json ... ```
        if stripped.startswith("```"):
            fence_end = stripped.rfind("```")
            if fence_end != -1 and fence_end > 3:
                inner = stripped[3:fence_end].strip()
                if inner.lower().startswith("json"):
                    inner = inner[len("json"):].strip()
                return normalize_llm_output(inner)
            # single-line fence start marker
            inner = stripped[3:].strip()
            if inner.lower() == "json":
                return ""
            return normalize_llm_output(inner)
        if stripped.lower().startswith("json\n"):
            stripped = stripped[len("json\n"):].strip()
        try:
            parsed = json.loads(stripped)
            return normalize_llm_output(parsed)
        except Exception:
            return response
    return response


def validate_llm_output(raw_output):
    raw_output = normalize_llm_output(raw_output)

    if isinstance(raw_output, list):
        validated = []
        for item in raw_output:
            if isinstance(item, str):
                item = normalize_llm_output(item)
            if isinstance(item, list):
                validated.extend(validate_llm_output(item))
                continue
            if isinstance(item, dict):
                validated.append(TaskModel(**item).dict())
                continue
            raise TypeError(f"Cannot validate list item of type {type(item).__name__}: {item}")
        return validated

    if isinstance(raw_output, dict):
        try:
            return [TaskModel(**raw_output).dict()]
        except Exception:
            if "text" in raw_output:
                return validate_llm_output(raw_output["text"])
            if "content" in raw_output:
                return validate_llm_output(raw_output["content"])
            raise

    try:
        data = json.loads(raw_output)
        return [TaskModel(**item).dict() for item in data]
    except Exception:
        repair_prompt = f"""
        Fix this JSON to match schema:
        {raw_output}

        Required fields:
        task_id, task, owner, priority, confidence, ambiguous
        """
        fixed = llm.invoke(repair_prompt)
        return validate_llm_output(fixed)

# ----------------------
# Input Node
# ----------------------
def input_node(state: MeetingState):
    return state

# ----------------------
# Topic Extraction Agent
# ----------------------
def topic_agent(state: MeetingState):
    prompt = f"""
    Read a meeting transcript and extract the main discussion topics.

    Rules for extraction:
    - Identify only high-level topics (major themes or agenda items).
    - Ignore small talk, filler, or off-topic discussion.
    - Merge similar ideas into a single topic.
    - Do not include redundant or overlapping topics.
    - Keep each topic short and precise (2–6 words).
    - Do not include explanations, speaker names, or timestamps.
    - Output must be structured and readable format.

    Transcript:
    {state['transcript']}
    """
    topics = normalize_llm_output(llm.invoke(prompt))
    return {"topics": topics}

# ------------------------
# Summarization Agent
# ------------------------
def summary_agent(state: MeetingState):
    prompt = f"""
    Generate a concise summary of a meeting based on the provided transcript and/or extracted topics.

    Rules for summarization:
    - Write a clear summary of what the meeting was about.
    - Focus on key discussions, decisions, and outcomes.
    - Keep the summary between 3 to 5 sentences.
    - Use simple, professional language.
    - Do not include speaker names, timestamps, or filler content.
    - Do not hallucinate information not present in the input.
    - Ensure the summary reflects the most important points.
    - Output must be structured and readable format.

    Transcript:
    {state['transcript']}
    """
    summary = normalize_llm_output(llm.invoke(prompt))
    return {"summary": summary}

# ------------------------
# Action Extraction Agent
# ------------------------
def action_agent(state: MeetingState):
    prompt = f"""
    Analyze a meeting transcript and extract all action items (tasks assigned during the meeting).

    Rules for extraction:
    - Identify only actionable tasks or clearly implied follow-ups.
    - Ignore general discussion, ideas without commitment, or background context.
    - Each action item must include:
        1. Task description (clear and concise)
        2. Owner (person responsible)
    - If the owner is not explicitly mentioned, use: "Not specified"
    - Do not infer or guess owners.
    - Keep task descriptions short (5–15 words).
    - Remove duplicates or overlapping tasks.
    - Output must be structured and readable format.

    Transcript:
    {state['transcript']}
    """

    actions = normalize_llm_output(llm.invoke(prompt))
    
    # Normalize empty response
    if not actions or actions == "[]":
        return {"action_items": []}
    
    return {"action_items": actions}

# ------------------------
# Conditional Router Agent
# ------------------------
def route_after_actions(state: MeetingState):
    if not state["action_items"]:
        return "no_actions"
    return "has_actions"

# -----------------------------
# Priority Classification Agent
# -----------------------------
def priority_agent(state: MeetingState):
    prompt = f"""
    Assign a priority level to each action item based on the meeting transcript.

    Rules for classification:
    - Classify each task into one of three categories:
     - High Priority
     - Medium Priority
     - Low Priority
     - Use explicit urgency cues such as:
     - "urgent", "ASAP", "immediately" → High Priority
     - "by tomorrow", "today", "this week" → High Priority
     - "soon", "next week" → Medium Priority
     - "whenever possible", "no rush", "later" → Low Priority
    - If no clear urgency is mentioned:
    - Default to Medium Priority
    - Do not invent urgency not present in the input.
    - Keep classification consistent and deterministic.
    - Output must be structured and readable format.

    Tasks:
    {state['action_items']}
    """

    priorities = normalize_llm_output(llm.invoke(prompt))
    return {"priorities": priorities}

# -------------------
# Final Output Node
# -------------------
def final_node(state: MeetingState):

    if not state["action_items"]:
        return {
            "final_report": {
                "Meeting Summary": state["summary"],
                "Key Topics": state["topics"],
                "Message": "No action items identified in this meeting."
            }
        }

    validated = state.get("validated_tasks", [])

    return {
        "final_report": {
            "Meeting Summary": state["summary"],
            "Key Topics": state["topics"],
            "Tasks Detailed": validated
        }
    }

# -------------------
# Building Graph
# -------------------

workflow = StateGraph(MeetingState)

# Nodes
workflow.add_node("input", input_node)
workflow.add_node("topics", topic_agent)
workflow.add_node("summary", summary_agent)
workflow.add_node("actions", action_agent)
workflow.add_node("priority", priority_agent)
workflow.add_node("final", final_node)

# Entry
workflow.add_edge(START, "input")

# Flow
workflow.add_edge("input", "topics")
workflow.add_edge("topics", "summary")
workflow.add_edge("summary", "actions")

# Conditional
workflow.add_conditional_edges(
    "actions",
    route_after_actions,
    {
        "no_actions": "final",
        "has_actions": "priority"
    }
)

workflow.add_edge("priority", "final")
workflow.add_edge("final", END)

app_graph = workflow.compile()

# Streamlit UI
st.title("Meeting Transcript Analyzer")

st.sidebar.header("Upload Transcript")
uploaded_file = st.sidebar.file_uploader("Choose a text file", type="txt")

if uploaded_file is not None:
    transcript = uploaded_file.read().decode("utf-8")
    st.sidebar.success("File uploaded successfully!")

    if st.button("Analyze Transcript"):
        with st.spinner("Analyzing..."):
            input_data = {"transcript": transcript}
            result = app_graph.invoke(input_data)

        st.header("Analysis Results")
        report = result["final_report"]

        st.subheader("Meeting Summary")
        st.write(report["Meeting Summary"])

        st.subheader("Key Topics")
        if isinstance(report["Key Topics"], list):
            for topic in report["Key Topics"]:
                st.write(f"- {topic}")
        else:
            st.write(report["Key Topics"])

        if "Tasks Detailed" in report:
            st.subheader("Action Items")
            tasks = report["Tasks Detailed"]
            if tasks:
                for task in tasks:
                    st.write(f"**Task ID:** {task['task_id']}")
                    st.write(f"**Task:** {task['task']}")
                    st.write(f"**Owner:** {task['owner']}")
                    st.write(f"**Priority:** {task['priority']}")
                    st.write(f"**Confidence:** {task['confidence']}")
                    st.write(f"**Ambiguous:** {task['ambiguous']}")
                    st.markdown("---")
            else:
                st.write("No action items identified.")
        else:
            st.write(report.get("Message", "No tasks found."))
else:
    st.write("Please upload a meeting transcript file to get started.")