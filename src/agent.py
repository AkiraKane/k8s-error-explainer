"""ReAct-style agent for multi-step Kubernetes diagnostics.

The agent follows a THINK -> ACT -> OBSERVE loop:
  1. THINK: reason about what information is needed next
  2. ACT:   call a tool to gather that information
  3. OBSERVE: incorporate the tool result into context
  4. Repeat until enough evidence is gathered, then produce a diagnosis
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any

from tools import (
    AVAILABLE_TOOLS,
    TOOL_DESCRIPTIONS,
    ToolResult,
    describe_pod,
    get_deployment_status,
    get_events,
    get_logs,
    get_related_resources,
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AgentStep:
    """One step in the ReAct loop."""
    step_number: int
    thought: str  # THINK
    action: str  # tool name
    action_input: str  # arguments to the tool
    observation: str  # result from the tool


@dataclass
class Diagnosis:
    """Final structured output from the agent."""
    summary: str
    root_cause: str
    evidence: list[str] = field(default_factory=list)
    fix_commands: list[str] = field(default_factory=list)
    steps_taken: list[AgentStep] = field(default_factory=list)

    def to_markdown(self) -> str:
        parts = [
            "## Diagnosis",
            "",
            f"**Summary:** {self.summary}",
            "",
            f"**Root Cause:** {self.root_cause}",
            "",
        ]
        if self.evidence:
            parts.append("**Evidence:**")
            for e in self.evidence:
                parts.append(f"- {e}")
            parts.append("")
        if self.fix_commands:
            parts.append("**Fix Commands:**")
            parts.append("```bash")
            for cmd in self.fix_commands:
                parts.append(cmd)
            parts.append("```")
            parts.append("")
        if self.steps_taken:
            parts.append("**Investigation Steps:**")
            for step in self.steps_taken:
                parts.append(f"  Step {step.step_number}: {step.thought}")
                parts.append(f"    -> Ran: {step.action}({step.action_input})")
            parts.append("")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = """\
You are a Kubernetes diagnostic agent. You investigate problems step by step \
using a THINK-ACT-OBSERVE loop.

{tool_descriptions}

## Response format

Every response MUST be valid JSON with this structure:
{{
  "thought": "<your reasoning about what to do next>",
  "action": "<tool_name or 'finish'>",
  "action_input": "<arguments for the tool, or empty if finishing>",
  "diagnosis": {{
    "summary": "<one-line summary>",
    "root_cause": "<detailed root cause>",
    "evidence": ["<evidence item 1>", ...],
    "fix_commands": ["<command 1>", ...]
  }}
}}

When action is "finish", include the diagnosis object. \
When action is a tool name, diagnosis should be null.

Rules:
- Only call tools you haven't called yet with the same arguments.
- After 2-3 observations you should usually have enough to diagnose.
- If a tool fails, note it and try a different angle.
- Always finish with a diagnosis eventually.
"""


def _build_system_prompt() -> str:
    return AGENT_SYSTEM_PROMPT.format(tool_descriptions=TOOL_DESCRIPTIONS)


def _build_user_message(pod: str, namespace: str, history: list[AgentStep]) -> str:
    """Build the conversation message for the current step."""
    if not history:
        return (
            f"Diagnose the problem with pod '{pod}' in namespace '{namespace}'.\n"
            "Start by describing the pod to understand its current state."
        )

    parts = [
        f"Investigating pod '{pod}' in namespace '{namespace}'.",
        "",
    ]
    for step in history:
        parts.append(f"### Step {step.step_number}")
        parts.append(f"THINK: {step.thought}")
        parts.append(f"ACT: {step.action}({step.action_input})")
        parts.append(f"OBSERVE:\n{step.observation[:2000]}")
        parts.append("")

    parts.append("What is your next step? Respond with JSON.")
    return "\n".join(parts)


def _call_llm(system: str, user: str, ollama_url: str, model: str) -> str:
    """Call the LLM (Ollama or OpenAI fallback) and return raw text."""
    import urllib.request
    import urllib.error
    import os

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 1024},
    }

    try:
        req = urllib.request.Request(
            f"{ollama_url}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read())
            return result["message"]["content"].strip()
    except urllib.error.URLError:
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            return _call_openai(system, user, openai_key)
        raise ConnectionError(
            f"Cannot connect to Ollama at {ollama_url}. "
            "Start Ollama: ollama serve"
        )


def _call_openai(system: str, user: str, api_key: str) -> str:
    """OpenAI fallback."""
    import urllib.request

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read())
        return result["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_agent_response(raw: str) -> dict[str, Any]:
    """Parse the LLM's JSON response.

    Handles common LLM quirks:
    - JSON wrapped in ```json ... ``` fences
    - Extra text before/after the JSON block
    """
    # Try direct parse first
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding the outermost { ... }
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # If all parsing fails, return a finish action with a fallback
    return {
        "thought": "Failed to parse LLM response as JSON.",
        "action": "finish",
        "action_input": "",
        "diagnosis": {
            "summary": "Could not complete analysis (LLM response parsing failed).",
            "root_cause": "The diagnostic agent encountered a response format error.",
            "evidence": [raw[:500]],
            "fix_commands": [],
        },
    }


def parse_tool_call(action: str, action_input: str, pod: str, namespace: str) -> tuple[str, dict]:
    """Parse a tool call into (tool_name, kwargs).

    Returns (tool_name, kwargs_dict).
    """
    tool_name = action.strip()

    # Default arguments
    kwargs: dict[str, Any] = {}

    if tool_name == "describe_pod":
        kwargs = {"pod": pod, "namespace": namespace}
    elif tool_name == "get_logs":
        kwargs = {"pod": pod, "namespace": namespace, "tail": 100}
        # Parse optional tail=N from action_input
        tail_match = re.search(r"tail[=:]?\s*(\d+)", action_input)
        if tail_match:
            kwargs["tail"] = int(tail_match.group(1))
    elif tool_name == "get_events":
        kwargs = {"namespace": namespace}
    elif tool_name == "get_related_resources":
        kwargs = {"pod": pod, "namespace": namespace}
    elif tool_name == "get_deployment_status":
        # Try to extract deployment name from action_input
        dep_name = action_input.strip() or pod.rsplit("-", 1)[0] if "-" in pod else pod
        kwargs = {"deployment": dep_name, "namespace": namespace}

    return tool_name, kwargs


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    """Configuration for the diagnostic agent."""
    ollama_url: str = "http://localhost:11434"
    model: str = "llama3.2"
    max_steps: int = 5
    verbose: bool = False


def run_agent(
    pod: str,
    namespace: str = "default",
    config: AgentConfig | None = None,
) -> Diagnosis:
    """Run the ReAct diagnostic agent loop.

    Returns a Diagnosis with the root cause, evidence, and fix commands.
    """
    if config is None:
        config = AgentConfig()

    system_prompt = _build_system_prompt()
    history: list[AgentStep] = []
    visited_tools: set[tuple[str, str]] = set()  # (tool_name, action_input) dedup

    for step_num in range(1, config.max_steps + 1):
        if config.verbose:
            print(f"\n--- Step {step_num}/{config.max_steps} ---")

        # Build prompt and call LLM
        user_msg = _build_user_message(pod, namespace, history)
        raw_response = _call_llm(system_prompt, user_msg, config.ollama_url, config.model)

        # Parse response
        parsed = parse_agent_response(raw_response)
        thought = parsed.get("thought", "")
        action = parsed.get("action", "finish")
        action_input = parsed.get("action_input", "")
        diagnosis_data = parsed.get("diagnosis")

        if config.verbose:
            print(f"THINK: {thought}")
            print(f"ACT: {action}({action_input})")

        # If the agent wants to finish
        if action == "finish" or action.lower() == "finish":
            if diagnosis_data:
                return Diagnosis(
                    summary=diagnosis_data.get("summary", "No summary provided."),
                    root_cause=diagnosis_data.get("root_cause", "Unknown."),
                    evidence=diagnosis_data.get("evidence", []),
                    fix_commands=diagnosis_data.get("fix_commands", []),
                    steps_taken=history,
                )
            # If no diagnosis was provided, synthesize one from the history
            return _synthesize_diagnosis(history, pod, namespace)

        # Validate tool exists
        if action not in AVAILABLE_TOOLS:
            observation = (
                f"Unknown tool '{action}'. "
                f"Available tools: {', '.join(AVAILABLE_TOOLS.keys())}"
            )
            history.append(AgentStep(
                step_number=step_num,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
            ))
            continue

        # Dedup: skip if we already ran the same tool with same args
        dedup_key = (action, action_input)
        if dedup_key in visited_tools:
            observation = f"Already ran {action}({action_input}). Use a different tool or finish."
            history.append(AgentStep(
                step_number=step_num,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
            ))
            continue

        visited_tools.add(dedup_key)

        # Execute the tool
        tool_name, kwargs = parse_tool_call(action, action_input, pod, namespace)
        tool_fn = AVAILABLE_TOOLS[tool_name]
        try:
            result: ToolResult = tool_fn(**kwargs)
            observation = result.data
        except Exception as exc:
            observation = f"Tool execution failed: {exc}"

        if config.verbose:
            print(f"OBSERVE: {observation[:200]}...")

        history.append(AgentStep(
            step_number=step_num,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=observation,
        ))

    # Max steps reached -- synthesize diagnosis from gathered evidence
    return _synthesize_diagnosis(history, pod, namespace)


def _synthesize_diagnosis(
    history: list[AgentStep], pod: str, namespace: str
) -> Diagnosis:
    """Build a diagnosis from the accumulated observations when the agent
    runs out of steps without explicitly finishing."""
    evidence = []
    for step in history:
        if step.observation and not step.observation.startswith("Already ran"):
            evidence.append(f"{step.action}: {step.observation[:200]}")

    return Diagnosis(
        summary=f"Investigation of {namespace}/{pod} reached step limit without conclusive diagnosis.",
        root_cause="Agent gathered evidence but could not reach a definitive conclusion within the allowed steps.",
        evidence=evidence,
        fix_commands=[
            f"kubectl describe pod {pod} -n {namespace}",
            f"kubectl logs {pod} -n {namespace} --tail=200",
        ],
        steps_taken=history,
    )
