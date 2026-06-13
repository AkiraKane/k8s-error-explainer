"""Tool functions for the ReAct agent.

Each tool wraps a kubectl command and returns structured data that
the agent can reason about during its THINK-ACT-OBSERVE loop.
"""

import subprocess
import json
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    """Standard result returned by every tool."""
    tool_name: str
    success: bool
    data: str  # human-readable output for the LLM to consume
    raw: dict | list | str = ""  # structured data for programmatic use


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_kubectl(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    """Run a kubectl command and return the CompletedProcess."""
    cmd = ["kubectl"] + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _json_or_empty(output: str):
    """Parse JSON, returning empty dict on failure."""
    try:
        return json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return {}


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def describe_pod(pod: str, namespace: str = "default") -> ToolResult:
    """Run `kubectl describe pod` and return a summary.

    Extracts the most diagnostically useful fields so the LLM can reason
    about pod-level issues without reading the full describe output.
    """
    result = _run_kubectl(["describe", "pod", pod, "-n", namespace])
    if result.returncode != 0:
        return ToolResult(
            tool_name="describe_pod",
            success=False,
            data=f"Failed to describe pod {namespace}/{pod}: {result.stderr.strip()}",
        )

    # Also grab the JSON for structured access
    json_result = _run_kubectl(["get", "pod", pod, "-n", namespace, "-o", "json"])
    raw = _json_or_empty(json_result.stdout)

    # Build a concise summary from the raw JSON
    parts: list[str] = []
    if raw:
        status = raw.get("status", {})
        spec = raw.get("spec", {})
        phase = status.get("phase", "Unknown")
        parts.append(f"Phase: {phase}")

        # Container statuses
        for cs in status.get("containerStatuses", []):
            cname = cs.get("name", "unknown")
            state = cs.get("state", {})
            ready = cs.get("ready", False)
            restarts = cs.get("restartCount", 0)
            if "waiting" in state:
                reason = state["waiting"].get("reason", "")
                msg = state["waiting"].get("message", "")
                parts.append(f"Container '{cname}': Waiting ({reason}) - {msg}")
            elif "terminated" in state:
                reason = state["terminated"].get("reason", "")
                exit_code = state["terminated"].get("exitCode", "")
                msg = state["terminated"].get("message", "")
                parts.append(f"Container '{cname}': Terminated ({reason}, exit={exit_code}) - {msg}")
            elif "running" in state:
                parts.append(f"Container '{cname}': Running (ready={ready}, restarts={restarts})")

        # Node / IP
        node = spec.get("nodeName", "")
        pod_ip = status.get("podIP", "")
        if node:
            parts.append(f"Node: {node}")
        if pod_ip:
            parts.append(f"Pod IP: {pod_ip}")

        # Volumes
        for vol in spec.get("volumes", []):
            if "configMap" in vol:
                parts.append(f"Volume '{vol['name']}': configMap '{vol['configMap'].get('name', '')}'")
            elif "secret" in vol:
                parts.append(f"Volume '{vol['name']}': secret '{vol['secret'].get('secretName', '')}'")
            elif "persistentVolumeClaim" in vol:
                parts.append(f"Volume '{vol['name']}': PVC '{vol['persistentVolumeClaim'].get('claimName', '')}'")

    # Fall back to raw describe text if JSON parsing failed
    summary = "\n".join(parts) if parts else result.stdout[:3000]

    return ToolResult(
        tool_name="describe_pod",
        success=True,
        data=summary,
        raw=raw or result.stdout[:3000],
    )


def get_logs(pod: str, namespace: str = "default", tail: int = 100) -> ToolResult:
    """Get pod logs (last `tail` lines)."""
    result = _run_kubectl(["logs", pod, "-n", namespace, "--tail", str(tail)])

    if result.returncode != 0:
        # Try previous container logs for crash-looping pods
        prev = _run_kubectl(
            ["logs", pod, "-n", namespace, "--tail", str(tail), "-p"]
        )
        if prev.returncode == 0 and prev.stdout.strip():
            return ToolResult(
                tool_name="get_logs",
                success=True,
                data=f"[Previous container logs]\n{prev.stdout[-3000:]}",
                raw=prev.stdout,
            )
        return ToolResult(
            tool_name="get_logs",
            success=False,
            data=f"Failed to get logs for {namespace}/{pod}: {result.stderr.strip()}",
        )

    logs = result.stdout[-3000:]  # cap for LLM context
    return ToolResult(
        tool_name="get_logs",
        success=True,
        data=logs,
        raw=result.stdout,
    )


def get_events(namespace: str = "default") -> ToolResult:
    """Get warning events in a namespace."""
    result = _run_kubectl([
        "get", "events", "-n", namespace,
        "--field-selector", "type=Warning",
        "-o", "json",
    ])
    if result.returncode != 0:
        return ToolResult(
            tool_name="get_events",
            success=False,
            data=f"Failed to get events for namespace {namespace}: {result.stderr.strip()}",
        )

    data = _json_or_empty(result.stdout)
    items = data.get("items", [])

    lines: list[str] = []
    for item in items[:30]:  # cap for readability
        obj = item.get("involvedObject", {}).get("name", "")
        reason = item.get("reason", "")
        msg = item.get("message", "")
        count = item.get("count", 1)
        ts = item.get("lastTimestamp", "")
        lines.append(f"[{ts}] {obj} - {reason} (x{count}): {msg}")

    summary = "\n".join(lines) if lines else "No warning events found."
    return ToolResult(
        tool_name="get_events",
        success=True,
        data=summary,
        raw=items,
    )


def get_related_resources(pod: str, namespace: str = "default") -> ToolResult:
    """Check ConfigMaps, Secrets, and PVCs referenced by the pod.

    Reports whether each referenced resource actually exists so the agent
    can spot missing-config causes.
    """
    # First get the pod spec
    result = _run_kubectl(["get", "pod", pod, "-n", namespace, "-o", "json"])
    if result.returncode != 0:
        return ToolResult(
            tool_name="get_related_resources",
            success=False,
            data=f"Failed to get pod {namespace}/{pod}: {result.stderr.strip()}",
        )

    raw = _json_or_empty(result.stdout)
    spec = raw.get("spec", {})
    findings: list[str] = []

    # Collect referenced resources from volumes and env
    configmaps: set[str] = set()
    secrets: set[str] = set()
    pvcs: set[str] = set()

    for vol in spec.get("volumes", []):
        if "configMap" in vol:
            name = vol["configMap"].get("name", "")
            if name:
                configmaps.add(name)
        elif "secret" in vol:
            name = vol.get("secret", {}).get("secretName", "")
            if name:
                secrets.add(name)
        elif "persistentVolumeClaim" in vol:
            name = vol.get("persistentVolumeClaim", {}).get("claimName", "")
            if name:
                pvcs.add(name)

    # Also check envFrom and env valueFrom
    for container in spec.get("containers", []) + spec.get("initContainers", []):
        for ef in container.get("envFrom", []):
            if "configMapRef" in ef:
                name = ef["configMapRef"].get("name", "")
                if name:
                    configmaps.add(name)
            if "secretRef" in ef:
                name = ef["secretRef"].get("name", "")
                if name:
                    secrets.add(name)
        for env in container.get("env", []):
            vf = env.get("valueFrom", {})
            if "configMapKeyRef" in vf:
                name = vf["configMapKeyRef"].get("name", "")
                if name:
                    configmaps.add(name)
            if "secretKeyRef" in vf:
                name = vf["secretKeyRef"].get("name", "")
                if name:
                    secrets.add(name)

    # Verify existence
    for cm_name in sorted(configmaps):
        r = _run_kubectl(["get", "configmap", cm_name, "-n", namespace, "-o", "name"])
        if r.returncode == 0:
            findings.append(f"ConfigMap '{cm_name}': EXISTS")
        else:
            findings.append(f"ConfigMap '{cm_name}': MISSING")

    for secret_name in sorted(secrets):
        r = _run_kubectl(["get", "secret", secret_name, "-n", namespace, "-o", "name"])
        if r.returncode == 0:
            findings.append(f"Secret '{secret_name}': EXISTS")
        else:
            findings.append(f"Secret '{secret_name}': MISSING")

    for pvc_name in sorted(pvcs):
        r = _run_kubectl(["get", "pvc", pvc_name, "-n", namespace, "-o", "name"])
        if r.returncode == 0:
            findings.append(f"PVC '{pvc_name}': EXISTS")
        else:
            findings.append(f"PVC '{pvc_name}': MISSING")

    if not findings:
        findings.append("No ConfigMaps, Secrets, or PVCs referenced by this pod.")

    return ToolResult(
        tool_name="get_related_resources",
        success=True,
        data="\n".join(findings),
        raw={"configmaps": list(configmaps), "secrets": list(secrets), "pvcs": list(pvcs)},
    )


def get_deployment_status(deployment: str, namespace: str = "default") -> ToolResult:
    """Check deployment rollout status and replica counts."""
    result = _run_kubectl(["get", "deployment", deployment, "-n", namespace, "-o", "json"])
    if result.returncode != 0:
        return ToolResult(
            tool_name="get_deployment_status",
            success=False,
            data=f"Deployment '{deployment}' not found in namespace {namespace}: {result.stderr.strip()}",
        )

    raw = _json_or_empty(result.stdout)
    status = raw.get("status", {})
    spec = raw.get("spec", {})

    desired = spec.get("replicas", 0)
    ready = status.get("readyReplicas", 0)
    available = status.get("availableReplicas", 0)
    updated = status.get("updatedReplicas", 0)
    unavailable = status.get("unavailableReplicas", 0)

    parts = [
        f"Deployment '{deployment}' in {namespace}:",
        f"  Desired: {desired}, Ready: {ready}, Available: {available}, Updated: {updated}",
    ]
    if unavailable:
        parts.append(f"  Unavailable replicas: {unavailable}")

    # Check for conditions
    for cond in status.get("conditions", []):
        ctype = cond.get("type", "")
        cstatus = cond.get("status", "")
        reason = cond.get("reason", "")
        msg = cond.get("message", "")
        parts.append(f"  Condition {ctype}={cstatus}: {reason} - {msg}")

    # Rollout status
    rollout = _run_kubectl(["rollout", "status", "deployment", deployment, "-n", namespace, "--timeout=5s"])
    if rollout.returncode == 0:
        parts.append(f"  Rollout: {rollout.stdout.strip()}")
    else:
        parts.append(f"  Rollout: {rollout.stderr.strip()}")

    return ToolResult(
        tool_name="get_deployment_status",
        success=True,
        data="\n".join(parts),
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Tool registry for the agent
# ---------------------------------------------------------------------------

AVAILABLE_TOOLS = {
    "describe_pod": describe_pod,
    "get_logs": get_logs,
    "get_events": get_events,
    "get_related_resources": get_related_resources,
    "get_deployment_status": get_deployment_status,
}

TOOL_DESCRIPTIONS = """You have access to the following tools:

1. describe_pod <pod> <namespace>
   - Runs kubectl describe pod and returns a structured summary
   - Use to inspect pod status, container states, volumes, and node assignment

2. get_logs <pod> <namespace> [tail=N]
   - Gets the last N lines of pod logs (default 100)
   - Automatically tries previous container logs if current logs fail
   - Use to find application errors, stack traces, and startup failures

3. get_events <namespace>
   - Gets warning events in the namespace
   - Use to find scheduling failures, image pull errors, volume mount issues

4. get_related_resources <pod> <namespace>
   - Checks if ConfigMaps, Secrets, and PVCs referenced by the pod exist
   - Use to find missing configuration or storage resources

5. get_deployment_status <deployment> <namespace>
   - Checks deployment rollout status and replica counts
   - Use to understand if the parent deployment is healthy
"""
