"""Parse Kubernetes events and errors into structured data."""

import subprocess
import json
from dataclasses import dataclass, field


@dataclass
class K8sEvent:
    """A single Kubernetes event."""
    namespace: str
    involved_object: str
    reason: str
    message: str
    type: str  # Normal, Warning
    timestamp: str = ""
    count: int = 1
    source: str = ""


@dataclass
class K8sError:
    """A structured Kubernetes error."""
    resource_type: str
    resource_name: str
    namespace: str
    error_type: str  # CrashLoopBackOff, ImagePullBackOff, etc.
    message: str
    events: list[K8sEvent] = field(default_factory=list)
    logs: str = ""

    def to_prompt(self) -> str:
        """Convert to prompt for LLM explanation."""
        parts = [
            f"Resource: {self.resource_type}/{self.resource_name}",
            f"Namespace: {self.namespace}",
            f"Error Type: {self.error_type}",
            f"Message: {self.message}",
            "",
        ]

        if self.events:
            parts.append("Events:")
            for event in self.events[:10]:
                parts.append(f"  [{event.type}] {event.reason}: {event.message}")
                if event.timestamp:
                    parts.append(f"    Time: {event.timestamp}")
            parts.append("")

        if self.logs:
            parts.append("Pod Logs (last 50 lines):")
            parts.append("```")
            parts.append(self.logs[-2000:])  # Truncate for context window
            parts.append("```")

        return "\n".join(parts)


@dataclass
class ClusterStatus:
    """Overall cluster health status."""
    nodes: list[dict] = field(default_factory=list)
    problematic_pods: list[dict] = field(default_factory=list)
    events: list[K8sEvent] = field(default_factory=list)

    def to_prompt(self) -> str:
        """Convert to prompt for LLM analysis."""
        parts = [
            "Cluster Status:",
            "",
        ]

        # Nodes
        parts.append(f"Nodes: {len(self.nodes)}")
        for node in self.nodes:
            name = node.get("metadata", {}).get("name", "unknown")
            status = node.get("status", {}).get("conditions", [])
            ready = any(c.get("type") == "Ready" and c.get("status") == "True"
                       for c in status)
            parts.append(f"  - {name}: {'Ready' if ready else 'Not Ready'}")
        parts.append("")

        # Problematic pods
        if self.problematic_pods:
            parts.append(f"Problematic Pods: {len(self.problematic_pods)}")
            for pod in self.problematic_pods:
                name = pod.get("metadata", {}).get("name", "unknown")
                ns = pod.get("metadata", {}).get("namespace", "default")
                phase = pod.get("status", {}).get("phase", "Unknown")
                parts.append(f"  - {ns}/{name}: {phase}")
            parts.append("")

        # Events
        if self.events:
            parts.append("Recent Warning Events:")
            for event in self.events[:20]:
                parts.append(f"  [{event.type}] {event.namespace}/{event.involved_object}")
                parts.append(f"    {event.reason}: {event.message}")

        return "\n".join(parts)


def get_events(namespace: str = "default", field_selector: str = "") -> list[K8sEvent]:
    """Get Kubernetes events using kubectl."""
    cmd = ["kubectl", "get", "events", "-n", namespace, "-o", "json"]
    if field_selector:
        cmd.extend(["--field-selector", field_selector])

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return []

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []

    events = []
    for item in data.get("items", []):
        event = K8sEvent(
            namespace=item.get("metadata", {}).get("namespace", namespace),
            involved_object=item.get("involvedObject", {}).get("name", ""),
            reason=item.get("reason", ""),
            message=item.get("message", ""),
            type=item.get("type", "Normal"),
            timestamp=item.get("lastTimestamp", ""),
            count=item.get("count", 1),
            source=item.get("source", {}).get("component", ""),
        )
        events.append(event)

    return events


def get_pod_status(pod_name: str, namespace: str = "default") -> dict:
    """Get detailed pod status."""
    cmd = ["kubectl", "get", "pod", pod_name, "-n", namespace, "-o", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        return {}

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}


def get_pod_logs(pod_name: str, namespace: str = "default",
                 container: str = "", lines: int = 50) -> str:
    """Get pod logs."""
    cmd = ["kubectl", "logs", pod_name, "-n", namespace, "--tail", str(lines)]
    if container:
        cmd.extend(["-c", container])

    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else ""


def get_problematic_pods(namespace: str = "default") -> list[dict]:
    """Get pods with issues."""
    cmd = ["kubectl", "get", "pods", "-n", namespace, "-o", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        return []

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []

    problematic = []
    for pod in data.get("items", []):
        phase = pod.get("status", {}).get("phase", "")
        if phase in ("CrashLoopBackOff", "Error", "ImagePullBackOff",
                     "ErrImagePull", "CreateContainerConfigError"):
            problematic.append(pod)
            continue

        # Check container statuses
        for cs in pod.get("status", {}).get("containerStatuses", []):
            state = cs.get("state", {})
            if "waiting" in state:
                reason = state["waiting"].get("reason", "")
                if reason in ("CrashLoopBackOff", "ImagePullBackOff",
                             "ErrImagePull", "CreateContainerConfigError"):
                    problematic.append(pod)
                    break
            if "terminated" in state:
                reason = state["terminated"].get("reason", "")
                if reason == "Error":
                    problematic.append(pod)
                    break

    return problematic


def get_cluster_status() -> ClusterStatus:
    """Get overall cluster status."""
    status = ClusterStatus()

    # Get nodes
    cmd = ["kubectl", "get", "nodes", "-o", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        try:
            data = json.loads(result.stdout)
            status.nodes = data.get("items", [])
        except json.JSONDecodeError:
            pass

    # Get problematic pods across all namespaces
    cmd = ["kubectl", "get", "pods", "--all-namespaces", "-o", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        try:
            data = json.loads(result.stdout)
            for pod in data.get("items", []):
                phase = pod.get("status", {}).get("phase", "")
                if phase not in ("Running", "Succeeded", "Completed"):
                    status.problematic_pods.append(pod)
        except json.JSONDecodeError:
            pass

    # Get warning events
    cmd = ["kubectl", "get", "events", "--all-namespaces",
           "--field-selector", "type=Warning", "-o", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        try:
            data = json.loads(result.stdout)
            for item in data.get("items", [])[:50]:
                event = K8sEvent(
                    namespace=item.get("metadata", {}).get("namespace", ""),
                    involved_object=item.get("involvedObject", {}).get("name", ""),
                    reason=item.get("reason", ""),
                    message=item.get("message", ""),
                    type=item.get("type", "Warning"),
                    timestamp=item.get("lastTimestamp", ""),
                )
                status.events.append(event)
        except json.JSONDecodeError:
            pass

    return status
