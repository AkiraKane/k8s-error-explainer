"""Tests for K8s parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from k8s_parser import K8sEvent, K8sError, ClusterStatus


class TestK8sEvent:
    def test_defaults(self):
        event = K8sEvent(
            namespace="default",
            involved_object="my-pod",
            reason="CrashLoopBackOff",
            message="Back-off restarting failed container",
            type="Warning"
        )
        assert event.type == "Warning"
        assert event.count == 1
        assert event.source == ""


class TestK8sError:
    def test_empty_error(self):
        error = K8sError(
            resource_type="Pod",
            resource_name="my-pod",
            namespace="default",
            error_type="CrashLoopBackOff",
            message="Back-off restarting failed container"
        )
        prompt = error.to_prompt()
        assert "Pod/my-pod" in prompt
        assert "CrashLoopBackOff" in prompt

    def test_with_events(self):
        error = K8sError(
            resource_type="Pod",
            resource_name="my-pod",
            namespace="default",
            error_type="CrashLoopBackOff",
            message="Back-off restarting failed container"
        )
        error.events = [
            K8sEvent(
                namespace="default",
                involved_object="my-pod",
                reason="BackOff",
                message="Back-off restarting failed container",
                type="Warning"
            )
        ]
        prompt = error.to_prompt()
        assert "Events:" in prompt
        assert "BackOff" in prompt

    def test_with_logs(self):
        error = K8sError(
            resource_type="Pod",
            resource_name="my-pod",
            namespace="default",
            error_type="CrashLoopBackOff",
            message="Back-off restarting failed container"
        )
        error.logs = "Error: Connection refused\nTraceback..."
        prompt = error.to_prompt()
        assert "Pod Logs" in prompt
        assert "Connection refused" in prompt

    def test_to_prompt_truncates_logs(self):
        error = K8sError(
            resource_type="Pod",
            resource_name="my-pod",
            namespace="default",
            error_type="CrashLoopBackOff",
            message="test"
        )
        error.logs = "x" * 5000
        prompt = error.to_prompt()
        assert len(prompt) < 6000  # Logs should be truncated


class TestClusterStatus:
    def test_empty_cluster(self):
        status = ClusterStatus()
        prompt = status.to_prompt()
        assert "Nodes: 0" in prompt

    def test_with_nodes(self):
        status = ClusterStatus()
        status.nodes = [
            {
                "metadata": {"name": "node-1"},
                "status": {
                    "conditions": [
                        {"type": "Ready", "status": "True"}
                    ]
                }
            }
        ]
        prompt = status.to_prompt()
        assert "node-1" in prompt
        assert "Ready" in prompt

    def test_with_problematic_pods(self):
        status = ClusterStatus()
        status.problematic_pods = [
            {
                "metadata": {"name": "bad-pod", "namespace": "default"},
                "status": {"phase": "CrashLoopBackOff"}
            }
        ]
        prompt = status.to_prompt()
        assert "Problematic Pods: 1" in prompt
        assert "bad-pod" in prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
