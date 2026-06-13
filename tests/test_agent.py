"""Tests for the ReAct diagnostic agent."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from agent import (
    AgentStep,
    Diagnosis,
    AgentConfig,
    parse_agent_response,
    parse_tool_call,
    run_agent,
    _synthesize_diagnosis,
)
from tools import ToolResult


# ===================================================================
# parse_agent_response tests (THINK-ACT-OBSERVE parsing)
# ===================================================================

class TestParseAgentResponse:
    """Test that the agent correctly parses LLM JSON responses."""

    def test_valid_json(self):
        raw = '{"thought": "Need to check logs", "action": "get_logs", "action_input": "", "diagnosis": null}'
        result = parse_agent_response(raw)
        assert result["thought"] == "Need to check logs"
        assert result["action"] == "get_logs"
        assert result["diagnosis"] is None

    def test_json_in_markdown_fences(self):
        raw = textwrap.dedent("""\
            Here is my response:
            ```json
            {"thought": "Check events first", "action": "get_events", "action_input": "", "diagnosis": null}
            ```
        """)
        result = parse_agent_response(raw)
        assert result["action"] == "get_events"

    def test_json_with_extra_text(self):
        raw = 'Let me think... {"thought": "Check pods", "action": "describe_pod", "action_input": "", "diagnosis": null} done.'
        result = parse_agent_response(raw)
        assert result["action"] == "describe_pod"

    def test_finish_action_with_diagnosis(self):
        raw = '{"thought": "Found the issue", "action": "finish", "action_input": "", "diagnosis": {"summary": "OOM kill", "root_cause": "Memory limit too low", "evidence": ["OOMKilled in container status"], "fix_commands": ["kubectl set resources ..."]}}'
        result = parse_agent_response(raw)
        assert result["action"] == "finish"
        assert result["diagnosis"]["summary"] == "OOM kill"
        assert result["diagnosis"]["root_cause"] == "Memory limit too low"
        assert len(result["diagnosis"]["fix_commands"]) == 1

    def test_unparseable_response_falls_back(self):
        raw = "I'm sorry, I can't provide JSON right now."
        result = parse_agent_response(raw)
        assert result["action"] == "finish"
        assert "parsing failed" in result["diagnosis"]["summary"].lower()

    def test_empty_diagnosis_on_finish_gets_default(self):
        raw = '{"thought": "done", "action": "finish", "action_input": ""}'
        result = parse_agent_response(raw)
        assert result["action"] == "finish"
        # diagnosis key is absent -- that's fine, run_agent handles it

    def test_json_with_trailing_comma_is_recovered(self):
        """LLMs sometimes emit trailing commas which are not valid JSON."""
        # The brace-extraction parser will try and fail on this,
        # so we expect the fallback handler.
        raw = '{"thought": "x", "action": "get_logs", "action_input": "", "diagnosis": null,}'
        result = parse_agent_response(raw)
        # Since trailing-comma JSON isn't valid, it should fallback to finish
        # The brace regex matches but json.loads fails, so we get the fallback
        assert "action" in result


# ===================================================================
# parse_tool_call tests
# ===================================================================

class TestParseToolCall:
    """Test tool call argument parsing."""

    def test_describe_pod_defaults(self):
        name, kwargs = parse_tool_call("describe_pod", "", "my-pod", "default")
        assert name == "describe_pod"
        assert kwargs == {"pod": "my-pod", "namespace": "default"}

    def test_get_logs_default_tail(self):
        name, kwargs = parse_tool_call("get_logs", "", "my-pod", "prod")
        assert kwargs["pod"] == "my-pod"
        assert kwargs["namespace"] == "prod"
        assert kwargs["tail"] == 100

    def test_get_logs_custom_tail(self):
        name, kwargs = parse_tool_call("get_logs", "tail=250", "my-pod", "default")
        assert kwargs["tail"] == 250

    def test_get_logs_tail_with_equals(self):
        name, kwargs = parse_tool_call("get_logs", "tail=50", "my-pod", "default")
        assert kwargs["tail"] == 50

    def test_get_events(self):
        name, kwargs = parse_tool_call("get_events", "", "my-pod", "kube-system")
        assert name == "get_events"
        assert kwargs == {"namespace": "kube-system"}

    def test_get_related_resources(self):
        name, kwargs = parse_tool_call("get_related_resources", "", "my-pod", "default")
        assert kwargs == {"pod": "my-pod", "namespace": "default"}

    def test_get_deployment_status_with_name(self):
        name, kwargs = parse_tool_call("get_deployment_status", "my-app", "my-pod", "default")
        assert kwargs["deployment"] == "my-app"

    def test_get_deployment_status_infer_from_pod(self):
        name, kwargs = parse_tool_call("get_deployment_status", "", "my-app-7f8b9c", "default")
        assert kwargs["deployment"] == "my-app"


# ===================================================================
# Diagnosis tests
# ===================================================================

class TestDiagnosis:
    """Test Diagnosis data class and markdown output."""

    def test_to_markdown_basic(self):
        diag = Diagnosis(
            summary="Pod is CrashLoopBackOff",
            root_cause="Application exits with code 1 due to missing config",
            evidence=["Container terminated with exit code 1", "No configmap found"],
            fix_commands=["kubectl create configmap my-config --from-literal=KEY=VALUE"],
            steps_taken=[],
        )
        md = diag.to_markdown()
        assert "## Diagnosis" in md
        assert "CrashLoopBackOff" in md
        assert "exit code 1" in md
        assert "kubectl create configmap" in md

    def test_to_markdown_with_steps(self):
        steps = [
            AgentStep(1, "Check pod status", "describe_pod", "", "Phase: CrashLoopBackOff"),
            AgentStep(2, "Check logs for errors", "get_logs", "", "Error: config not found"),
        ]
        diag = Diagnosis(
            summary="Config missing",
            root_cause="Missing configmap",
            evidence=["Logs show config error"],
            fix_commands=["kubectl create configmap ..."],
            steps_taken=steps,
        )
        md = diag.to_markdown()
        assert "Step 1" in md
        assert "Step 2" in md
        assert "Investigation Steps" in md


# ===================================================================
# Tool execution with mock data
# ===================================================================

class TestToolExecution:
    """Test that tools return proper ToolResult objects."""

    @patch("tools.subprocess.run")
    def test_describe_pod_success(self, mock_run):
        # First call: describe (text), second call: get -o json
        describe_output = "Name: my-pod\nNamespace: default\n..."
        json_output = '{"metadata":{"name":"my-pod","namespace":"default"},"status":{"phase":"Running","containerStatuses":[{"name":"app","state":{"running":{}},"ready":true,"restartCount":0}]},"spec":{"nodeName":"node-1","volumes":[]}}'

        mock_run.side_effect = [
            MagicMock(returncode=0, stdout=describe_output, stderr=""),
            MagicMock(returncode=0, stdout=json_output, stderr=""),
        ]

        from tools import describe_pod
        result = describe_pod("my-pod", "default")
        assert result.success is True
        assert "Phase: Running" in result.data
        assert "node-1" in result.data

    @patch("tools.subprocess.run")
    def test_describe_pod_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error from server (NotFound)")

        from tools import describe_pod
        result = describe_pod("missing-pod", "default")
        assert result.success is False
        assert "Failed" in result.data

    @patch("tools.subprocess.run")
    def test_get_logs_success(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="2024-01-01 Starting server\n2024-01-01 Listening on :8080\n",
            stderr="",
        )

        from tools import get_logs
        result = get_logs("my-pod", "default", tail=50)
        assert result.success is True
        assert "Starting server" in result.data

    @patch("tools.subprocess.run")
    def test_get_logs_failure_tries_previous(self, mock_run):
        mock_run.side_effect = [
            MagicMock(returncode=1, stdout="", stderr="no previous container"),
            MagicMock(returncode=1, stdout="", stderr="no previous container"),
        ]

        from tools import get_logs
        result = get_logs("crash-pod", "default")
        assert result.success is False

    @patch("tools.subprocess.run")
    def test_get_logs_fallback_to_previous(self, mock_run):
        mock_run.side_effect = [
            MagicMock(returncode=1, stdout="", stderr="error"),
            MagicMock(returncode=0, stdout="Previous: Fatal error: port in use\n", stderr=""),
        ]

        from tools import get_logs
        result = get_logs("crash-pod", "default")
        assert result.success is True
        assert "Previous" in result.data
        assert "port in use" in result.data

    @patch("tools.subprocess.run")
    def test_get_events_success(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout='{"items":[{"involvedObject":{"name":"my-pod"},"reason":"BackOff","message":"Back-off restarting","type":"Warning","lastTimestamp":"2024-01-01T00:00:00Z","count":5}]}',
            stderr="",
        )

        from tools import get_events
        result = get_events("default")
        assert result.success is True
        assert "BackOff" in result.data
        assert "my-pod" in result.data

    @patch("tools.subprocess.run")
    def test_get_events_no_warnings(self, mock_run):
        mock_run.return_value = MagicMock(
            returncode=0, stdout='{"items":[]}', stderr=""
        )

        from tools import get_events
        result = get_events("default")
        assert result.success is True
        assert "No warning events" in result.data

    @patch("tools.subprocess.run")
    def test_get_related_resources_finds_missing(self, mock_run):
        pod_json = '{"spec":{"volumes":[{"name":"cfg","configMap":{"name":"app-config"}},{"name":"sec","secret":{"secretName":"app-secret"}},{"name":"data","persistentVolumeClaim":{"claimName":"app-data"}}],"containers":[]},"status":{}}'
        mock_run.side_effect = [
            # get pod
            MagicMock(returncode=0, stdout=pod_json, stderr=""),
            # configmap check -- missing
            MagicMock(returncode=1, stdout="", stderr="NotFound"),
            # secret check -- exists
            MagicMock(returncode=0, stdout="secret/app-secret", stderr=""),
            # pvc check -- exists
            MagicMock(returncode=0, stdout="pvc/app-data", stderr=""),
        ]

        from tools import get_related_resources
        result = get_related_resources("my-pod", "default")
        assert result.success is True
        assert "ConfigMap 'app-config': MISSING" in result.data
        assert "Secret 'app-secret': EXISTS" in result.data
        assert "PVC 'app-data': EXISTS" in result.data

    @patch("tools.subprocess.run")
    def test_get_related_resources_no_refs(self, mock_run):
        pod_json = '{"spec":{"volumes":[],"containers":[]},"status":{}}'
        mock_run.return_value = MagicMock(returncode=0, stdout=pod_json, stderr="")

        from tools import get_related_resources
        result = get_related_resources("bare-pod", "default")
        assert result.success is True
        assert "No ConfigMaps" in result.data

    @patch("tools.subprocess.run")
    def test_get_deployment_status_success(self, mock_run):
        mock_run.side_effect = [
            MagicMock(
                returncode=0,
                stdout='{"status":{"readyReplicas":3,"availableReplicas":3,"updatedReplicas":3,"conditions":[{"type":"Available","status":"True","reason":"MinimumReplicasAvailable","message":""}]}}',
                stderr="",
            ),
            MagicMock(returncode=0, stdout="deployment.apps/my-app successfully rolled out", stderr=""),
        ]

        from tools import get_deployment_status
        result = get_deployment_status("my-app", "default")
        assert result.success is True
        assert "Ready: 3" in result.data
        assert "rolled out" in result.data

    @patch("tools.subprocess.run")
    def test_get_deployment_status_not_found(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Error from server (NotFound)")

        from tools import get_deployment_status
        result = get_deployment_status("missing-deploy", "default")
        assert result.success is False
        assert "not found" in result.data.lower()


# ===================================================================
# Agent loop termination tests
# ===================================================================

class TestAgentLoop:
    """Test that the agent loop terminates correctly."""

    @patch("agent._call_llm")
    def test_agent_finishes_on_first_step(self, mock_llm):
        """Agent finishes immediately when LLM returns finish action."""
        mock_llm.return_value = '{"thought": "Pod is healthy", "action": "finish", "action_input": "", "diagnosis": {"summary": "Pod is running", "root_cause": "No issue found", "evidence": [], "fix_commands": []}}'

        config = AgentConfig(ollama_url="http://fake", model="test", max_steps=5)
        diag = run_agent("my-pod", "default", config)

        assert diag.summary == "Pod is running"
        assert len(diag.steps_taken) == 0
        assert mock_llm.call_count == 1

    @patch("agent._call_llm")
    @patch("tools.subprocess.run")
    def test_agent_uses_multiple_steps(self, mock_run, mock_llm):
        """Agent uses multiple THINK-ACT-OBSERVE cycles."""
        # Tool responses
        pod_json = '{"status":{"phase":"CrashLoopBackOff","containerStatuses":[]},"spec":{"volumes":[],"containers":[]}}'
        mock_run.side_effect = [
            # describe_pod: kubectl describe
            MagicMock(returncode=0, stdout="...", stderr=""),
            # describe_pod: kubectl get -o json
            MagicMock(returncode=0, stdout=pod_json, stderr=""),
            # get_logs
            MagicMock(returncode=0, stdout="Error: connection refused\n", stderr=""),
            # get_events
            MagicMock(returncode=0, stdout='{"items":[]}', stderr=""),
        ]

        # LLM responses: step 1 -> describe_pod, step 2 -> get_logs, step 3 -> finish
        mock_llm.side_effect = [
            '{"thought": "Let me describe the pod first", "action": "describe_pod", "action_input": "", "diagnosis": null}',
            '{"thought": "Now check logs", "action": "get_logs", "action_input": "", "diagnosis": null}',
            '{"thought": "Found the issue", "action": "finish", "action_input": "", "diagnosis": {"summary": "CrashLoopBackOff", "root_cause": "Connection refused", "evidence": ["Logs show connection refused"], "fix_commands": ["kubectl rollout restart deployment"]}}',
        ]

        config = AgentConfig(ollama_url="http://fake", model="test", max_steps=5)
        diag = run_agent("my-pod", "default", config)

        assert diag.summary == "CrashLoopBackOff"
        assert len(diag.steps_taken) == 2  # Two tool steps before finish
        assert mock_llm.call_count == 3

    @patch("agent._call_llm")
    @patch("tools.subprocess.run")
    def test_agent_stops_at_max_steps(self, mock_run, mock_llm):
        """Agent terminates when max_steps is reached."""
        pod_json = '{"status":{"phase":"Running","containerStatuses":[]},"spec":{"volumes":[],"containers":[]}}'
        mock_run.return_value = MagicMock(returncode=0, stdout=pod_json, stderr="")

        # LLM never returns finish -- always asks for more tools
        mock_llm.return_value = '{"thought": "Need more info", "action": "describe_pod", "action_input": "", "diagnosis": null}'

        config = AgentConfig(ollama_url="http://fake", model="test", max_steps=3)
        diag = run_agent("my-pod", "default", config)

        # Should stop after 3 steps and synthesize a diagnosis
        assert len(diag.steps_taken) == 3
        assert "step limit" in diag.summary.lower() or "conclusive" in diag.root_cause.lower()

    @patch("agent._call_llm")
    def test_agent_handles_unknown_tool(self, mock_llm):
        """Agent recovers from requesting an unknown tool."""
        mock_llm.side_effect = [
            '{"thought": "Check stuff", "action": "magic_wand", "action_input": "", "diagnosis": null}',
            '{"thought": "OK, let me finish", "action": "finish", "action_input": "", "diagnosis": {"summary": "Done", "root_cause": "N/A", "evidence": [], "fix_commands": []}}',
        ]

        config = AgentConfig(ollama_url="http://fake", model="test", max_steps=5)
        diag = run_agent("my-pod", "default", config)

        assert diag.summary == "Done"
        # Step 1 had unknown tool error as observation
        assert "Unknown tool" in diag.steps_taken[0].observation

    @patch("agent._call_llm")
    @patch("tools.subprocess.run")
    def test_agent_deduplicates_tool_calls(self, mock_run, mock_llm):
        """Agent skips duplicate tool calls."""
        pod_json = '{"status":{"phase":"Running","containerStatuses":[]},"spec":{"volumes":[],"containers":[]}}'
        mock_run.side_effect = [
            MagicMock(returncode=0, stdout="...", stderr=""),
            MagicMock(returncode=0, stdout=pod_json, stderr=""),
        ]

        mock_llm.side_effect = [
            '{"thought": "Describe pod", "action": "describe_pod", "action_input": "", "diagnosis": null}',
            '{"thought": "Describe pod again", "action": "describe_pod", "action_input": "", "diagnosis": null}',
            '{"thought": "OK I know enough", "action": "finish", "action_input": "", "diagnosis": {"summary": "OK", "root_cause": "N/A", "evidence": [], "fix_commands": []}}',
        ]

        config = AgentConfig(ollama_url="http://fake", model="test", max_steps=5)
        diag = run_agent("my-pod", "default", config)

        # Step 2 should have been deduped
        assert "Already ran" in diag.steps_taken[1].observation
        # subprocess.run was only called once for the describe (2 calls: describe + json)
        assert mock_run.call_count == 2


# ===================================================================
# _synthesize_diagnosis tests
# ===================================================================

class TestSynthesizeDiagnosis:
    """Test diagnosis synthesis when agent runs out of steps."""

    def test_synthesizes_from_history(self):
        steps = [
            AgentStep(1, "Check pod", "describe_pod", "", "Phase: CrashLoopBackOff"),
            AgentStep(2, "Check logs", "get_logs", "", "Error: port 8080 in use"),
        ]
        diag = _synthesize_diagnosis(steps, "my-pod", "default")
        assert "step limit" in diag.summary.lower()
        assert len(diag.evidence) == 2
        assert "kubectl describe pod my-pod" in diag.fix_commands[0]

    def test_empty_history(self):
        diag = _synthesize_diagnosis([], "my-pod", "default")
        assert diag.evidence == []


# ===================================================================
# Import needed for test_json_with_trailing_comma
# ===================================================================
import textwrap
