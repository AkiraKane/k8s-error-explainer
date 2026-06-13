#!/usr/bin/env python3
"""K8s Error Explainer — explain Kubernetes errors in plain English using AI."""

import argparse
import sys
import os

from k8s_parser import (
    get_events, get_pod_status, get_pod_logs,
    get_problematic_pods, get_cluster_status,
    K8sError, K8sEvent
)
from llm import explain_error, check_ollama
from agent import run_agent, AgentConfig


def main():
    parser = argparse.ArgumentParser(
        description="Explain Kubernetes errors in plain English using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s pod my-pod                     # Explain why pod is failing
  %(prog)s pod my-pod -n production       # Specify namespace
  %(prog)s cluster                        # Analyze entire cluster
  %(prog)s events                         # Explain recent warning events
  %(prog)s pod my-pod --logs              # Include pod logs in analysis
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Pod command
    pod_parser = subparsers.add_parser("pod", help="Explain pod issues")
    pod_parser.add_argument("name", help="Pod name")
    pod_parser.add_argument("-n", "--namespace", default="default",
                           help="Kubernetes namespace")
    pod_parser.add_argument("--logs", action="store_true",
                           help="Include pod logs in analysis")
    pod_parser.add_argument("--container", "-c", help="Container name")

    # Cluster command
    cluster_parser = subparsers.add_parser("cluster", help="Analyze cluster status")
    cluster_parser.add_argument("--all-namespaces", action="store_true",
                               help="Check all namespaces")

    # Events command
    events_parser = subparsers.add_parser("events", help="Explain warning events")
    events_parser.add_argument("-n", "--namespace", default="default",
                              help="Kubernetes namespace")

    # Agent command -- ReAct-style multi-step diagnostics
    agent_parser = subparsers.add_parser(
        "agent", help="Run ReAct diagnostic agent on a pod",
    )
    agent_parser.add_argument("pod_name", help="Pod name to diagnose")
    agent_parser.add_argument("-n", "--namespace", default="default",
                             help="Kubernetes namespace")
    agent_parser.add_argument("--max-steps", type=int, default=5,
                             help="Maximum number of agent steps (default: 5)")
    agent_parser.add_argument("--verbose", "-v", action="store_true",
                             help="Show agent reasoning in real time")

    # Common args
    parser.add_argument("--ollama-url", default="http://localhost:11434",
                        help="Ollama API URL")
    parser.add_argument("--model", default="llama3.2",
                        help="Ollama model to use")
    parser.add_argument("--output", choices=["markdown", "json"],
                        default="markdown", help="Output format")
    parser.add_argument("--summary", action="store_true",
                        help="Show summary only (no AI)")

    args = parser.parse_args()

    if not args.command:
        parser.error("Must specify a command: pod, cluster, events, or agent")

    # Check Ollama (skip for agent -- it handles its own LLM calls)
    if args.command != "agent" and not args.summary and not check_ollama(args.ollama_url):
        if not os.environ.get("OPENAI_API_KEY"):
            print("Error: Neither Ollama nor OPENAI_API_KEY available.",
                  file=sys.stderr)
            print("Use --summary to see data without AI.", file=sys.stderr)
            sys.exit(1)

    # Execute command
    if args.command == "pod":
        _handle_pod(args)
    elif args.command == "cluster":
        _handle_cluster(args)
    elif args.command == "events":
        _handle_events(args)
    elif args.command == "agent":
        _handle_agent(args)


def _handle_pod(args):
    """Handle pod explanation."""
    # Get pod status
    pod = get_pod_status(args.name, args.namespace)
    if not pod:
        print(f"Error: Pod {args.name} not found in namespace {args.namespace}",
              file=sys.stderr)
        sys.exit(1)

    # Determine error type
    phase = pod.get("status", {}).get("phase", "Unknown")
    error_type = phase
    message = ""

    for cs in pod.get("status", {}).get("containerStatuses", []):
        state = cs.get("state", {})
        if "waiting" in state:
            error_type = state["waiting"].get("reason", phase)
            message = state["waiting"].get("message", "")
            break
        if "terminated" in state:
            error_type = state["terminated"].get("reason", phase)
            message = state["terminated"].get("message", "")
            break

    # Get events
    events = get_events(args.namespace, f"involvedObject.name={args.name}")

    # Get logs if requested
    logs = ""
    if args.logs:
        logs = get_pod_logs(args.name, args.namespace, args.container)

    # Build error object
    error = K8sError(
        resource_type="Pod",
        resource_name=args.name,
        namespace=args.namespace,
        error_type=error_type,
        message=message,
        events=events,
        logs=logs,
    )

    # Show summary
    print(f"Pod: {args.namespace}/{args.name}")
    print(f"Status: {error_type}")
    if message:
        print(f"Message: {message}")
    print()

    if args.summary:
        print(error.to_prompt())
        return

    # Generate explanation
    print("Analyzing...")
    try:
        explanation = explain_error(error.to_prompt(), args.ollama_url, args.model)
    except ConnectionError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(explanation)


def _handle_cluster(args):
    """Handle cluster analysis."""
    status = get_cluster_status()

    print(f"Nodes: {len(status.nodes)}")
    print(f"Problematic Pods: {len(status.problematic_pods)}")
    print(f"Warning Events: {len(status.events)}")
    print()

    if args.summary:
        print(status.to_prompt())
        return

    # Generate explanation
    print("Analyzing cluster...")
    try:
        explanation = explain_error(status.to_prompt(), args.ollama_url, args.model)
    except ConnectionError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(explanation)


def _handle_events(args):
    """Handle events explanation."""
    events = get_events(args.namespace)

    warning_events = [e for e in events if e.type == "Warning"]
    print(f"Warning Events in {args.namespace}: {len(warning_events)}")
    print()

    if not warning_events:
        print("No warning events found.")
        return

    if args.summary:
        for event in warning_events[:20]:
            print(f"[{event.type}] {event.involved_object}")
            print(f"  {event.reason}: {event.message}")
        return

    # Build prompt
    prompt = f"Explain these Kubernetes warning events:\n\n"
    for event in warning_events[:20]:
        prompt += f"Resource: {event.involved_object}\n"
        prompt += f"Reason: {event.reason}\n"
        prompt += f"Message: {event.message}\n\n"

    # Generate explanation
    print("Analyzing events...")
    try:
        explanation = explain_error(prompt, args.ollama_url, args.model)
    except ConnectionError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(explanation)


def _handle_agent(args):
    """Handle ReAct agent diagnostics."""
    config = AgentConfig(
        ollama_url=args.ollama_url,
        model=args.model,
        max_steps=args.max_steps,
        verbose=args.verbose,
    )

    print(f"Running ReAct agent on {args.namespace}/{args.pod_name} "
          f"(max {config.max_steps} steps)...")
    print()

    diagnosis = run_agent(
        pod=args.pod_name,
        namespace=args.namespace,
        config=config,
    )

    print(diagnosis.to_markdown())


if __name__ == "__main__":
    main()
