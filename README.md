# K8s Error Explainer 🚀🤖

A CLI tool that explains Kubernetes errors in plain English using AI (Ollama). Like k8sGPT-lite — helps developers understand and fix K8s issues without being cluster experts.

## What It Does

1. **Gets** pod status, events, and logs from kubectl
2. **Explains** errors in plain English using AI
3. **Suggests** specific kubectl commands to fix issues
4. **Analyzes** entire cluster health

## Quick Start

```bash
# Explain why a pod is failing
python src/main.py pod my-pod

# Include pod logs in analysis
python src/main.py pod my-pod --logs

# Analyze entire cluster
python src/main.py cluster

# Explain recent warning events
python src/main.py events

# Summary only (no AI)
python src/main.py pod my-pod --summary
```

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   kubectl       │────▶│  K8s Parser     │────▶│   LLM Client    │
│   (K8s API)     │     │  (structured)   │     │   (Ollama)      │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                              │                         │
                              ▼                         ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │  K8sError       │────▶│   Explanation   │
                        │  .to_prompt()   │     │   (markdown)    │
                        └─────────────────┘     └─────────────────┘
```

## Example

```bash
$ python src/main.py pod my-app --logs

Pod: default/my-app
Status: CrashLoopBackOff
Message: Back-off restarting failed container

## Error Summary
The pod `my-app` is stuck in a CrashLoopBackOff state, meaning Kubernetes
keeps restarting the container but it keeps crashing.

## Root Cause
Looking at the pod logs, the application is failing to connect to the
database at startup:
```
Error: Connection refused to postgres:5432
```

## Fix Steps

1. Check if the database is running:
   ```bash
   kubectl get pods -l app=postgres
   ```

2. Verify the database service exists:
   ```bash
   kubectl get svc postgres
   ```

3. Check the database credentials:
   ```bash
   kubectl get secret db-credentials -o yaml
   ```

4. Restart the pod after fixing:
   ```bash
   kubectl delete pod my-app
   ```

## Prevention
- Add healthchecks to your deployments
- Use init containers to wait for dependencies
- Set proper resource limits
```

## Features

- **Pod Analysis**: Get detailed error explanations for failing pods
- **Cluster Health**: Analyze entire cluster for issues
- **Event Explanation**: Understand warning events
- **Log Integration**: Include pod logs in analysis
- **Actionable Fixes**: Get specific kubectl commands

## Requirements

- Python 3.11+
- kubectl configured (access to a cluster)
- Ollama running locally (or OPENAI_API_KEY)

## Installation

```bash
git clone https://github.com/AkiraKane/k8s-error-explainer.git
cd k8s-error-explainer
```

## Docker

```bash
docker build -t k8s-error-explainer .
docker run -v ~/.kube:/root/.kube:ro k8s-error-explainer python main.py cluster
```

## Common Errors Explained

| Error | Description |
|-------|-------------|
| CrashLoopBackOff | Container keeps crashing and restarting |
| ImagePullBackOff | Can't pull the container image |
| OOMKilled | Container ran out of memory |
| Pending | Pod can't be scheduled to a node |
| Evicted | Pod was removed from node |

## Interview Talking Points

- **AI-Powered Troubleshooting**: Uses LLMs to explain complex K8s errors
- **Developer Experience**: Makes Kubernetes accessible to non-experts
- **Observability Integration**: Combines events, logs, and status
- **ChatOps Ready**: Can be integrated into Slack bots

## License

MIT
