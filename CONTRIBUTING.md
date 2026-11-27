# Contributing

The product focuses on MicroDuck reinforcement-learning teaching and practice. User-facing contributions should help beginners connect a task goal, reward settings, parameter choices and observed results. Keep implementation details in technical documentation and preserve the approved visual design.

Use Python 3.11+ and run `PYTHONPATH=src python3 -m unittest discover -s tests -v`.
Keep the core CPU path dependency-free. Do not call models, GPUs or hardware from automated tests.

Task knowledge must distinguish source-specific observations from general claims. New evidence needs provenance, metric definitions and limitations. A saved notebook output is not a new experiment. Never silently replace an unavailable model, task or provider.

Execution changes must retain immutable cards, explicit user approval, duplicate-launch prevention and process deadlines. Do not add arbitrary shell, file access, approval or credential tools to the model surface. Include CPU fixtures for relevant boundaries.

Before sharing an artifact, exclude local runtime directories, personal prompts, account/quota files, SSH configuration, API credentials, raw trajectories and weights. Use the release allowlist.
