"""Load tests and latency benchmarks (docs/perf/README.md).

- ``python -m sentinalops.loadtest api``: the HTTP API under Locust, step by step (1, 10, 20, 50 users).
- ``python -m sentinalops.loadtest pipeline``: the live pipeline's processing cost, headroom and
  market-event-to-prediction delay.

Both start what they need on a temporary state folder, always stop it, and write a JSON and a
Markdown report under ``docs/perf/``. Install with ``pip install -e .[loadtest]``.
"""
