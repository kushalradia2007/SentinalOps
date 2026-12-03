# Pipeline latency (2026-12-03-windows-amd64)

Machine: Windows 10 AMD64, 16 logical CPUs, Python 3.11.9.
Traffic: depth snapshots 10/s plus 20.0 trades/s.

| Measure | n | p50 ms | p95 ms | p99 ms | max ms |
|---|---|---|---|---|---|
| processor: one event (no tick) | 52344 | 0.003 | 0.005 | 0.015 | 11.641 |
| processor: event that closes a tick (features + score) | 1739 | 18.672 | 20.859 | 23.745 | 87.832 |
| live: tick time -> prediction published | 121 | 560.0 | 601.0 | 668.2 | 711.0 |
| live: market event -> its prediction published | 3543 | 1062.0 | 1508.0 | 1560.0 | 1692.0 |

Processor alone: 1621.2 events/s. Whole pipeline (bus, features, outcomes, ledger, alerts): 43.5x real time (1307.3 events/s over 1800 simulated seconds), bus drops 0, worker errors 0.
Live run: 119.9 s, 3543 events, 121 predictions, late events 0, bus drops 0.

Tick -> publish includes the 500 ms lateness allowance by design; event -> prediction adds up to one 1 s cadence of waiting for the event's tick to close.
