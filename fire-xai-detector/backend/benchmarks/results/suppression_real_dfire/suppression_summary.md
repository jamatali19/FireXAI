# Per-Stage Suppression Benchmark on Hard Negatives (W10 / §5.6.2)

- Total negative images: 2011
- Fire confidence gate: 0.3 | Context confidence: 0.3

| Category | N | Raw Voter Triggered | Blocked Stage 1 (Color Guard) | Suppressed Stage 2 (Vote Floor) | Vetoed Stage 3 (Context Veto) | Surviving False Alarms | Final FAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dfire_test_negatives | 2005 | 1185 | 0 | 1015 | 3 | 167 | 0.0833 |
| synthetic_gradient | 1 | 1 | 0 | 0 | 0 | 1 | 1.0000 |
| synthetic_solid | 5 | 4 | 5 | 0 | 0 | 0 | 0.0000 |
| **TOTAL** | **2011** | **1190** | **5** | **1015** | **3** | **168** | **0.0835** |
