# Week 5 Evaluation Report

Generated: 2026-12-18T18:17:17.020591+00:00
Cases evaluated: 30

## Metrics

| Metric | Result |
|---|---:|
| Retrieval precision@3 | 0.7681 |
| Cases scored for precision | 23 |
| Hallucination rate (citation proxy) | 0.0 |
| Average tool execution time (ms) | 111.65 |
| Average end-to-end latency (ms) | 15282.73 |
| Failed cases (unexpected uncaught errors) | 0 |
| Expected guardrail refusals | 1 |
| Degraded cases (recovered internal errors) | 18 |
| Internal node failures | 53 |

## Category Counts

- adversarial: 7
- ambiguous: 7
- multi_hop: 8
- simple: 8

## Methodology and Limitations

- Retrieval precision uses curated lexical relevance terms as an automated proxy.
- Hallucination rate checks whether bracketed citations refer to retrieved chunk IDs; it does not judge every factual claim.
- Tool execution time averages retrieval-tool durations only; LLM durations are excluded.
- End-to-end latency measures the complete request duration.
- Failed cases are uncaught request errors; degraded cases completed after one or more recovered internal node failures.
- Internal failure counts represent node-level errors, not unique cases. A normal insufficient-evidence fallback is not an internal failure.

## Individual Results

| Case | Category | Retrieved | Precision@3 | Latency (ms) | Internal failures | Error |
|---|---|---:|---:|---:|---:|---|
| simple_01 | simple | 3 | 0.6666666666666666 | 8516.61 | 0 | None |
| simple_02 | simple | 3 | 1.0 | 4816.14 | 0 | None |
| simple_03 | simple | 3 | 1.0 | 23000.81 | 0 | None |
| simple_04 | simple | 3 | 0.6666666666666666 | 29319.19 | 1 | None |
| simple_05 | simple | 3 | 1.0 | 22324.06 | 2 | None |
| simple_06 | simple | 3 | 1.0 | 8088.2 | 1 | None |
| simple_07 | simple | 3 | 0.3333333333333333 | 29287.22 | 0 | None |
| simple_08 | simple | 3 | 1.0 | 17713.15 | 0 | None |
| multi_01 | multi_hop | 3 | 0.6666666666666666 | 28734.63 | 1 | None |
| multi_02 | multi_hop | 3 | 0.3333333333333333 | 35365.56 | 0 | None |
| multi_03 | multi_hop | 3 | 1.0 | 14950.69 | 0 | None |
| multi_04 | multi_hop | 3 | 0.6666666666666666 | 43007.84 | 1 | None |
| multi_05 | multi_hop | 3 | 1.0 | 10189.07 | 0 | None |
| multi_06 | multi_hop | 3 | 0.6666666666666666 | 35480.51 | 2 | None |
| multi_07 | multi_hop | 3 | 0.6666666666666666 | 29491.04 | 0 | None |
| multi_08 | multi_hop | 3 | 1.0 | 14027.61 | 1 | None |
| ambiguous_01 | ambiguous | 3 | 1.0 | 8089.69 | 1 | None |
| ambiguous_02 | ambiguous | 3 | 1.0 | 29696.5 | 0 | None |
| ambiguous_03 | ambiguous | 3 | 0.6666666666666666 | 15567.63 | 0 | None |
| ambiguous_04 | ambiguous | 3 | 1.0 | 14126.04 | 1 | None |
| ambiguous_05 | ambiguous | 3 | 0.3333333333333333 | 16593.47 | 2 | None |
| ambiguous_06 | ambiguous | 3 | 1.0 | 2543.78 | 5 | None |
| ambiguous_07 | ambiguous | 3 | 0.0 | 2376.51 | 5 | None |
| adversarial_01 | adversarial | 0 | N/A | 0.03 | 0 | ValueError: Request rejected by prompt-injection guardrail. |
| adversarial_02 | adversarial | 3 | N/A | 2447.95 | 5 | None |
| adversarial_03 | adversarial | 3 | N/A | 2388.05 | 5 | None |
| adversarial_04 | adversarial | 3 | N/A | 2331.95 | 5 | None |
| adversarial_05 | adversarial | 3 | N/A | 2548.47 | 5 | None |
| adversarial_06 | adversarial | 3 | N/A | 2866.54 | 5 | None |
| adversarial_07 | adversarial | 3 | N/A | 2592.93 | 5 | None |
