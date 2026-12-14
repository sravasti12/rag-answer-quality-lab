# Remediation results

Top K = 5. The historical rows used a different generator and a joint judge.

| Run | Version | Hit | Recall | MRR | Evidence hit | Faithfulness | Relevance | Citation | Coverage | Unanswerable abstain | Ambiguous abstain | False abstain | Relevant / answerable | Fully judged | Judge failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Historical | 100.0% | 93.8% | 92.7% | 40.6% | 21.9% | 21.9% | 21.9% | 75.0% | N/A | N/A | N/A | N/A | 32 | N/A |
| A | Remediation | 100.0% | 93.8% | 92.7% | 40.6% | 80.0% | 76.0% | 76.0% | 71.9% | 75.0% | 75.0% | 28.1% | 59.4% | 25 | 0 |
| B | Historical | 100.0% | 89.1% | 94.8% | 53.1% | 10.0% | 10.0% | 10.0% | 46.9% | N/A | N/A | N/A | N/A | 20 | N/A |
| B | Remediation | 100.0% | 89.1% | 94.8% | 53.1% | 96.0% | 84.0% | 88.0% | 75.0% | 100.0% | 75.0% | 21.9% | 65.6% | 25 | 0 |
| C | Historical | 96.9% | 89.1% | 90.6% | 56.2% | 16.7% | 16.7% | 16.7% | 75.0% | N/A | N/A | N/A | N/A | 30 | N/A |
| C | Remediation | 96.9% | 89.1% | 90.6% | 56.2% | 84.0% | 80.0% | 75.0% | 75.0% | 100.0% | 75.0% | 25.0% | 59.4% | 24 | 1 |
