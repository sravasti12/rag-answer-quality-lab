# Experiment results

Top K = 5. Retrieval scores average 32 answerable questions per run. Answer-quality scores use generated answers only.

| Run | Strategy | Size / overlap | Hit rate | Recall | MRR | Evidence hit | Faithfulness | Relevance | Citations | Coverage | Correct abstention | Judged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | dense | 300 / 50 | 100.0% | 93.8% | 92.7% | 40.6% | 21.9% | 21.9% | 21.9% | 75.0% | 0.0% | 32 |
| B | dense | 500 / 100 | 100.0% | 89.1% | 94.8% | 53.1% | 10.0% | 10.0% | 10.0% | 46.9% | 0.0% | 20 |
| C | hybrid | 500 / 100 | 96.9% | 89.1% | 90.6% | 56.2% | 16.7% | 16.7% | 16.7% | 75.0% | 0.0% | 30 |
