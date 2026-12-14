# Experiment observations

## Retrieval and coverage

- With dense retrieval, increasing chunk size from 300 to 500 moved the first relevant document earlier on average and increased passage hit rate from 13/32 to 17/32. Document recall fell from 93.75% to 89.06%. The seven multi-document questions accounted for that decrease.
- At 500 characters, hybrid raised passage hit rate from 17/32 to 18/32. It missed the labeled document on q21. The results included three RFC 7523 passages and no RFC 6749 passage, leaving out the canonical definition of the OAuth error.
- None of the configurations recorded a correct abstention on the eight unanswerable or ambiguous questions. The pipeline's fallback after invalid model output earns no credit for evidence-based abstention.
- A and C answered 24 of 32 answerable questions. B answered 15. The remaining answerable questions ended in output-validation failures. Answer quality is reported on 32, 20, and 30 returned answers respectively, including inappropriate attempts on questions that called for abstention.
- A had the highest judge-estimated faithfulness at 7/32 returned answers. C passed 5/30 and B passed 2/20. More passage hits did not produce higher judge-estimated faithfulness in these runs.

## Manual review

- **A / q01 · The right RFC, the wrong passage.** The top five included RFC 9110, so this was a document hit. None contained the labeled definition of 201 Created. The answer gave 200 and 206 instead. The citations pointed to nearby HTTP status material without supporting either code as the answer. [RFC 9110, section 15.3.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.2)
- **A / q05 · The evidence was present.** The first-ranked passage included the slash escape `~1`. The answer said a forward slash becomes a reference token and omitted the actual escape. This was a generation failure even though the passage was retrieved. [RFC 6901, section 3](https://www.rfc-editor.org/rfc/rfc6901.html#section-3)
- **A and B / q14 · A valid passage still yielded invalid output.** In A, the second-ranked chunk contained the UTF-8 requirement, but response validation failed and the pipeline returned `invalid_model_output`. B answered UTF-8 and cited RFC 8259. The A record preserves the validation outcome without identifying the specific check that failed. [RFC 8259, section 8.1](https://www.rfc-editor.org/rfc/rfc8259.html#section-8.1)
- **A / q33 · Citations did not prevent an unsupported answer.** The model invented a current yen/euro exchange rate and attached all five RFC citations. The passages discuss HTTP, OAuth metadata, JSON, and URI syntax. They supply no live exchange-rate evidence.
- **C / q21 · Related RFCs displaced the labeled source.** Three of the five ranked chunks came from the JWT profile for OAuth, with the others covering PKCE and the device flow. Those RFCs relate to the question, while the reference answer comes from the OAuth token error definition. [RFC 6749, section 5.2](https://www.rfc-editor.org/rfc/rfc6749.html#section-5.2)

## Judge disagreements

- **A / q21.** The judge passed relevance even though the answer only repeated `invalid_grant` without defining it. [RFC 6749, section 5.2](https://www.rfc-editor.org/rfc/rfc6749.html#section-5.2)
- **A / q15.** The judge marked faithfulness false, but retrieved passage S4 directly supports the answer about the Secure cookie attribute. The answer cited S1 through S3 instead. This case separates support anywhere in the context from support in the passages actually cited. [RFC 6265, section 4.1.2.5](https://www.rfc-editor.org/rfc/rfc6265.html#section-4.1.2.5)

The judge returned identical labels for faithfulness, relevance, and citation correctness on all 82 judged answers. The results preserve those labels. The three columns therefore give a single empirical signal for this run, despite measuring separate concepts in the rubric. The manual review covers selected cases and gives no corpus-wide estimate of judge accuracy.

Use the experiment and question IDs to find ranked chunk IDs and judge labels in `details.jsonl`. The matching `chunks-300-50.jsonl` and `chunks-500-100.jsonl` files are generated under `data/processed/evaluation`.
