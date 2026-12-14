# Phase 4 remediation findings

## Confirmed problems and fixes

- **Abstention depended on model compliance.** Dense search can fill all five slots even for an out-of-domain question. The baseline accepted any nonempty claim whose citation IDs existed. The revised application asks for an explicit evidence decision and renders only verbatim excerpts verified against each cited chunk. A model can still select an irrelevant excerpt or overlook sufficient context.
- **The judge collapsed three criteria into one signal.** The historical judge asked for three booleans in one response. The recorded labels agreed on all 82 judged answers. Inspection found no shared default or key-mapping bug. Separate requests now isolate the rubric and relevant inputs, record short rationales, and make missing judgments visible.
- **A matching document can contain many unrelated passages.** The original records distinguish document IDs, ranked chunk IDs, and groups of chunks containing the labeled evidence. For example, retrieving other HTTP status definitions from RFC 9110 counted as a document hit while missing the definition of 201 Created. Retrieval and ground-truth rules were retained for direct comparison.
- **The historical output limit was hard to diagnose.** The baseline failed to record explicit Ollama length stops. The new budget is 256 tokens and is configurable. Length stops have a distinct reason. The historical run also used a different generator and judge protocol, so the comparison cannot isolate the effect of token budget.

## Reviewed examples

- **A / q33**. The historical answer invented a yen/euro rate. The remediated run recorded insufficient evidence using the same ranked chunks.
- **A / q06**. The remediated answer quoted an actual JSON Patch passage about replacing a member when asked which operation checks equality. Verbatim evidence prevents invented wording and still requires a relevance check.
- **A / q34**. The system attempted an answer about a private OAuth deployment. Public protocol documentation cannot establish the deployment's configuration.
- **B / q06**. The excerpt names the correct JSON Patch operation, `test`. The relevance judge rejected it while the faithfulness and citation judges passed it. The relevance explanation called the correct operation a different operation, a concrete judge error.

## Measured outcomes

- **Retrieval**. All 120 ranked chunk lists and all resolved ground-truth IDs matched the historical records. A and B tied on document hit rate, A led document recall, B led MRR, and C led evidence hit rate. The gap between document and evidence hit rates remains.
- **Abstention and coverage**. A correctly abstained on three of four unanswerable cases. B and C abstained on all four. All three correctly abstained on three of four ambiguous cases, up from zero in the baseline. Answerable coverage was 23/32 for A and 24/32 for B and C. B passed relevance on 21 of 32 answerable questions, compared with 19 each for A and C. Its remaining answerable cases included seven abstentions and one generation service error.
- **Answer quality**. B led estimated faithfulness, relevance, and citation correctness. On 18 of 74 fully judged answers, the independent requests produced mixed labels. The audit shows that their rationales can still be wrong. C/q30 hit the judge's output limit for citation correctness, so C's citation score uses 24 responses. All other judge dimensions use 25 answers per configuration.
- **Generation limits**. No generation response reported an Ollama length stop. Invalid outputs still occurred in all three runs, and B/q29 timed out. The historical records do not establish which outputs hit the 192-token cap. The model and evaluation changes also prevent attributing the quality differences to the larger budget alone.
