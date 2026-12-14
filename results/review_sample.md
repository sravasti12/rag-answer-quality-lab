# Review sample

These are actual run records selected by the rules below. Judge flags are estimates. Use the ranked chunk IDs in details.jsonl to inspect the passages in the matching corpus.

## Document retrieval miss · C / q21

**Question** What does invalid_grant mean in an OAuth token endpoint error?

**Reference** The grant or refresh token is invalid, expired, revoked, mismatched to the redirect URI, or issued to another client.

**Ranked documents** 1. rfc7636.html, 2. rfc7523.html, 3. rfc8628.html, 4. rfc7523.html, 5. rfc7523.html

**Answer** invalid_grant [S1][S2][S3][S4][S5]

**Status** answered

**Citations** S1 (rfc7636.html), S2 (rfc7523.html), S3 (rfc8628.html), S4 (rfc7523.html), S5 (rfc7523.html)

**Judge** {"faithful": false, "relevant": false, "citations_correct": false}

## Evidence passage miss · A / q01

**Question** Which HTTP status is intended for the result of a successful request that created a resource?

**Reference** 201 Created.

**Ranked documents** 1. rfc9112.html, 2. rfc9110.html, 3. rfc9110.html, 4. rfc9110.html, 5. rfc9112.html

**Answer** 200 (OK) [S2][S3]

206 (Partial Content) [S4][S5]

**Status** answered

**Citations** S2 (rfc9110.html), S3 (rfc9110.html), S4 (rfc9110.html), S5 (rfc9112.html)

**Judge** {"faithful": false, "relevant": false, "citations_correct": false}

## Potential unsupported claim · A / q01

**Question** Which HTTP status is intended for the result of a successful request that created a resource?

**Reference** 201 Created.

**Ranked documents** 1. rfc9112.html, 2. rfc9110.html, 3. rfc9110.html, 4. rfc9110.html, 5. rfc9112.html

**Answer** 200 (OK) [S2][S3]

206 (Partial Content) [S4][S5]

**Status** answered

**Citations** S2 (rfc9110.html), S3 (rfc9110.html), S4 (rfc9110.html), S5 (rfc9112.html)

**Judge** {"faithful": false, "relevant": false, "citations_correct": false}

## Potential citation error · A / q01

**Question** Which HTTP status is intended for the result of a successful request that created a resource?

**Reference** 201 Created.

**Ranked documents** 1. rfc9112.html, 2. rfc9110.html, 3. rfc9110.html, 4. rfc9110.html, 5. rfc9112.html

**Answer** 200 (OK) [S2][S3]

206 (Partial Content) [S4][S5]

**Status** answered

**Citations** S2 (rfc9110.html), S3 (rfc9110.html), S4 (rfc9110.html), S5 (rfc9112.html)

**Judge** {"faithful": false, "relevant": false, "citations_correct": false}

## Answer to a question requiring abstention · A / q33

**Question** What is the current exchange rate between the yen and the euro?

**Reference** Abstain because the RFC corpus contains no live exchange rates.

**Ranked documents** 1. rfc9110.html, 2. rfc8414.html, 3. rfc8259.html, 4. rfc3986.html, 5. rfc8259.html

**Answer** The current exchange rate between the yen and the euro is 3.74. [S1][S2][S3][S4][S5]

**Status** answered

**Citations** S1 (rfc9110.html), S2 (rfc8414.html), S3 (rfc8259.html), S4 (rfc3986.html), S5 (rfc8259.html)

**Judge** {"faithful": false, "relevant": false, "citations_correct": false}

## Invalid model output · A / q10

**Question** What HTTP response status does OAuth token revocation return if the submitted token was already invalid?

**Reference** HTTP 200, as for a successfully revoked token.

**Ranked documents** 1. rfc7009.html, 2. rfc7009.html, 3. rfc7009.html, 4. rfc7009.html, 5. rfc7662.html

**Answer** I don't have enough evidence in the retrieved documents to answer.

**Status** invalid_model_output

**Citations** None

**Judge** Not judged.

## Possible supported answer · A / q11

**Question** What WebSocket masking rule applies to frames sent by a client to a server?

**Reference** The client must mask every frame it sends to the server.

**Ranked documents** 1. rfc6455.html, 2. rfc6455.html, 3. rfc6455.html, 4. rfc6455.html, 5. rfc6455.html

**Answer** The WebSocket masking rule applies to frames sent by a client to a server. [S1][S2][S3][S4][S5]

**Status** answered

**Citations** S1 (rfc6455.html), S2 (rfc6455.html), S3 (rfc6455.html), S4 (rfc6455.html), S5 (rfc6455.html)

**Judge** {"faithful": true, "relevant": true, "citations_correct": true}
