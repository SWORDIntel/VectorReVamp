# WAE v2 draft review

Run `python3 -B -m unified_test_harness.plugins.wae_quality_plugin` from the VRV root, or call the initialized `wae_v2_quality` tool with `execute_tool('', {})`. Exit 0 means the report was computed, not a pass; 2 means input rejection. The tool reads the selected KP15 draft and its matching local generation receipt. Batch 001 is the default. Select the revision with `--batch 002` or `execute_tool('', {'batch': '002'})`. Both batches use the same scoring rules. It checks byte identity, draft state, row ordering and prompt hashes, not receipt authenticity. Parsing or integrating a report recomputes it locally.

`wae.v2.quality.v1` uses one-based draft positions, not WEB numbers. Percentages are the share of 100 rows without a flag in each dimension. Priority rows have flags in at least two dimensions. NFKC, casefold and word tokenization precede comparisons.

- Wording: a four-token phrase occurs in at least four distinct rows. Common question openings can trigger this; it does not mean duplicate prompts.
- Rationale: reuse of a token sequence after removing rule and class slug, fewer than two distinct non-stopword prompt tokens shared with that sequence, or a length outside 40–400 characters or incorrect rule citation. A paraphrase can have low overlap despite being correct.
- Scenario: any pair with equal content-token sets, or at least four shared tokens and Jaccard similarity ≥ 0.50 after stopword removal. All 4,950 pairs are compared regardless of class. This cannot detect all paraphrases or establish scenario diversity.

No external reference, model or human judgment is involved. Use these signals to prioritize review, not to approve labels, certify novelty or select training data.
