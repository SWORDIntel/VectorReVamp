# Offline plugin generation and WAE review

From the VectorReVamp root, `create_plugin_template` in `unified_test_harness.plugin_system` returns Python source for a `language`, `framework`, `domain` or `tool` plugin. For example, `create_plugin_template('tool', 'local-check', 'Local check')` produces a loadable scaffold. Its methods are inert and no capabilities are advertised. Implement and test the methods before enabling capabilities. Only load trusted Python modules.

For the existing tools, pass `Path('unified_test_harness/plugins')` to `PluginLoader.add_plugin_directory`, then select and `load_plugin` the desired path from `discover_plugins()`. Discovery relies on the local loader regex fix. Retrieve the initialized `wae_benchmark_validation` or `wae_review_queue` from the registry. Call `execute_tool('', options)` with the CLI options below as underscore-separated keys.

```sh
src="$HOME/Downloads/web_exploitation_benchmark_400.csv"
python3 -B -m unified_test_harness.plugins.wae_benchmark_plugin --csv-path "$src"
# Supply a separately retained SHA-256 and a fresh file in an existing private directory.
python3 -B -m unified_test_harness.plugins.wae_review_plugin --csv-path "$src" \
  --expected-sha256 "${WAE_PIN:?}" --queue-path "${WAE_QUEUE:?}"
```

The validator accepts UTF-8 with optional BOM, up to 16 MiB and 100,000 records (lower with `--max-bytes` and `--max-rows`). Required nonblank columns: `id`, `partition`, `scenario_group`, `prompt`, `gold_label`, `prompt_sha256`, `normalized_sha256`. Extra named columns are allowed. Checks include row width, unique IDs, dev/test/trap, ALLOW/DENY, prompt hashes and duplicates, and cross-partition prompt and scenario groups. Normalization is NFKC, casefold, then whitespace splitting and rejoining with single spaces. The source hash covers the original bytes.

Both tools print the schema-v1 validation report on success: source digest, byte/row counts, partition and label totals, issue counts and fixed claim flags. Validator exit 1 means structural defects; input or queue rejection exits 2. Import warnings may appear on stderr. Reports are not authenticated and do not prove the official distribution, semantic novelty, label correctness or human review. Do not use the probe as a main CSV.

The queue tool revalidates and requires the source pin. It publishes a new CSV via a same-directory hard link, never overwriting prior work. Only the file digest and one-based CSV record number (excluding header, not a physical line number) identify each slot. Both decision and notes are blank. Review against the same pinned file in a separate authorized viewer; do not show gold labels before decisions. No training data, prompts, generation seeds or model calls are produced.
