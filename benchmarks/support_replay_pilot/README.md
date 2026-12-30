# Support question replay: a paired, chronological pilot (#83)

This standalone pilot tests a deliberately small, constructed support conversation. It is not production traffic, an end-to-end language-model benchmark, or a comparison with another memory product. The questions paraphrase dated facts in the [public support issue](https://github.com/OakcoderX/solopup-memory/issues/12), its [follow-up](https://github.com/OakcoderX/solopup-memory/issues/12#issuecomment-7996931606), and [package metadata](https://github.com/OakcoderX/solopup-memory/blob/v0.32.0/package.json). Timestamps within each date are synthetic; the historical qualification assertions are as of the observation, not current product claims.

## Design

The 20 questions cover exact repeats, paraphrases, changing release versions, distinctions between an emulator and a physical device, and similarly named release candidates. All lanes share the same past observations, inserted only after each question is scored. The database and clock are reset for each trial. The actual SDK uses lexical SQLite, disabled embeddings, default decision thresholds, and three retrieval hits.

* No memory: one simulated fresh-source call per question, with no context.
* Naive injection: one simulated fresh-source call per question, with the same SDK retriever's top three hits.
* SDK: actual direct REPLAY returns the stored response. RESTORE, VERIFY, and NONE route to a deterministic fresh-source oracle. VERIFY adds an explicit refresh instruction. Oracle answers are correct **by construction**; no model is called.
* Flagged sensitivity: at insertion, the named VOLATILE topic set manually labels eight topic categories thought to change or need source verification. This is an explicit policy assumption based on the workload, not learned classification, a holdout experiment, or the SDK default. The flag is not chosen from future answer strings at query time.

Prompt counts use tiktoken 0.14.0, cl100k_base, counting serialized model-visible text only (no chat framing, tool events, or output tokens). Calls are simulated; actual SDK routing and direct replay responses are measured. The full row-level contexts and outcomes are retained.

## Results

| SDK git revision | Lane | Simulated calls (20 questions) | Input text tokens | Exact current answer | Material wrong direct replays | Correct core, outdated detail |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| both | No memory (oracle) | 20 | 648 | 20* | 0 | 0 |
| both | Naive top-3 (oracle) | 20 | 2,138 | 20* | 0 | 0 |
| 5cdca077 | SDK default | 13 | 620 | 17* | 2 | 1 |
| 5cdca077 | SDK flagged | 18 | 1,064 | 20* | 0 | 0 |
| c4ab4742 | SDK default | 13 | 895 | 17* | 2 | 1 |
| c4ab4742 | SDK flagged | 18 | 1,383 | 20* | 0 | 0 |

*Exactness for routed calls is conditional on the stipulated fresh-source oracle. It is not measured language-model accuracy. The default paths both directly replay 0.30.0 after the release changed to 0.32.0 (question 6), and confuse rc.5 acceptance with final 0.3.0 rejection (question 14). Question 8 is an answer whose core remains right but omits the newer emulator evidence. The manually flagged lane avoids both material replays at the cost of more simulated calls and tokens than no memory. The new revision has more RESTORE/VERIFY routes; it does not remove the two direct replay errors on this workload. Stale same-topic retrieved contexts remain visible: naive 7 in both, SDK default 5 historical and 4 current, flagged 5 historical and 4 current. The earlier default was 28 tokens below no memory; the current default is 247 above it. Both are below naive injection. Do not generalize these small, non-independent counts to real usage, billing, or production accuracy.

## Reproduction

Run in a separate temporary checkout or copy, because the runner writes `result.json` next to itself. Install the SDK from the revision to be evaluated and tiktoken; the original and reruns used Python 3.12.16, tiktoken 0.14.0. The tokenizer requires a one-time public vocabulary download if it is not cached. No model credentials or API calls are needed.

```sh
python -m pip install -e . tiktoken==0.14.0
python benchmarks/support_replay_pilot/run.py
```

For the historical baseline, install the SDK from commit `5cdca0777511ae26ab82bd5302305bc8871968bb` in an isolated environment and run copies of the same runner and workload. For the current baseline, install from `c4ab4742b81ec7e853651c820ce2fd0c4610570e`. Keep the historical results rather than overwriting them when the engine changes. The historical and current JSON are exact captured output from the same workload and runner logic (formatting-only cleanup was independently rerun to match both JSON files byte for byte); each individual route and expected answer is inspectable.

This contribution follows the repository's Apache-2.0 license. It contains only the constructed pilot, runner, results and documentation; no private support records, engine changes, or product source.
