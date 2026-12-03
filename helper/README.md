# Helper bundles

`kilix-llm helper` loads a bundle from here by name (default `llama-3-help-r5b`). See
[docs/helper.md](../docs/helper.md) for the command, how it answers and its
evaluation.

## llama-3-help-r5b

**Built with Meta Llama 3.** Meta Llama 3 wrote some of the questions this
bundle stores and was trained on, so its name begins with `llama-3`. The Meta
Llama 3 Community License is in [LICENSE-Meta-Llama-3.txt](LICENSE-Meta-Llama-3.txt)
and its attribution notice in [NOTICE](NOTICE). Use of the bundle is subject
to that licence and to the
[Meta Llama 3 Acceptable Use Policy](https://llama.meta.com/llama3/use-policy).
The kilix-llm code is MIT licensed.

It was developed and evaluated as help-r5b, and the bytes are identical.

| File | SHA-256 |
|---|---|
| `llama-3-help-r5b/weights.json` | `b9f8f7c0c6f807255381ddd63c1b9c3c90735ad8a0fd4b5872d45c816959b9e9` |
| `llama-3-help-r5b/manifest.json` | `0ecac4e914a162c8fa9ca36246315c1a81f52fd518c13d7ae54efbaa8113c5bd` |

The manifest differs from the build's (`a07c2397…7de`) only in its
`expansions_provenance.generator` text, which no longer names a build host.

Contents of `weights.json`:

- **Passages.** 812 passages from the kilix, pleb and plebian-os READMEs at the
  revisions in [docs/helper.md](../docs/helper.md). They are quoted under each
  project's licence.
- **Lexical indexes.** BM25 statistics over the passages, and over the
  generated questions for each passage.
- **Question encoder.** Trained from random initialisation (no pretrained
  weights) on an NVIDIA RTX 3070: 9,556 question–passage pairs and 1,674
  optimizer steps. The manifest records the training log, arguments and input
  digests.
- **Scope weights.** A linear decline check trained on 14,045 rows: generated
  in-scope questions, plus off-topic and near-miss requests. Product names were
  excluded from the term weights.
- **Generated questions.** The questions stored with each passage, written by
  local models given one README passage per prompt.

Question generators (run locally through Ollama):

| Model | Used for | Licence |
|---|---|---|
| Qwen3.5 9B | in-scope questions, first 37 passages | Apache 2.0 |
| Gemma 3 | in-scope questions for the remaining passages; off-topic and near-miss requests for the scope weights | Gemma Terms of Use; Google claims no rights in outputs |
| Meta Llama 3 8B (Ollama `llama3`, blob `sha256-6a0746a1…`) | everyday-wording questions, also used to train the encoder | Meta Llama 3 Community License |

The independent evaluation's questions were written after the bundle was
frozen and were in no prompt or training set. The training inputs and scripts are kept privately with SHA-256 records. The
bundle can't be rebuilt from this repository alone.
