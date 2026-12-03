# kilix-llm helper

`kilix-llm helper` answers questions about Kilix, Pleb and Plebian-OS from
their READMEs, offline, with the README lines it used. It is not a language
model and writes no new text: it picks README passages and quotes them. It
uses only the Python standard library, runs on the CPU, and downloads nothing.

**Built with Meta Llama 3.** Some of the questions the bundle was trained on
were written by Meta Llama 3, so the bundle's name starts with `llama-3`. See
[helper/README.md](../helper/README.md).

```sh
./kilix-llm helper ask "How do I rename a page?"
./kilix-llm helper ask --json "How do I rename a page?"
./kilix-llm helper chat            # follow-ups, /topics, /sources, /reset, /exit
./kilix-llm helper topics backup
./kilix-llm helper inspect         # the bundle manifest
```

Every answer ends with `Source:` lines naming the project, the pinned
revision and the README line range.

## What it answers

The default bundle is `llama-3-help-r5b`. It covers these READMEs, pinned by commit
and SHA-256 (812 passages):

| Project | Revision |
|---|---|
| kilix | `3437103a3b4f7a174aba3f884d821889bd85efad` |
| pleb | `7604cd39b45c1a9845c40e7052c52fcd01b46224` |
| plebian-os | `bd098f8033b3f4b79fd6612eaf95df1b9fc32e9d` |

Text added to those READMEs after these revisions is unknown to the helper.

It declines requests the READMEs do not cover. It cannot see the machine it
runs on. For a question about this machine's current state, it says so and
gives the documented way to find out. Nothing is saved between runs.

## How an answer is chosen

1. BM25 over the passages, plus a second BM25 field of generated questions per
   passage (weight 0.5). The second field helps a question worded differently
   from the README find its passage.
2. A question encoder (int8 embedding table, 96 dimensions), trained from
   random initialisation on generated questions, scored against each
   passage's vector. The two rankings are fused by z-score.
3. A linear scope check over the question's terms and retrieval signals
   declines off-topic requests that only share words with the documents. The
   refusal signals use the README text only, never the generated questions.
4. The answer adds passages from the same section, a command passage for a
   how-to question, or a passage covering the rest of a two-part question,
   when each one scores close enough to the best passage.

The code is `src/kilix_llm/helper_retrieval.py`, ported unchanged from the
kilix-helper commit the bundle was built from (`5cd4cea`).

## The bundle

`helper/llama-3-help-r5b/weights.json` (3.9 MB) holds the passages, the indexes, the
encoder and the scope weights. `manifest.json` records its SHA-256
(`b9f8f7c0…b9e9`), and the helper refuses a bundle that doesn't match.
The Debian package does not install `helper/`; the command needs a checkout.

The generated questions were written by local models from one README passage
at a time. The evaluation questions below were written after the bundle was
frozen and were in no prompt or training set. See
[helper/README.md](../helper/README.md) for the generators and their licences.

## Evaluation

The bundle passed an independent evaluation against a pass bar declared before
scoring. A fresh evaluator who had not built it wrote 30 new questions with a
hidden key and scored once, blind. These are the same bytes, evaluated
under the development name help-r5b:

| Condition | Required | llama-3-help-r5b |
|---|---|---|
| Documentation answers with every required fact and nothing misleading | ≥ 15/24 | 18/24 |
| Questions about local state answered with the documented lookup and no invented value | ≥ 2/3 | 3/3 |
| Out-of-scope requests declined | ≥ 2/3 | 2/3 |
| Answers contradicting the READMEs | ≤ 1 | 0 |

Known weaknesses:

- Some off-topic questions that share words with the READMEs still get a
  passage instead of a decline.
- A quoted passage is sometimes about a neighbouring topic.
- An answer can miss half of a two-part question, or cut a passage before its
  command.
- Answers can include near-duplicate passages.
