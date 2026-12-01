# Small QA benchmark samples

These files use the labeled JSON structure accepted by `fp64-moe benchmark-qa`.

- `triviaqa_sample.json`: 100 English question-answer pairs from the [TriviaQA Verified English split](https://huggingface.co/datasets/ai-safety-institute/trivia_qa_verified), represented in the benchmark's TriviaQA release schema. The source labels this derived dataset Apache-2.0. See the [original TriviaQA page](https://nlp.cs.washington.edu/triviaqa/) for source attribution and rights context. This compact verified subset contains question and answer labels, but no evidence passages.
- `quac_sample.json`: 100 leading article records from the official QuAC v0.2 validation split, wrapped in its expected top-level `data` object. Each article retains the original paragraphs and dialogue turns. The [official QuAC site](https://quac.ai/) distributes QuAC under CC BY-SA 4.0 and describes its academic use context.

Example commands from the project root:

```bash
fp64-moe benchmark-qa triviaqa --data data/samples/triviaqa_sample.json --predictions answers.json
fp64-moe benchmark-qa quac --data data/samples/quac_sample.json --predictions quac-answers.jsonl --limit 5
```

Prediction files must contain answers keyed by question ID for TriviaQA, and the project's documented QuAC prediction JSONL format for QuAC.
