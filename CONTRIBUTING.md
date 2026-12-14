# Contributing

Use Python 3.13. From the repository root, run these checks before opening a pull request.

```sh
python3 -m unittest discover -v
python3 -m evals.offline
```

The sample uses one-based chunk IDs. Each required ID represents a separate
piece of evidence. Add a test when changing tokenization, ranking, or scoring.
For an evaluation change, include the old and new scores, the affected question
IDs, and whether the change came from retrieval or from the answer key.

For bugs, include the command, Python version, expected result and a small
synthetic input. Keep keys, private notes and database exports out of issues
and commits. See [security reporting](SECURITY.md) for sensitive reports.
