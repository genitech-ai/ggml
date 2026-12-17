# Instructions for genitech-ai/ggml

These instructions apply to this repository only. They do not apply to `ggml-org/llama.cpp` or `ggml-org/ggml`.

AI-generated code is allowed. The person who opens the pull request is responsible for every line. Follow [CONTRIBUTING.md](CONTRIBUTING.md).

If `AGENTS.local.md` exists at the repository root, read it. It is git-ignored and overrides this file.

## Before changing the tree

- Confirm with the user before `git commit`, `git push`, `gh pr create`, `gh pr comment`, or `gh pr review`.
- In commit messages, use `Assisted-by:`. Do not use `Co-authored-by:` for the model.
- Do not open a pull request against `ggml-org/llama.cpp` or `ggml-org/ggml` as a substitute for a change to this fork.
- Do not open a second pull request when one already changes the same operator or the same bug.
- Read [skills/code-review/SKILL.md](skills/code-review/SKILL.md) before writing code, and run that checklist on the diff before asking to push.
- Keep one logical change per pull request. AllSpark operator work does not include unrelated edits under other `src/ggml-*` backends.

## AllSpark

- Scheduler and `supports_op` live in `src/ggml-allspark/ggml-allspark.cpp`.
- Operator submission lives in `src/ggml-allspark/allspark_ops.*`.
- Layout lives in `src/ggml-allspark/op_tensor.*`.
- Each operator has its own test file, `tests/allspark-tests/test-allspark-<op>.cpp`. Do not fold new operators into `test-allspark-backend.cpp`.
- Do not add `torch.ops`, `allspark_ops.yaml`, or ATen registration files to this repository.

## Writing for this repository

Public text (pull request description, issue, review) follows the sections of [.github/pull_request_template.md](.github/pull_request_template.md). Fill in the AI usage disclosure. End public text with `_Written with <model>_`.

Use ASCII. Prefer `-`, `->`, and `...` over typographic dashes, arrows, and ellipses.

Comments stay at one or two lines and only where the code is not already clear. Do not mention the chat that produced the change.
