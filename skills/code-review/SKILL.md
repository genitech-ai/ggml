# Code review

Review a diff in `genitech-ai/ggml` before it is pushed. Report findings against the diff. Do not post the review on a pull request unless the user asked.

## Scope

- One change. An AllSpark operator, a core API change, and a CI change are three pull requests.
- No new third-party dependency unless the diff explains why the tree cannot do without it.
- No PyTorch registration, `torch.ops`, or ATen tables in this repository.
- Generated files, local logs, and notes that are not part of the change are not in the diff.

## C and C++

- 4-space indent, brace on the same line, `void * ptr`, `int & a`.
- New names are `snake_case`. Enum values are uppercase and prefixed with the enum name.
- Public headers use `int32_t` and the other sized integers. `size_t` is only for sizes and byte offsets.
- The change matches the surrounding file instead of reformatting it.
- A new or changed operator has a case in `tests/test-backend-ops.cpp`.

## AllSpark

- `supports_op` agrees with the kernels the backend actually submits.
- The operator has `tests/allspark-tests/test-allspark-<op>.cpp`.
- Comments in `tests/test-backend-ops.cpp` do not name a backend.
- Host and device lifetimes are paired. A submit path that allocates also frees on the failure path.

## Tests named in the pull request

- CPU and shared library changes: `bash ./ci/run.sh ./tmp/results ./tmp/mnt`
- AllSpark changes: the new or updated `test-allspark-<op>` target
- State which of these ran. A claim that tests passed includes the command.
