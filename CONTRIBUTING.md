# Contributing

This repository is the GeniTech fork of [ggml](https://github.com/ggml-org/ggml). Pull requests for this fork are opened against [`company/main`](https://github.com/genitech-ai/ggml).

Changes that should become part of upstream ggml can also be proposed to [llama.cpp](https://github.com/ggml-org/llama.cpp). ggml-org reviews the core library there. AllSpark backend work, fork CI, and release-branch changes stay in this repository.

If you use AI tools, read [AGENTS.md](AGENTS.md). You are responsible for every line in the pull request.

# Contributors

The project uses three levels of contribution:

- Contributors open pull requests and have no extra privileges.
- Collaborators have made substantial changes, may own a part of the tree listed in [CODEOWNERS](CODEOWNERS), and review changes in that area.
- Maintainers review and merge pull requests after the code owners have approved.

Maintainers invite collaborators. This file does not define a promotion or retirement process.

# Pull requests

- Search existing pull requests before starting.
- Keep each pull request to one change. Do not mix an AllSpark operator with an unrelated core or CI change.
- A bug fix needs a way to reproduce the failure, and a regression test when the tree already has a test for that area.
- New contributors should keep at most one open pull request.
- Run the relevant tests before publishing:
  - CPU and cross-backend changes: `bash ./ci/run.sh ./tmp/results ./tmp/mnt`
  - AllSpark changes: the device test for that operator under `tests/allspark-tests/`
- A new or changed `ggml` operator needs a case in `tests/test-backend-ops.cpp`. An AllSpark operator also needs its own `tests/allspark-tests/test-allspark-<op>.cpp`.
- Allow maintainers to push fixes to the pull-request branch when that speeds up review.

After the pull request is open, expect requests to change it. If it falls behind `company/main`, rebase it. Add yourself to [CODEOWNERS](CODEOWNERS) only when you will keep reviewing that area.

Maintainers squash-merge. The squashed title follows `<area> : <what changed> (#<pr>)`. Let another maintainer merge your own pull request. Wait for CI before merging.

A pull request can be closed without further review when it duplicates an open one, ignores this guide or [AGENTS.md](AGENTS.md), or does not fit the current design.

# Coding guidelines

- Do not add third-party dependencies, extra headers, or extra files without a reason.
- Keep the change portable across the architectures this tree already builds.
- Prefer straightforward loops. Do not introduce a template where an existing function will do.
- Indent with 4 spaces. Put the opening brace on the same line. Use `void * ptr` and `int & a`.
- Public headers use sized integers such as `int32_t`. `size_t` is appropriate for allocation sizes and byte offsets.
- In new C++ code, omit optional `struct` and `enum` keywords.
- Match the surrounding file. `clang-format` from clang-tools 15 or newer can format the lines you touched.
- Tensors are row-major. Dimension 0 is columns, 1 is rows, 2 is matrices.
- `ggml_mul_mat` is not a conventional matrix product. Read the comment on `ggml_mul_mat` in `include/ggml.h` before changing it.

# Naming

- Use `snake_case` for functions, variables, and types.
- Put the shared prefix first: `number_small`, `number_big`.
- Enum values are uppercase and start with the enum name.
- Names follow `<class>_<method>`. Use `init` and `free` for construction and destruction.
- Use a `_t` suffix for a pointer type that callers should treat as opaque.
- C and C++ filenames are lowercase with dashes. Headers end in `.h`. Sources end in `.c` or `.cpp`.
- Python filenames are lowercase with underscores.

# AllSpark backend

- Implementation lives in `src/ggml-allspark/`.
- Device tests live in `tests/allspark-tests/`, one operator per file.
- Do not add PyTorch registration files, `torch.ops`, or ATen variant tables to this repository.
- In `tests/test-backend-ops.cpp`, do not name a specific backend in comments.

# Documentation

When reading the source is the only way to learn an API, add a short comment to the header. Correct documentation that has drifted from the code.
