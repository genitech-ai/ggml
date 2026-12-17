# Security policy

## Reporting a vulnerability

Report a vulnerability in this fork through a private [security advisory](https://github.com/genitech-ai/ggml/security/advisories/new) on `genitech-ai/ggml`. Do not open a public issue or pull request for an unfixed vulnerability.

This fork does not use the ggml-org disclosure address. A report sent only to `ggml-org/llama.cpp` does not reach the maintainers of this repository.

Include:

- the commit or release you tested
- the affected path
- a proof of concept that the maintainers can run

Please allow 90 days to prepare a fix before public discussion. Maintainers may close a report that has no proof of concept or that repeats a known issue.

## Covered code

Reports are in scope when they affect code this fork ships and builds:

- `include/**`
- `src/**`, including `src/ggml-allspark/**`
- `tests/**` when the test shows a flaw in library code

Out of scope:

- a vulnerability that exists only in an unmodified upstream backend and is already fixed in `ggml-org/ggml` or `ggml-org/llama.cpp`; report that one upstream
- denial of service from a trusted caller allocating unbounded tensors
- the behavior of a model file itself

## Using the library

Callers that load untrusted graphs or tensors should run the process in a sandbox. The library does not try to isolate tenants that share one process.
