# Release process

Releases of this fork use [semantic versioning](https://semver.org) (`MAJOR.MINOR.PATCH`). There is no fixed calendar. Cut a release when the changes on `company/main` should be tagged.

The version is the three variables at the top of `CMakeLists.txt`:

```cmake
set(GGML_VERSION_MAJOR 0)
set(GGML_VERSION_MINOR 0)
set(GGML_VERSION_PATCH 0)
```

## What moves the version

| Change | Component |
|---|---|
| Breaking change to a public header under `include/` | `MAJOR` |
| Backward-compatible feature, operator, or backend | `MINOR` |
| Bug fix with no API change | `PATCH` |

## Cutting a release

Run the preparation script from a clean, up-to-date `company/main`:

```bash
./scripts/release.sh [major|minor|patch]
```

The script creates `ggml-rc-vX.Y.Z`, bumps `CMakeLists.txt`, and commits that bump. Push the branch and open a pull request into `company/main`.

After that pull request is merged and the `build-cpu` workflow has passed, run the [make-release](../.github/workflows/make-release.yml) workflow on `company/main`. It checks the version, tags `vX.Y.Z`, and opens a GitHub Release. The release notes start from `scripts/make-release-desc.sh`, then follow `scripts/make-release-summary.txt`.

`./scripts/release.sh [major|minor|patch] --dry-run` prints the same plan and does not change the tree.
