# external/ — upstream resources (not vendored)

This directory is deliberately empty in Git except for this README and (later) pinned manifests. Large third-party repositories are **never** committed to this project's Git history.

## Policy

1. **Manifest first.** Every external resource is recorded in `skills/SOURCES.yaml` or `external/manifests/*.yaml` with: upstream URL, pinned commit, license, purpose, fetch method, and a checksum where feasible.
2. **Sparse and shallow.** Fetch only the files needed (`--depth 1`, `--filter=blob:none`, sparse checkout). No full clones of large repositories.
3. **No execution.** Fetching does not authorize running upstream scripts. Skills are audited before use; installers and hooks are rejected.
4. **Licenses.** Unlicensed repositories are reference-only and must not be copied into this repository. Apache/MIT/BSD sources retain their notices (see `THIRD_PARTY_NOTICES.md`).
5. **Reproducibility.** Record the exact commit SHA observed at audit time; upstream moving is expected between campaigns.

## Layout (when populated)

```
external/
├── README.md
├── manifests/        # pinned fetch descriptors (committed)
└── checkouts/        # gitignored working copies
```

`external/checkouts/` is gitignored. Fetch with the pinned script rather than by hand so the commit is guaranteed.
