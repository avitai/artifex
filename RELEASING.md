# Releasing Artifex

Artifex publishes through `.github/workflows/publish.yml` with PyPI trusted
publishing. No commit or tag push creates a release by itself. Release timing and
versioning stay under operator control. The manual `target=github-release` workflow
path creates a GitHub Release for an explicit existing tag with
`softprops/action-gh-release@v3` and `generate_release_notes: true`, then
publishes to PyPI. Publishing an existing GitHub Release also runs the PyPI upload
path.

## Release Checklist

1. Activate the local environment.

   ```bash
   source activate.sh
   ```

2. Bump `version` in `pyproject.toml`. The version is static, so refresh the lock in
   the same commit:

   ```bash
   uv lock
   ```

3. Check the release against the previous one. A break is not a reason to hold a release
   (see Compatibility in `README.md`), but every sibling repository it reaches moves in the
   same release wave, so the list has to exist before the tag does.

   ```bash
   previous=vX.Y.Z   # Name the tag: griffe's default baseline is the latest tag reachable
                     # from HEAD, which is the wrong one on a branch cut before a release.
   uv run griffe check artifex -s src -a "$previous" -f oneline
   ```

   Then run the downstream import check below, which answers what `griffe` cannot: which of
   those breaks a sibling imports.
4. Update `CHANGELOG.md` by moving unreleased entries under the new version and
   date. What step 3 reported belongs there, with the sibling repositories it reaches.
5. Run the release checks.

   ```bash
   uv lock --check
   uv run pre-commit run --all-files
   uv run mkdocs build --strict --clean
   rm -rf dist/
   uv build
   uv run twine check --strict dist/*
   ```

6. Commit the version, lock and changelog updates, push, and read CI at the job level
   for that commit. Every workflow must be green before the tag exists.
7. Run the macOS workflow on the release commit `main` now holds and wait for it to pass. No push
   or pull request runs on macOS, so this is the release's macOS check. A rebase merge gives the
   release commit a new SHA, so `main` is pulled first, and the run watched is the dispatch on
   that commit; `--exit-status` makes a failed run fail the step (`gh run watch` exits 0
   without it).

   ```bash
   git switch main
   git pull --ff-only
   target_sha=$(git rev-parse HEAD)
   gh workflow run macos.yml --ref main
   sleep 15   # the dispatched run takes a few seconds to appear
   run_id=$(gh run list --workflow macos.yml --event workflow_dispatch --branch main \
     --commit "$target_sha" --limit 1 --json databaseId --jq '.[0].databaseId')
   gh run watch "$run_id" --exit-status
   ```

8. Create and push an annotated tag from the exact release commit.

   ```bash
   git tag -a vX.Y.Z -m "artifex X.Y.Z"
   git push origin main vX.Y.Z
   ```

9. In GitHub Actions, manually run `Publish to PyPI` with:

   - `target=github-release`
   - `version_tag=vX.Y.Z`

   The workflow verifies that the tag exists, creates the GitHub Release with
   generated release notes, then publishes to PyPI.

10. Confirm the upload from a throwaway environment.

   ```bash
   uv venv /tmp/artifex-smoke && uv pip install --python /tmp/artifex-smoke avitai-artifex==X.Y.Z
   ```

## Downstream Import Check

Resolve every import the sibling checkouts make against the tree being released. Every
repository beside this one is examined; those whose manifest declares an `avitai-artifex`
dependency have their `artifex` imports collected by parsing their source, and each statement
is then executed. Run it from inside this checkout, or point `ARTIFEX_SIBLINGS` at the
directory holding the sibling repositories.

```bash
uv run python - "${ARTIFEX_SIBLINGS:-$(dirname "$PWD")}" <<'PY'
import ast
import pathlib
import re
import subprocess
import sys
import tomllib

root = pathlib.Path(sys.argv[1])
unresolved = 0
for manifest in sorted(root.glob("*/pyproject.toml")):
    repo = manifest.parent
    if not (repo / ".git").exists():
        continue
    project = tomllib.loads(manifest.read_text(encoding="utf-8")).get("project", {})
    if project.get("name") == "avitai-artifex":
        continue
    required = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        required.extend(group)
    if not any(re.match(r"avitai-artifex\b", spec.strip()) for spec in required):
        continue
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=repo, capture_output=True, text=True, check=True,
    ).stdout.split("\0")
    statements = set()
    for name in filter(None, listed):
        try:
            tree = ast.parse((repo / name).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                if (node.module or "").split(".")[0] == "artifex":
                    bound = ", ".join(alias.name for alias in node.names)
                    statements.add(f"from {node.module} import {bound}")
            elif isinstance(node, ast.Import):
                statements.update(
                    f"import {alias.name}"
                    for alias in node.names
                    if alias.name.split(".")[0] == "artifex"
                )
    print(f"swept {repo.name}: {len(statements)} statements")
    for statement in sorted(statements):
        try:
            exec(statement, {})
        except Exception as error:
            unresolved += 1
            print(f"{repo.name}: {statement}\n    {type(error).__name__}: {error}")
print(f"unresolved: {unresolved}")
sys.exit(1 if unresolved else 0)
PY
```

A repository pinned to an exact older version cannot be reached by this release, so an
unresolved import there is the change its re-pin has to carry. One on an open floor (`>=`)
resolves to the new version, and an unresolved import there is a break the release ships to
anyone installing that repository's published version. Stale checkouts of a repository that
has since been renamed report breaks of their own, so read the list against what is still
maintained.

The source is parsed, not searched line by line, because an import statement can span several
lines inside parentheses. The statements are executed, not matched against module paths,
because a removed name inside a module that still exists is found only by importing it. An
import that resolves does not show that a call still works: a changed signature appears in
the `griffe` list, not here.

The repositories swept are printed whether or not they fail, because a sweep that matched
nothing and a release that breaks nothing both end in `unresolved: 0`. Reject a run whose list
omits a repository known to consume this package.

## Manual Release Recovery

If the manual generated-release workflow is interrupted before creating the
GitHub Release, create the release from the exact tagged commit:

```bash
gh release create vX.Y.Z --target "$target_sha" --generate-notes
```

Publishing that release triggers the same PyPI upload workflow.

## TestPyPI

Use the manual `workflow_dispatch` path in `publish.yml` with
`target=testpypi` when validating the trusted publishing setup before a real
release.

## PyPI Trusted Publishing

PyPI must trust, for the project `avitai-artifex`:

- Owner: `avitai`
- Repository: `artifex`
- Workflow: `publish.yml`
- Environment: `pypi`

If PyPI rejects the publish with `invalid-publisher`, verify the trusted
publisher registration before looking for repository secrets. The expected
publisher identity is:

```text
repo:avitai/artifex:environment:pypi
```

For TestPyPI, the expected environment is `testpypi`.
