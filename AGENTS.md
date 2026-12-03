# Project agent rules

## Refactor directly

Refactor code for the current design. Backward compatibility is required only
when the user explicitly requests it. Update affected callers, tests, and docs
together, and remove superseded code and compatibility shims. Consult Git history
for previous implementations.

## Write code that meets Ruff and ty rules

Write all new and changed code to follow the project's Ruff lint and formatting
rules and pass ty from the first draft.

## Write code comments in English

Write all code comments and docstrings in English; do not write Chinese comments
in code.

## Check every code change

From the repository root, automatically run all three checks after completing a
function or feature and before committing it. Use the project's uv environment.

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

Fix the reported lint, formatting, and type errors, then rerun all three checks
until they pass. Apply Ruff's safe fixes and formatter to the affected files
where appropriate. Preserve existing work. If a failure requires changing
unrelated work, report the blocker before marking the feature complete.

## Commit completed work

Once a function or feature is complete and the checks pass, review the staged
diff and create a local Git commit for that work. Stage only changes that belong
to the completed work, including when a file also contains unrelated edits.
Include the commit hash when reporting completion.
