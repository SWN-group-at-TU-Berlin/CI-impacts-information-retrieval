---
name: remove-unused-code
description: Find unused code in the project, remove the clear cases, then report the changes and suggest a git add and git commit.
disable-model-invocation: true
---

# Remove unused code

Remove code that is certainly unused and list everything doubtful. When in doubt, keep the code.
This often runs unattended: do not ask questions, decide by these rules and mention doubts in the report.

## Steps

Run commands from the project root, exactly in the form shown, one command per call (no `cd`, pipes or `&&`).

Findings to judge (from the weekly pre-check): $ARGUMENTS

**If findings are listed above**, judge only these and skip step 2. Older findings were judged in an earlier run, do not report them again.
**If nothing is listed** (started by hand), do step 2.

1. `git status --short`: files with uncommitted changes belong to the user. Never edit them, list them as skipped.
   Read `.claude/skills/remove-unused-code/never_remove.txt`: never edit the files, classes and functions listed there, including the imports they need.
2. Collect candidates:
   - `.venv/bin/vulture src docs examples run_scripts tests hf_space --exclude "*/.venv/*" --min-confidence 60`
   - `.venv/bin/ruff check --select F401,F811,F841,ARG src docs examples run_scripts`

   `hf_space` and `tests` are scanned only as users of the code. Edit only tracked files in `src`, `docs`, `examples` and `run_scripts`.
3. Search every candidate by name, also as part of a string (e.g. `getattr`, config keys, column names):
   `git grep -n -w --untracked <name> -- src tests docs examples run_scripts hf_space configs README.md`
   Do not search notebooks.
4. Decide with the table below and remove the clear cases with the Edit tool, including their comments and imports that are no longer needed.
5. After removals, run the two commands of step 2 and handle only findings that are new because of your removals. Repeat until there are none.
   Read only the parts of files you need, not whole files.
6. Final checks:
   - `.venv/bin/ruff check <edited files>` and `.venv/bin/ruff format --check <edited files>`
   - `.venv/bin/pytest -q tests`

   If a test fails because of a removal, undo that removal and report it. Problems that existed before are only reported.

| Remove (clear) | Keep, only list (doubtful) |
|---|---|
| Unused imports and local variables whose assignment has no side effect | Pydantic models, fields, validators and settings, e.g. `resolve_path`, `settings_customise_sources` |
| Functions, methods, classes and constants without any reference besides their definition | LangGraph nodes and routers, LLM tools, functions with a decorator other than `staticmethod`, `classmethod`, `property` |
| Code after `return` or `raise`, branches that can never run | Code used only in `tests` |
| | Overridden methods and arguments required by an interface or callback |
| | Names found as a string or used via a wildcard import (`from ... import *`) |
| | Experimental code: everything in `src/database.py`, and code with a comment that it is planned or kept on purpose |

Do not remove dependencies from `pyproject.toml`, do not refactor and do not change behaviour.
Never commit, stage, stash, restore or push. Do not try to get around a denied command, report it.

## Report

The final message is the whole report, in Markdown and simple English:

1. **Result**: one or more lines.
2. **Removed or changed, per file**: name, what it did and why it is unused.
3. **Doubtful cases**: name with file and line, and why it was kept.
4. **Skipped files**: files with uncommitted changes, with the candidates found in them.
5. **Checks**: results of ruff and pytest.
6. **Suggested commit**, in one code block to copy, with the exact files you edited:

```bash
git add src/utils.py
git commit -m "refactor(utils): remove unused functions"
```

Use the type `refactor` and short scopes (`postpr` for postprocess, `src` if many files changed).
If nothing had to be changed, say so and suggest no commit.
