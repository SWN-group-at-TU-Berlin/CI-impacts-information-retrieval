---
name: align-docstrings
description: Align the docstrings and header type hints of all functions, methods and classes with the project rules, then report the changes and suggest a git add and git commit.
disable-model-invocation: true
---

# Align docstrings

Bring all docstrings and function headers of the project in line with the rules below. Change nothing else.
This often runs unattended: do not ask questions, decide by these rules and mention doubts in the report.

## Rules

**Functions and methods**
- Docstring text only, no `Args:`, `Returns:` or similar sections.
- 1 line for small functions, up to 3 lines for complex ones.
  Example: `"""Splits multiple cascading impacts in the same record, remove duplicates"""`
- `__init__` needs no docstring, the class docstring covers it.
- Arguments and return values are described by type hints in the header, so every one needs a hint,
  e.g. `def func(df: pd.DataFrame, mode: Literal["a", "b"]) -> pd.Series:`. Use `-> None` if nothing is returned.
  Derive the types from the body and the callers. If a type is unclear, use the most specific type that is certainly correct.

**Classes**
- 1-3 lines of text. Do not add a `usage:` block, keep existing ones.
- Leave the docstring of `Postprocessor` as it is.

**Content**
- A docstring must describe what the code does now. Read the body and correct docstrings that no longer match,
  also when the check script does not list them.
- Keep docstrings that already follow the rules, do not rephrase them for style.
- When shortening, keep important details (units, edge cases, reasons, links) as a `#` comment at the matching line.

**Protected: never change, only report**
- Docstrings and annotations marked `[PROTECTED]` by the script: pydantic models, LLM tools, LangGraph nodes and routers.
  They are used at runtime, e.g. sent to the LLM, so changing them can change the extraction results.
- Do not add `from __future__ import annotations`.

## Steps

Run commands from the project root, exactly in the form shown, one command per call (no `cd`, pipes or `&&`).

Files to check (from the weekly pre-check): $ARGUMENTS

**If files are listed above**, check only these. The others were checked in an earlier run, read them only if you need them to derive a type.
**If nothing is listed** (started by hand), check all files in scope: `src`, `docs`, `examples`, `run_scripts`; not `tests`, notebooks or `hf_space`.

1. `git status --short`: files with uncommitted changes belong to the user. Never edit them, list them as skipped.
2. `.venv/bin/python .claude/skills/align-docstrings/scripts/check_docstrings.py list <files>` (without files: all in scope)
3. Go through the files to check one by one:
   read the file, edit it, then run
   `.venv/bin/python .claude/skills/align-docstrings/scripts/check_docstrings.py verify <file>`.
   If it fails, correct the edit before going on.
4. Final checks, on the files you edited:
   - `.venv/bin/python .claude/skills/align-docstrings/scripts/check_docstrings.py list <files>`
   - `.venv/bin/python .claude/skills/align-docstrings/scripts/check_docstrings.py verify <files>`
   - `.venv/bin/ruff check <files>` and `.venv/bin/ruff format --check <files>`
   - `.venv/bin/pytest -q tests`

   If a test fails because of an edit, undo that edit and report it. Problems that existed before are only reported.

Never commit, stage, stash, restore or push. Do not try to get around a denied command, report it.

## Report

The final message is the whole report, in Markdown and simple English:

1. **Result**: one or more lines.
2. **Changes per file**: function or class, what changed and why. Group similar small changes.
3. **Skipped files**: files with uncommitted changes.
4. **Protected or doubtful**: what the user should look at.
5. **Checks**: results of the check script, ruff and pytest.
6. **Suggested commit**, in one code block to copy, with the exact files you edited:

```bash
git add src/utils.py src/pipeline.py
git commit -m "refactor(utils,pipeline): align docstrings and type hints"
```

Use the type `refactor` and short scopes (`postpr` for postprocess, `src` if many files changed).
If nothing had to be changed, say so and suggest no commit.
