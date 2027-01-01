"""Mechanical checks for the skill align-docstrings.

usage (from the project root):
    python check_docstrings.py list [files]    # docstrings and type hints to fix
    python check_docstrings.py verify [files]  # only docstrings, comments and type hints changed since HEAD?
"""

import ast
import re
import subprocess
import sys

SCOPE = ("src", "docs", "examples", "run_scripts")
MAX_LINES = 3
SECTIONS = re.compile(r"^\s*(Args|Arguments|Parameters|Returns|Yields|Raises):?\s*$|^\s*:(param|return|type)", re.MULTILINE)
# base classes whose docstrings and annotations are used at runtime (e.g. as JSON schema for the LLM)
RUNTIME_BASES = {"BaseModel", "BaseSettings", "TypedDict", "MessagesState"}
SAFE_DECORATORS = {"staticmethod", "classmethod", "property", "cached_property", "cache", "lru_cache", "setter", "wraps"}
GRAPH_CALLS = {"add_node", "add_conditional_edges", "bind_tools", "from_function"}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def git(*args: str) -> str:
    """Output of a git command"""
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def last_name(node: ast.AST) -> str:
    """Last part of a (dotted, called) name, e.g. functools.lru_cache(1) -> lru_cache"""
    if isinstance(node, ast.Call):
        node = node.func
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def runtime_classes(trees: list[ast.AST]) -> set[str]:
    """Names of all classes which inherit directly or indirectly from RUNTIME_BASES"""
    classes = [n for tree in trees for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    names = set(RUNTIME_BASES)
    while new := {c.name for c in classes if c.name not in names and any(last_name(b) in names for b in c.bases)}:
        names |= new
    return names


def graph_functions(tree: ast.AST) -> set[str]:
    """Names of functions registered as LangGraph node, router or LLM tool"""
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and last_name(n) in GRAPH_CALLS]
    return {last_name(a) for c in calls for a in [*c.args, *(k.value for k in c.keywords)] if not isinstance(a, ast.Call)} - {""}


def definitions(tree: ast.AST, runtime: set[str]) -> list[tuple[str, ast.AST, bool]]:
    """All functions and classes as (qualified name, node, is protected)"""
    registered = graph_functions(tree)
    found = []

    def visit(node: ast.AST, prefix: str, protected: bool) -> None:
        """Collect the definitions below node, members of protected classes are protected too"""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                is_protected = protected or child.name in runtime
            elif isinstance(child, FUNCTIONS):
                decorators = {last_name(d) for d in child.decorator_list}
                is_protected = protected or child.name in registered or bool(decorators - SAFE_DECORATORS)
            else:
                visit(child, prefix, protected)
                continue
            found.append((prefix + child.name, child, is_protected))
            # classes and helpers inside a protected function are judged on their own
            visit(child, f"{prefix}{child.name}.", is_protected and isinstance(child, ast.ClassDef))

    visit(tree, "", False)
    return found


def arguments(func: ast.AST) -> list[ast.arg]:
    """All arguments of a function, including *args and **kwargs"""
    a = func.args
    return [*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg))]


def problems(node: ast.AST) -> list[str]:
    """Deviations of one function or class from the docstring rules"""
    doc = ast.get_docstring(node)
    issues = []
    if isinstance(node, FUNCTIONS):
        missing = [a.arg for a in arguments(node) if a.annotation is None and a.arg not in ("self", "cls")]
        if missing:
            issues.append(f"no type hint: {', '.join(missing)}")
        if node.returns is None:
            issues.append("no return type")
    if doc is None:
        if node.name != "__init__":
            issues.append("no docstring")
        return issues
    # an existing usage block of a class does not count as text
    text = re.split(r"^\s*usage:", doc, flags=re.MULTILINE | re.IGNORECASE)[0].strip()
    # Postprocessor is kept as it is
    if len(text.splitlines()) > MAX_LINES and node.name != "Postprocessor":
        issues.append(f"docstring has {len(text.splitlines())} lines (max {MAX_LINES})")
    if SECTIONS.search(doc):
        issues.append("has Args/Returns sections")
    return issues


def signature(node: ast.AST) -> tuple:
    """Docstring and annotations of a definition, must not change for protected ones"""
    hints = [ast.dump(a.annotation) if a.annotation else None for a in arguments(node)] if isinstance(node, FUNCTIONS) else []
    returns = getattr(node, "returns", None)
    return ast.get_docstring(node, clean=False), hints, ast.dump(returns) if returns else None


def split_logic(source: str) -> tuple[str, set[str]]:
    """Code without docstrings and header type hints, and separately its module-level imports"""
    tree = ast.parse(source)
    imports, body = set(), []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            origin = f"from {'.' * node.level}{node.module or ''} " if isinstance(node, ast.ImportFrom) else ""
            imports |= {f"{origin}import {a.name}" + (f" as {a.asname}" if a.asname else "") for a in node.names}
        else:
            body.append(node)
    for node in ast.walk(tree):
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        if isinstance(node, (*FUNCTIONS, ast.ClassDef)) and [type(n) for n in node.body] == [ast.Pass]:
            node.body = []
        if isinstance(node, FUNCTIONS):
            node.returns = None
            for arg in arguments(node):
                arg.annotation = None
    tree.body = body
    return ast.dump(tree), imports


def verify(path: str, runtime: set[str]) -> list[str]:
    """Reasons why the changes of a file since HEAD are not allowed, new imports are only printed"""
    old, new = git("show", f"HEAD:{path}"), open(path, encoding="utf-8").read()
    (old_logic, old_imports), (new_logic, new_imports) = split_logic(old), split_logic(new)
    errors = []
    if old_logic != new_logic:
        errors.append("code changed, not only docstrings, comments and type hints")
    if removed := old_imports - new_imports:
        errors.append(f"imports removed: {sorted(removed)}")
    if added := new_imports - old_imports:
        print(f"{path}: new imports, for type hints only: {sorted(added)}")
        if any(name.startswith("from __future__") for name in added):
            errors.append("__future__ imports change how pydantic and LangGraph read annotations")
    before = {name: signature(node) for name, node, protected in definitions(ast.parse(old), runtime) if protected}
    after = {name: signature(node) for name, node, _ in definitions(ast.parse(new), runtime)}
    errors += [f"protected docstring or annotation changed: {name}" for name in before if before[name] != after.get(name)]
    return errors


def main() -> int:
    """Run the list or verify command, exit code 1 if verify finds a forbidden change"""
    if len(sys.argv) < 2 or sys.argv[1] not in ("list", "verify"):
        print(__doc__)
        return 2
    command, selected = sys.argv[1], sys.argv[2:]
    tracked = git("ls-files", "--", *(f"{folder}/*.py" for folder in SCOPE)).split()
    changed = set(git("diff", "--name-only", "HEAD").split())
    if unknown := set(selected) - set(tracked):
        print(f"not tracked or out of scope: {sorted(unknown)}")
        return 2
    trees = {path: ast.parse(open(path, encoding="utf-8").read()) for path in tracked}
    runtime = runtime_classes(list(trees.values()))

    if command == "verify":
        files = selected or [path for path in tracked if path in changed]
        failed = False
        for path in files:
            errors = verify(path, runtime)
            failed = failed or bool(errors)
            print(f"{path}: {'FAILED' if errors else 'ok'}", *(f"  - {error}" for error in errors), sep="\n")
        return int(failed)

    total = 0
    for path in selected or tracked:
        rows = [(node.lineno, name, protected, issues) for name, node, protected in definitions(trees[path], runtime) if (issues := problems(node))]
        if not rows:
            continue
        print(f"\n{path}" + ("  [HAS UNCOMMITTED CHANGES]" if path in changed else ""))
        for line, name, protected, issues in rows:
            total += not protected
            print(f"  {line}: {name}: {'; '.join(issues)}" + ("  [PROTECTED, only report]" if protected else ""))
    print(f"\n{total} functions/classes to align")
    return 0


if __name__ == "__main__":
    sys.exit(main())
