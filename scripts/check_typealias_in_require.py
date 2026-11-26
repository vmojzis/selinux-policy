#!/usr/bin/env python3
"""Check for typealias names used inside require blocks.

This is a lint-style checker for the Fedora/RHEL SELinux policy.  It performs
three related checks:

  1. Direct use of an alias in a require block.
     Every ``typealias`` declaration in the policy tree is collected.  Then all
     ``require { ... }`` and ``gen_require(`...')`` blocks in every .te and .if
     file are scanned.  Any identifier that resolves to an alias name is
     reported together with the real type it aliases.

  2. Aliases passed to an interface parameter that is used in a require block.
     Some interfaces/templates refer to their parameters inside require blocks,
     e.g.::

         interface(`foo_read',`
             gen_require(`
                 type $1_t;
             ')
             ...
         ')

     Such a parameter becomes a concrete name at expansion time.  All interface
     call sites are therefore resolved (including parameters that are forwarded
     through several layers of interfaces).  A warning is emitted when the
     substituted required name is an alias, or when the value passed for the
     parameter is itself an alias name.

     Example: if ``$1_t`` is required and an interface is called as
     ``foo_read(bar)``, the resulting ``bar_t`` is looked up in the alias table.

Aliases declared inside templates with parameters (for example
``typealias $1_content_t alias { httpd_$1_content_t ... };``) are materialized
from the actual template call sites before the checks are performed.

Usage:
    python3 check_typealias_in_require.py [POLICY_ROOT]

    POLICY_ROOT may be a policy repository (containing policy/modules) or a
    directory that directly contains .te/.if files.  When omitted, the
    repository is located by walking up from the current directory.

Exit codes:
    0 - no aliases found in require blocks
    1 - at least one finding
    2 - usage or input error
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GENERATED_MARKER = "This is a generated file"

TOKEN_RE = re.compile(r"[A-Za-z0-9_$][A-Za-z0-9_$.]*")

# Keywords that can occur in a require block but are never type names.
REQUIRE_KEYWORDS = {
    "type", "attribute", "attribute_role", "role", "class", "bool", "user",
    "permissive", "and", "or", "not", "true", "false", "gen_require",
    "require", "if", "else", "ifdef", "ifndef",
}

DEFINITION_RE = re.compile(r"\b(interface|template)\s*\(\s*`([^`']+)'\s*,\s*`")
GEN_REQUIRE_RE = re.compile(r"\bgen_require\s*\(\s*`")
GEN_REQUIRE_END_RE = re.compile(r"'\s*\)")
REQUIRE_BRACE_RE = re.compile(r"\brequire\s*\{")
TYPEALIAS_RE = re.compile(r"\btypealias\s+(\S+)\s+alias\s+([^;]+);")
CALL_RE = re.compile(r"(?<![\w$])([a-z][a-z0-9_]*)\s*\(")
PARAM_RE = re.compile(r"\$(\d+)")

MAX_RESOLVED_VALUES = 2000


# ---------------------------------------------------------------------------
# Low-level parsing helpers
# ---------------------------------------------------------------------------

def strip_comments(text: str) -> str:
    """Blank out ``#`` comments while preserving offsets and line numbers.

    ``#`` characters inside double quoted strings are left untouched.
    """
    out: List[str] = []
    i = 0
    length = len(text)
    while i < length:
        char = text[i]
        if char == '"':
            out.append(char)
            i += 1
            while i < length and text[i] != '"':
                out.append(text[i])
                i += 1
            if i < length:
                out.append(text[i])
                i += 1
        elif char == "#":
            end = text.find("\n", i)
            if end == -1:
                out.append(" " * (length - i))
                i = length
            else:
                out.append(" " * (end - i))
                i = end
        else:
            out.append(char)
            i += 1
    return "".join(out)


def find_close_paren(text: str, open_pos: int) -> int:
    """Return the index of the parenthesis matching ``text[open_pos]``."""
    depth = 0
    in_dq = False
    for pos in range(open_pos, len(text)):
        char = text[pos]
        if char == '"':
            in_dq = not in_dq
        elif not in_dq:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return pos
    return len(text) - 1


def find_close_brace(text: str, open_pos: int) -> int:
    """Return the index of the brace matching ``text[open_pos]``."""
    depth = 0
    in_dq = False
    for pos in range(open_pos, len(text)):
        char = text[pos]
        if char == '"':
            in_dq = not in_dq
        elif not in_dq:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return pos
    return len(text) - 1


def line_number(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def find_definitions(text: str) -> List[Tuple[str, str, int, int]]:
    """Return (name, kind, start, end) for interface/template definitions."""
    definitions: List[Tuple[str, str, int, int]] = []
    for match in DEFINITION_RE.finditer(text):
        open_pos = text.find("(", match.start())
        close_pos = find_close_paren(text, open_pos)
        definitions.append((match.group(2), match.group(1), match.start(), close_pos + 1))
    return definitions


def enclosing_definition(
    definitions: Sequence[Tuple[str, str, int, int]], pos: int
) -> Optional[str]:
    """Return the name of the innermost definition containing ``pos``."""
    best: Optional[Tuple[str, str, int, int]] = None
    for definition in definitions:
        start, end = definition[2], definition[3]
        if start <= pos < end:
            if best is None or (end - start) < (best[3] - best[2]):
                best = definition
    return best[0] if best else None


def find_require_blocks(text: str) -> List[Tuple[int, int, int, int]]:
    """Return require blocks as (block_start, block_end, inner_start, inner_end)."""
    blocks: List[Tuple[int, int, int, int]] = []

    for match in GEN_REQUIRE_RE.finditer(text):
        inner_start = match.end()
        end_match = GEN_REQUIRE_END_RE.search(text, inner_start)
        if end_match:
            blocks.append((match.start(), end_match.end(), inner_start, end_match.start()))

    for match in REQUIRE_BRACE_RE.finditer(text):
        open_pos = text.find("{", match.start())
        close_pos = find_close_brace(text, open_pos)
        blocks.append((match.start(), close_pos + 1, open_pos + 1, close_pos))

    return blocks


def block_tokens(text: str, start: int, end: int) -> Iterable[Tuple[str, int]]:
    """Yield (token, line) pairs for a require block."""
    for match in TOKEN_RE.finditer(text[start:end]):
        token = match.group(0)
        if token in REQUIRE_KEYWORDS:
            continue
        yield token, line_number(text, start + match.start())


def split_arguments(text: str, open_pos: int, close_pos: int) -> List[str]:
    """Split the arguments between parentheses on top level commas."""
    segment = text[open_pos + 1:close_pos]
    arguments: List[str] = []
    current: List[str] = []
    depth = 0
    in_dq = False

    for char in segment:
        if char == '"':
            in_dq = not in_dq
            current.append(char)
            continue
        if not in_dq:
            if char in "({":
                depth += 1
            elif char in ")}":
                depth -= 1
            elif char == "," and depth == 0:
                arguments.append("".join(current).strip())
                current = []
                continue
        current.append(char)

    last = "".join(current).strip()
    if last:
        arguments.append(last)
    return arguments


def parameter_references(expression: str) -> List[int]:
    """Return the distinct ``$N`` parameter indexes used in ``expression``."""
    refs: List[int] = []
    for match in PARAM_RE.finditer(expression):
        index = int(match.group(1))
        if index != 0 and index not in refs:
            refs.append(index)
    return refs


def substitute_parameters(expression: str, mapping: Dict[int, str]) -> str:
    """Replace ``$N`` references in ``expression`` using ``mapping``."""
    def repl(match: "re.Match[str]") -> str:
        return mapping.get(int(match.group(1)), match.group(0))

    return PARAM_RE.sub(repl, expression)


# ---------------------------------------------------------------------------
# Policy model
# ---------------------------------------------------------------------------

class Call:
    """A single call of an interface/template."""

    __slots__ = ("caller", "callee", "arguments", "file", "line")

    def __init__(
        self,
        caller: Optional[str],
        callee: str,
        arguments: Sequence[str],
        file: str,
        line: int,
    ) -> None:
        self.caller = caller
        self.callee = callee
        self.arguments = list(arguments)
        self.file = file
        self.line = line

    def describe(self, root: Path) -> str:
        return f"{self.callee}({', '.join(self.arguments)}) at {relative_path(self.file, root)}:{self.line}"


class Alias:
    """A single alias name and where it comes from."""

    __slots__ = ("name", "file", "line", "target", "defined_in", "provenance")

    def __init__(
        self,
        name: str,
        file: str,
        line: int,
        target: str,
        defined_in: Optional[str],
        provenance: Optional[Sequence[Call]] = None,
    ) -> None:
        self.name = name
        self.file = file
        self.line = line
        self.target = target
        self.defined_in = defined_in
        self.provenance = list(provenance or [])


class Policy:
    """Parsed representation of all .te/.if files in a policy tree."""

    def __init__(self, files: Sequence[str], root: Path) -> None:
        self.root = root
        self.files = list(files)
        self.texts: Dict[str, str] = {}
        self.raw_lines: Dict[str, List[str]] = {}
        self.definitions: Dict[str, List[Tuple[str, str, int, int]]] = {}
        self.generated: Dict[str, bool] = {}
        self.interface_names = set()

        for file in self.files:
            raw = Path(file).read_text(errors="ignore")
            self.raw_lines[file] = raw.splitlines()
            self.generated[file] = GENERATED_MARKER in "\n".join(raw.splitlines()[:10])
            text = strip_comments(raw)
            self.texts[file] = text
            definitions = find_definitions(text)
            self.definitions[file] = definitions
            self.interface_names.update(definition[0] for definition in definitions)

        self.calls: List[Call] = self._collect_calls()
        self.calls_by_callee: Dict[str, List[Call]] = defaultdict(list)
        for call in self.calls:
            self.calls_by_callee[call.callee].append(call)

        self._possible_cache: Dict[Tuple[str, int], Dict[str, List[Call]]] = {}
        self._possible_in_progress: set = set()

        self.alias_declarations = self._collect_alias_declarations()
        self.aliases: Dict[str, Alias] = {}
        self.parameterized_alias_declarations: List[
            Tuple[Optional[str], str, List[str], str, int]
        ] = []
        self._index_aliases()
        self._materialize_parameterized_aliases()

    # -- parsing ---------------------------------------------------------

    def _collect_calls(self) -> List[Call]:
        calls: List[Call] = []
        for file in self.files:
            text = self.texts[file]
            definitions = self.definitions[file]
            for match in CALL_RE.finditer(text):
                name = match.group(1)
                if name not in self.interface_names:
                    continue
                open_pos = text.find("(", match.start())
                close_pos = find_close_paren(text, open_pos)
                arguments = split_arguments(text, open_pos, close_pos)
                calls.append(
                    Call(
                        enclosing_definition(definitions, match.start()),
                        name,
                        arguments,
                        file,
                        line_number(text, match.start()),
                    )
                )
        return calls

    def _collect_alias_declarations(
        self,
    ) -> List[Tuple[str, int, Optional[str], str, List[str]]]:
        declarations = []
        for file in self.files:
            text = self.texts[file]
            definitions = self.definitions[file]
            for match in TYPEALIAS_RE.finditer(text):
                target = match.group(1)
                names = match.group(2).strip()
                if names.startswith("{"):
                    names = names.strip("{} ")
                alias_names = [name for name in names.split() if name not in ("{", "}")]
                declarations.append(
                    (
                        file,
                        line_number(text, match.start()),
                        enclosing_definition(definitions, match.start()),
                        target,
                        alias_names,
                    )
                )
        return declarations

    def _index_aliases(self) -> None:
        for file, line, defined_in, target, names in self.alias_declarations:
            parameterized = "$" in target or any("$" in name for name in names)
            if parameterized:
                self.parameterized_alias_declarations.append(
                    (defined_in, target, names, file, line)
                )
                continue
            for name in names:
                self.aliases.setdefault(name, Alias(name, file, line, target, defined_in))

    def _materialize_parameterized_aliases(self) -> None:
        """Add concrete alias names created by parameterized templates."""
        for defined_in, target, names, file, line in self.parameterized_alias_declarations:
            if defined_in is None:
                # A parameterized typealias outside an interface cannot be
                # expanded; skip it.
                continue

            expressions = [target, *names]
            references: List[int] = []
            for expression in expressions:
                for index in parameter_references(expression):
                    if index not in references:
                        references.append(index)

            if not references:
                continue

            option_values: List[List[Tuple[str, List[Call]]]] = []
            for index in references:
                values = self.possible_values(defined_in, index)
                if not values:
                    option_values = []
                    break
                option_values.append(list(values.items()))

            if not option_values:
                continue

            combinations = 0
            for combination in product(*option_values):
                mapping = {
                    index: value
                    for index, (value, _) in zip(references, combination)
                }
                provenance: List[Call] = []
                for _, path in combination:
                    provenance.extend(path)

                concrete_target = substitute_parameters(target, mapping)
                for name in names:
                    concrete = substitute_parameters(name, mapping)
                    if "$" in concrete:
                        continue
                    self.aliases.setdefault(
                        concrete,
                        Alias(
                            concrete,
                            file,
                            line,
                            concrete_target,
                            defined_in,
                            provenance,
                        ),
                    )
                combinations += 1
                if combinations >= MAX_RESOLVED_VALUES:
                    break

    # -- parameter resolution -------------------------------------------

    def possible_values(self, interface: str, index: int) -> Dict[str, List[Call]]:
        """Return possible concrete values for parameter ``index`` of ``interface``.

        Each value maps to a call chain (root call first) explaining how it is
        reached.
        """
        key = (interface, index)
        if key in self._possible_cache:
            return self._possible_cache[key]
        if key in self._possible_in_progress:
            # Break recursion cycles.
            return {}

        self._possible_in_progress.add(key)
        result: Dict[str, List[Call]] = {}
        for call in self.calls_by_callee.get(interface, []):
            if index - 1 >= len(call.arguments):
                continue
            for value, provenance in self._concretize(call.arguments[index - 1], call.caller).items():
                if value not in result:
                    result[value] = provenance + [call]
        self._possible_in_progress.discard(key)
        self._possible_cache[key] = result
        return result

    def _concretize(self, argument: str, caller: Optional[str]) -> Dict[str, List[Call]]:
        """Resolve a call argument to concrete strings.

        ``$N`` references are resolved through the caller interface.
        """
        argument = argument.strip()
        if "$" not in argument:
            return {argument: []}

        references = parameter_references(argument)
        if not references or caller is None:
            return {}

        if len(references) == 1:
            index = references[0]
            values = self.possible_values(caller, index)
            if argument == f"${index}":
                return dict(values)
            return {
                substitute_parameters(argument, {index: value}): path
                for value, path in values.items()
            }

        options: List[List[Tuple[str, List[Call]]]] = []
        for index in references:
            values = self.possible_values(caller, index)
            if not values:
                return {}
            options.append(list(values.items()))

        result: Dict[str, List[Call]] = {}
        count = 0
        for combination in product(*options):
            mapping = {
                index: value
                for index, (value, _) in zip(references, combination)
            }
            provenance: List[Call] = []
            for _, path in combination:
                provenance.extend(path)
            result.setdefault(substitute_parameters(argument, mapping), provenance)
            count += 1
            if count >= MAX_RESOLVED_VALUES:
                break
        return result

    def resolve_required_token(
        self, interface: str, token: str
    ) -> Tuple[Dict[str, List[Call]], bool]:
        """Resolve a ``$N`` token from a require block.

        Returns (mapping of concrete name -> call chain, was_resolvable).
        """
        references = parameter_references(token)
        if not references or interface is None:
            return {}, False

        options: List[List[Tuple[str, List[Call]]]] = []
        for index in references:
            values = self.possible_values(interface, index)
            if not values:
                return {}, False
            options.append(list(values.items()))

        result: Dict[str, List[Call]] = {}
        count = 0
        for combination in product(*options):
            mapping = {
                index: value
                for index, (value, _) in zip(references, combination)
            }
            provenance: List[Call] = []
            for _, path in combination:
                provenance.extend(path)
            result.setdefault(substitute_parameters(token, mapping), provenance)
            count += 1
            if count >= MAX_RESOLVED_VALUES:
                break
        return result, True


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------

class DirectFinding:
    __slots__ = ("file", "line", "interface", "token", "alias", "raw_line")

    def __init__(
        self,
        file: str,
        line: int,
        interface: Optional[str],
        token: str,
        alias: Alias,
        raw_line: str,
    ) -> None:
        self.file = file
        self.line = line
        self.interface = interface
        self.token = token
        self.alias = alias
        self.raw_line = raw_line


class ParameterFinding:
    __slots__ = (
        "file", "line", "interface", "token", "concrete", "alias", "provenance", "kind"
    )

    def __init__(
        self,
        file: str,
        line: int,
        interface: Optional[str],
        token: str,
        concrete: str,
        alias: Alias,
        provenance: Sequence[Call],
        kind: str,
    ) -> None:
        self.file = file
        self.line = line
        self.interface = interface
        self.token = token
        self.concrete = concrete
        self.alias = alias
        self.provenance = list(provenance)
        # "require" - the substituted require name is an alias
        # "argument" - the value passed for the parameter is itself an alias
        self.kind = kind


class UnresolvedFinding:
    __slots__ = ("file", "line", "interface", "token")

    def __init__(
        self, file: str, line: int, interface: Optional[str], token: str
    ) -> None:
        self.file = file
        self.line = line
        self.interface = interface
        self.token = token


def relative_path(file: str, root: Path) -> str:
    try:
        return str(Path(file).resolve().relative_to(root.resolve()))
    except ValueError:
        return file


def check_policy(policy: Policy) -> Tuple[
    List[DirectFinding], List[ParameterFinding], List[UnresolvedFinding]
]:
    direct: List[DirectFinding] = []
    parameter: List[ParameterFinding] = []
    unresolved: List[UnresolvedFinding] = []

    seen_direct = set()
    seen_parameter = set()
    seen_unresolved = set()

    for file in policy.files:
        text = policy.texts[file]
        definitions = policy.definitions[file]
        raw_lines = policy.raw_lines[file]

        for block_start, _, inner_start, inner_end in find_require_blocks(text):
            interface = enclosing_definition(definitions, block_start)

            for token, line in block_tokens(text, inner_start, inner_end):
                alias = policy.aliases.get(token)
                if alias is not None:
                    key = (file, line, token)
                    if key not in seen_direct:
                        seen_direct.add(key)
                        raw_line = raw_lines[line - 1].strip() if line - 1 < len(raw_lines) else token
                        direct.append(
                            DirectFinding(file, line, interface, token, alias, raw_line)
                        )

                if "$" not in token:
                    continue

                resolved, resolvable = policy.resolve_required_token(interface, token)
                if not resolvable:
                    key = (file, line, token)
                    if key not in seen_unresolved:
                        seen_unresolved.add(key)
                        unresolved.append(UnresolvedFinding(file, line, interface, token))
                    continue

                for concrete, provenance in resolved.items():
                    alias = policy.aliases.get(concrete)
                    if alias is None:
                        continue
                    key = (file, line, token, "require", concrete)
                    if key in seen_parameter:
                        continue
                    seen_parameter.add(key)
                    parameter.append(
                        ParameterFinding(
                            file, line, interface, token, concrete, alias, provenance, "require"
                        )
                    )

                # Also flag an alias that is passed as the argument itself, even
                # if concatenation turns it into a different (non-alias) name.
                for index in parameter_references(token):
                    if token.strip() == f"${index}":
                        # Already covered by the "require" check above.
                        continue
                    values = policy.possible_values(interface, index)
                    for value, provenance in values.items():
                        alias = policy.aliases.get(value)
                        if alias is None:
                            continue
                        key = (file, line, token, "argument", value)
                        if key in seen_parameter:
                            continue
                        seen_parameter.add(key)
                        parameter.append(
                            ParameterFinding(
                                file,
                                line,
                                interface,
                                token,
                                value,
                                alias,
                                provenance,
                                "argument",
                            )
                        )

    return direct, parameter, unresolved


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def alias_origin(alias: Alias, root: Path) -> str:
    origin = f"{relative_path(alias.file, root)}:{alias.line}"
    if alias.target != alias.name:
        origin = f"alias of {alias.target} ({origin})"
    return origin


def print_direct_findings(findings: Sequence[DirectFinding], policy: Policy, root: Path) -> None:
    by_file: Dict[str, List[DirectFinding]] = defaultdict(list)
    for finding in findings:
        by_file[finding.file].append(finding)

    for file in sorted(by_file):
        header = relative_path(file, root)
        if policy.generated.get(file):
            header += "  [generated]"
        print(f"\n{header}")
        if policy.generated.get(file):
            print("  (generated file - fix the corresponding .in/.m4 source)")
        for finding in sorted(by_file[file], key=lambda item: (item.line, item.token)):
            location = f"  line {finding.line}"
            context = f" in {finding.interface}()" if finding.interface else ""
            print(f"{location}{context}: requires '{finding.token}'")
            if finding.raw_line:
                print(f"      > {finding.raw_line}")
            print(f"      {alias_origin(finding.alias, root)}")


def print_parameter_findings(findings: Sequence[ParameterFinding], root: Path) -> None:
    for finding in sorted(
        findings,
        key=lambda item: (item.file, item.line, item.token, item.kind, item.concrete),
    ):
        context = f"{finding.interface}()" if finding.interface else "module level"
        print(
            f"\n{relative_path(finding.file, root)}:{finding.line} ({context})"
        )
        if finding.kind == "require":
            print(
                f"  require token '{finding.token}' becomes '{finding.concrete}', "
                f"which is an alias of {finding.alias.target}"
            )
        else:
            print(
                f"  parameter of require token '{finding.token}' is passed "
                f"'{finding.concrete}', which is an alias of {finding.alias.target}"
            )
        for call in finding.provenance:
            print(f"    via {call.describe(root)}")


def print_unresolved_findings(
    findings: Sequence[UnresolvedFinding], policy: Policy, root: Path
) -> None:
    for finding in sorted(findings, key=lambda item: (item.file, item.line, item.token)):
        interface = finding.interface or "<top level>"
        reason = ""
        if finding.interface and not policy.calls_by_callee.get(finding.interface):
            reason = " (interface is never called)"
        print(
            f"  {relative_path(finding.file, root)}:{finding.line} "
            f"{interface}() token '{finding.token}'{reason}"
        )


def find_policy_root(start: Path) -> Optional[Path]:
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "policy" / "modules").is_dir():
            return candidate
        if any(candidate.glob("*.te")) or any(candidate.glob("*.if")):
            return candidate
    return None


def collect_files(root: Path, exclude_generated: bool) -> List[str]:
    search_root = root / "policy" if (root / "policy").is_dir() else root
    files = sorted(
        str(path)
        for path in search_root.rglob("*")
        if path.is_file()
        and path.suffix in (".te", ".if")
        and not path.name.endswith((".te.orig", ".if.orig", ".te.in", ".if.in"))
    )
    if exclude_generated:
        kept = []
        for file in files:
            head = "\n".join(Path(file).read_text(errors="ignore").splitlines()[:10])
            if GENERATED_MARKER not in head:
                kept.append(file)
        files = kept
    return files


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report typealias names used in SELinux require blocks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "root",
        nargs="?",
        help="Policy repository root (or a directory with .te/.if files)",
    )
    parser.add_argument(
        "--exclude-generated",
        action="store_true",
        help="Skip files marked as generated (e.g. corenetwork.te/.if)",
    )
    parser.add_argument(
        "--list-aliases",
        action="store_true",
        help="Print every detected alias name before running the checks",
    )
    args = parser.parse_args(argv)

    if args.root:
        root = Path(args.root)
        if not root.is_dir():
            print(f"error: {root} is not a directory", file=sys.stderr)
            return 2
    else:
        root = find_policy_root(Path.cwd())
        if root is None:
            print(
                "error: could not locate a policy tree; pass the repository root",
                file=sys.stderr,
            )
            return 2

    files = collect_files(root, args.exclude_generated)
    if not files:
        print(f"error: no .te/.if files found under {root}", file=sys.stderr)
        return 2

    policy = Policy(files, root)
    direct, parameter, unresolved = check_policy(policy)

    literal_names = {
        name
        for _, _, _, target, names in policy.alias_declarations
        if "$" not in target and not any("$" in alias_name for alias_name in names)
        for name in names
    }
    materialized_names = len(policy.aliases) - len(literal_names)

    print("=" * 78)
    print("SELinux typealias-in-require check")
    print("=" * 78)
    print(f"Repository: {root}")
    print(f"Scanned:    {len(files)} file(s)")
    print(f"Interfaces: {len(policy.interface_names)}")
    print(
        f"Aliases:    {len(literal_names)} literal name(s), "
        f"{len(policy.parameterized_alias_declarations)} parameterized declaration(s), "
        f"{materialized_names} materialized name(s)"
    )
    if not args.exclude_generated:
        generated = sum(1 for value in policy.generated.values() if value)
        if generated:
            print(f"Generated:  {generated} file(s) included (use --exclude-generated to skip)")

    if args.list_aliases:
        print()
        print("-" * 78)
        print(f"Detected alias names: {len(policy.aliases)}")
        print("-" * 78)
        for name in sorted(policy.aliases):
            alias = policy.aliases[name]
            location = f"{relative_path(alias.file, root)}:{alias.line}"
            context = f" [{alias.defined_in}]" if alias.defined_in else ""
            print(f"  {name} -> {alias.target} ({location}){context}")

    print()
    print("-" * 78)
    print(f"[1] Aliases used directly in require blocks: {len(direct)}")
    print("-" * 78)
    if direct:
        print_direct_findings(direct, policy, root)
    else:
        print("\n  none")

    print()
    print("-" * 78)
    print(f"[2] Aliases reached through interface parameters in require blocks: {len(parameter)}")
    print("-" * 78)
    if parameter:
        print_parameter_findings(parameter, root)
    else:
        print("\n  none")

    print()
    print("-" * 78)
    print(f"[3] Unresolved parameterized require tokens (informational): {len(unresolved)}")
    print("-" * 78)
    if unresolved:
        print_unresolved_findings(unresolved, policy, root)
    else:
        print("\n  none")

    print()
    total = len(direct) + len(parameter)
    print("=" * 78)
    if total:
        print(f"SUMMARY: {total} alias use(s) found in require blocks.")
    else:
        print("SUMMARY: no alias uses found in require blocks.")
    print("=" * 78)

    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
