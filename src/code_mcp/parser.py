"""Structural source-code parser and chunker with relationship extraction."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field

from code_mcp.models import ChunkMetadata, CodeChunk, CodeRelationship

_CALL_PATTERN = re.compile(r"\b([A-Za-z_][A-Za-z0-9_\.]*)\s*\(")
_CALL_STOPWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "sizeof",
    "typeof",
    "print",
    "len",
    "str",
    "int",
    "float",
    "bool",
    "list",
    "dict",
    "set",
    "tuple",
    "range",
    "super",
    "isinstance",
    "hasattr",
    "getattr",
    "setattr",
    "enumerate",
    "zip",
    "sorted",
    "min",
    "max",
    "sum",
    "any",
    "all",
    "def",
    "class",
    "function",
    "async",
    "await",
    "new",
}

_BRACE_LANGUAGES = {
    "javascript",
    "typescript",
    "go",
    "rust",
    "java",
    "c",
    "cpp",
    "csharp",
    "kotlin",
    "swift",
    "scala",
    "php",
}


@dataclass
class ParseResult:
    """Output from parsing a single source file."""

    chunks: list[CodeChunk] = field(default_factory=list)
    relationships: list[CodeRelationship] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _make_chunk_id(
    repo_id: str, file_path: str, qualified_name: str, chunk_type: str, start_line: int
) -> str:
    raw = f"{repo_id}::{file_path}::{chunk_type}::{qualified_name}::{start_line}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    start_idx = max(0, start_line - 1)
    end_idx = min(len(lines), end_line)
    return "\n".join(lines[start_idx:end_idx])


def _extract_regex_calls(code: str, self_name: str = "") -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()
    for match in _CALL_PATTERN.finditer(code):
        name = match.group(1)
        leaf = name.split(".")[-1]
        if leaf in _CALL_STOPWORDS or name == self_name or leaf == self_name:
            continue
        if name not in seen:
            calls.append(name)
            seen.add(name)
    return calls[:40]


def _split_oversized_chunk(
    chunk: CodeChunk,
    max_chunk_lines: int,
    overlap_lines: int,
) -> list[CodeChunk]:
    """Split a chunk exceeding `max_chunk_lines` into overlapping sub-chunks while preserving metadata."""
    lines = chunk.content.splitlines()
    if len(lines) <= max_chunk_lines or max_chunk_lines <= 0:
        return [chunk]

    step = max(1, max_chunk_lines - max(0, min(overlap_lines, max_chunk_lines - 1)))
    parts: list[CodeChunk] = []
    part_num = 1
    idx = 0
    while idx < len(lines):
        end_idx = min(len(lines), idx + max_chunk_lines)
        sub_content = "\n".join(lines[idx:end_idx])
        sub_start = chunk.start_line + idx
        sub_end = chunk.start_line + end_idx - 1
        qname = f"{chunk.qualified_name}#part{part_num}"
        parts.append(
            CodeChunk(
                chunk_id=_make_chunk_id(
                    chunk.repo_id,
                    chunk.file_path,
                    qname,
                    chunk.chunk_type,
                    sub_start,
                ),
                repo_id=chunk.repo_id,
                file_path=chunk.file_path,
                language=chunk.language,
                symbol_name=chunk.symbol_name,
                qualified_name=qname,
                chunk_type=chunk.chunk_type,
                start_line=sub_start,
                end_line=sub_end,
                signature=chunk.signature,
                docstring=chunk.docstring if part_num == 1 else "",
                content=sub_content,
                content_hash=_hash_text(sub_content),
                metadata=chunk.metadata.model_copy(
                    update={
                        "token_estimate": _estimate_tokens(sub_content),
                        "extra": {
                            **chunk.metadata.extra,
                            "part": part_num,
                            "parent_chunk_id": chunk.chunk_id,
                        },
                    }
                ),
            )
        )
        if end_idx >= len(lines):
            break
        idx += step
        part_num += 1
    return parts


# ----------------------------------------------------------------------
# Python AST parser
# ----------------------------------------------------------------------


def _unparse_safe(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _collect_ast_calls(node: ast.AST) -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            target = _unparse_safe(sub.func)
            # Keep clean dotted call targets, skip deeply nested expressions
            if target and "(" not in target and len(target) <= 80:
                leaf = target.split(".")[-1]
                if leaf not in _CALL_STOPWORDS and target not in seen:
                    calls.append(target)
                    seen.add(target)
    return calls[:50]


def _extract_python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, list[str], str | None]:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    params: list[str] = []
    args = node.args
    for arg in list(args.posonlyargs) + list(args.args):
        ann = f": {_unparse_safe(arg.annotation)}" if arg.annotation else ""
        params.append(f"{arg.arg}{ann}")
    if args.vararg:
        params.append(f"*{args.vararg.arg}")
    for arg in args.kwonlyargs:
        ann = f": {_unparse_safe(arg.annotation)}" if arg.annotation else ""
        params.append(f"{arg.arg}{ann}")
    if args.kwarg:
        params.append(f"**{args.kwarg.arg}")
    ret = _unparse_safe(node.returns) if node.returns else None
    ret_str = f" -> {ret}" if ret else ""
    sig = f"{prefix} {node.name}({', '.join(params)}){ret_str}"
    return sig, [a.arg for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)], ret


def _parse_python(
    repo_id: str,
    file_path: str,
    content: str,
    max_chunk_lines: int,
    overlap_lines: int,
) -> ParseResult:
    result = ParseResult()
    lines = content.splitlines()
    try:
        tree = ast.parse(content, filename=file_path)
    except SyntaxError as exc:
        result.warnings.append(
            f"Python syntax error in {file_path} at line {exc.lineno}: {exc.msg}; using fallback line chunking."
        )
        return _parse_fallback_windows(
            repo_id,
            file_path,
            "python",
            content,
            max_chunk_lines,
            overlap_lines,
            warnings=result.warnings,
        )

    module_doc = ast.get_docstring(tree) or ""
    imports: list[str] = []
    import_edges: list[tuple[str, int]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
                import_edges.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                target = f"{mod}.{alias.name}" if mod else alias.name
                imports.append(target)
                import_edges.append((target, node.lineno))

    module_symbol = file_path.rsplit("/", 1)[-1].removesuffix(".py") or file_path
    module_chunk_id = _make_chunk_id(repo_id, file_path, module_symbol, "module", 1)

    for imp_target, lineno in import_edges:
        result.relationships.append(
            CodeRelationship(
                source_chunk_id=module_chunk_id,
                source_symbol=module_symbol,
                target_symbol=imp_target,
                relation_type="imports",
                file_path=file_path,
                line_number=lineno,
            )
        )

    # Capture top-level module header / constants / non-def statements
    non_def_lines: list[int] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start)
            non_def_lines.extend(range(start, end + 1))

    if non_def_lines:
        header_start = min(non_def_lines)
        header_end = max(non_def_lines)
        # Keep header concise if definitions sit in between
        snippet_lines = [lines[ln - 1] for ln in sorted(set(non_def_lines)) if 1 <= ln <= len(lines)]
        header_text = "\n".join(snippet_lines).strip()
        if header_text:
            mod_chunk = CodeChunk(
                chunk_id=module_chunk_id,
                repo_id=repo_id,
                file_path=file_path,
                language="python",
                symbol_name=module_symbol,
                qualified_name=module_symbol,
                chunk_type="module",
                start_line=header_start,
                end_line=header_end,
                signature=f"module {module_symbol}",
                docstring=module_doc,
                content=header_text,
                content_hash=_hash_text(header_text),
                metadata=ChunkMetadata(
                    imports=imports,
                    calls=_collect_ast_calls(
                        ast.Module(
                            body=[
                                n
                                for n in tree.body
                                if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                            ],
                            type_ignores=[],
                        )
                    ),
                    token_estimate=_estimate_tokens(header_text),
                ),
            )
            result.chunks.extend(_split_oversized_chunk(mod_chunk, max_chunk_lines, overlap_lines))

    def _visit_func(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        parent_qname: str | None = None,
        parent_chunk_id: str | None = None,
    ) -> None:
        start_line = min([fn.lineno, *(d.lineno for d in fn.decorator_list)])
        end_line = fn.end_lineno or fn.lineno
        text = _slice_lines(lines, start_line, end_line)
        qname = f"{parent_qname}.{fn.name}" if parent_qname else fn.name
        ctype = "method" if parent_qname else "function"
        sig, params, ret_type = _extract_python_signature(fn)
        decorators = [_unparse_safe(d) for d in fn.decorator_list]
        calls = _collect_ast_calls(fn)
        doc = ast.get_docstring(fn) or ""
        cid = _make_chunk_id(repo_id, file_path, qname, ctype, start_line)

        chunk = CodeChunk(
            chunk_id=cid,
            repo_id=repo_id,
            file_path=file_path,
            language="python",
            symbol_name=fn.name,
            qualified_name=qname,
            chunk_type=ctype,
            start_line=start_line,
            end_line=end_line,
            signature=sig,
            docstring=doc,
            content=text,
            content_hash=_hash_text(text),
            metadata=ChunkMetadata(
                decorators=decorators,
                imports=imports,
                calls=calls,
                parameters=params,
                return_type=ret_type,
                parent_symbol=parent_qname,
                token_estimate=_estimate_tokens(text),
            ),
        )
        result.chunks.extend(_split_oversized_chunk(chunk, max_chunk_lines, overlap_lines))

        if parent_chunk_id and parent_qname:
            result.relationships.append(
                CodeRelationship(
                    source_chunk_id=parent_chunk_id,
                    source_symbol=parent_qname,
                    target_symbol=qname,
                    target_chunk_id=cid,
                    relation_type="contains",
                    file_path=file_path,
                    line_number=start_line,
                )
            )
        for call_target in calls:
            result.relationships.append(
                CodeRelationship(
                    source_chunk_id=cid,
                    source_symbol=qname,
                    target_symbol=call_target,
                    relation_type="calls",
                    file_path=file_path,
                    line_number=start_line,
                )
            )

    def _visit_class(cls_node: ast.ClassDef, parent_qname: str | None = None) -> None:
        start_line = min([cls_node.lineno, *(d.lineno for d in cls_node.decorator_list)])
        end_line = cls_node.end_lineno or cls_node.lineno
        text = _slice_lines(lines, start_line, end_line)
        qname = f"{parent_qname}.{cls_node.name}" if parent_qname else cls_node.name
        bases = [_unparse_safe(b) for b in cls_node.bases if _unparse_safe(b)]
        decorators = [_unparse_safe(d) for d in cls_node.decorator_list]
        doc = ast.get_docstring(cls_node) or ""
        sig = f"class {cls_node.name}({', '.join(bases)})" if bases else f"class {cls_node.name}"
        cid = _make_chunk_id(repo_id, file_path, qname, "class", start_line)

        class_chunk = CodeChunk(
            chunk_id=cid,
            repo_id=repo_id,
            file_path=file_path,
            language="python",
            symbol_name=cls_node.name,
            qualified_name=qname,
            chunk_type="class",
            start_line=start_line,
            end_line=end_line,
            signature=sig,
            docstring=doc,
            content=text,
            content_hash=_hash_text(text),
            metadata=ChunkMetadata(
                decorators=decorators,
                imports=imports,
                bases=bases,
                parent_symbol=parent_qname,
                token_estimate=_estimate_tokens(text),
            ),
        )
        result.chunks.extend(_split_oversized_chunk(class_chunk, max_chunk_lines, overlap_lines))

        for base in bases:
            result.relationships.append(
                CodeRelationship(
                    source_chunk_id=cid,
                    source_symbol=qname,
                    target_symbol=base,
                    relation_type="inherits",
                    file_path=file_path,
                    line_number=cls_node.lineno,
                )
            )

        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_func(item, parent_qname=qname, parent_chunk_id=cid)
            elif isinstance(item, ast.ClassDef):
                _visit_class(item, parent_qname=qname)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_func(node)
        elif isinstance(node, ast.ClassDef):
            _visit_class(node)

    if not result.chunks and content.strip():
        return _parse_fallback_windows(
            repo_id, file_path, "python", content, max_chunk_lines, overlap_lines, result.warnings
        )
    return result


# ----------------------------------------------------------------------
# Brace-delimited structural parser (JS/TS/Go/Rust/Java/C/C++/C#/etc.)
# ----------------------------------------------------------------------

_BRACE_DECL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "class",
        re.compile(
            r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(?:public\s+|private\s+|protected\s+|internal\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)"
        ),
    ),
    (
        "interface",
        re.compile(
            r"^\s*(?:export\s+)?(?:public\s+)?interface\s+([A-Za-z_][A-Za-z0-9_]*)"
        ),
    ),
    (
        "struct",
        re.compile(
            r"^\s*(?:pub(?:\([^)]+\))?\s+)?(?:type\s+([A-Za-z_][A-Za-z0-9_]*)\s+struct\b|struct\s+([A-Za-z_][A-Za-z0-9_]*))"
        ),
    ),
    (
        "enum",
        re.compile(r"^\s*(?:export\s+)?(?:pub(?:\([^)]+\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ),
    (
        "impl",
        re.compile(r"^\s*impl(?:<[^>]+>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_:]*)"),
    ),
    (
        "function",
        re.compile(
            r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?\s+|func\s+(?:\([^)]+\)\s+)?|pub(?:\([^)]+\))?\s+(?:async\s+)?fn\s+|fn\s+)([A-Za-z_][A-Za-z0-9_]*)"
        ),
    ),
    (
        "function",
        re.compile(
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)\s*=>"
        ),
    ),
]

_IMPORT_LINE_RE = re.compile(
    r'^\s*(?:import\s+.*?(?:from\s+[\'"]([^\'"]+)[\'"]|[\'"]([^\'"]+)[\'"])|use\s+([^;]+);|#include\s+[<"]([^>"]+)[>"])'
)
_EXTENDS_RE = re.compile(r"\b(?:extends|implements)\s+([A-Za-z_][A-Za-z0-9_,\s.]*)")


def _extract_leading_doc_comment(lines: list[str], decl_idx: int) -> str:
    """Extract consecutive `//`, `///`, or `/* ... */` comment lines directly above a declaration."""
    comments: list[str] = []
    idx = decl_idx - 1
    in_block = False
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped and not comments:
            break
        if stripped.endswith("*/"):
            in_block = True
            comments.append(stripped.lstrip("/*").rstrip("*/").strip())
            if stripped.startswith("/*"):
                in_block = False
                idx -= 1
                continue
            idx -= 1
            continue
        if in_block:
            comments.append(stripped.lstrip("/*").strip())
            if stripped.startswith("/*"):
                in_block = False
            idx -= 1
            continue
        if stripped.startswith("//") or stripped.startswith("*"):
            comments.append(stripped.lstrip("/* ").strip())
            idx -= 1
            continue
        break
    comments.reverse()
    return "\n".join(c for c in comments if c)


def _find_brace_block_end(lines: list[str], start_idx: int) -> int:
    depth = 0
    seen_open = False
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        # Strip string literals naively to avoid counting braces inside strings
        cleaned = re.sub(r'(["\'])(?:\\.|(?!\1).)*\1', "", line)
        opens = cleaned.count("{")
        closes = cleaned.count("}")
        if opens > 0:
            seen_open = True
        depth += opens - closes
        if seen_open and depth <= 0:
            return idx
        if not seen_open and idx - start_idx >= 3:
            return idx
    return len(lines) - 1


def _parse_brace_language(
    repo_id: str,
    file_path: str,
    language: str,
    content: str,
    max_chunk_lines: int,
    overlap_lines: int,
) -> ParseResult:
    result = ParseResult()
    lines = content.splitlines()
    imports: list[str] = []
    import_edges: list[tuple[str, int]] = []

    for idx, line in enumerate(lines):
        imp_match = _IMPORT_LINE_RE.match(line)
        if imp_match:
            target = next((g for g in imp_match.groups() if g), "")
            if target:
                target = target.strip()
                imports.append(target)
                import_edges.append((target, idx + 1))

    module_symbol = file_path.rsplit("/", 1)[-1]
    module_chunk_id = _make_chunk_id(repo_id, file_path, module_symbol, "module", 1)
    for target, lineno in import_edges:
        result.relationships.append(
            CodeRelationship(
                source_chunk_id=module_chunk_id,
                source_symbol=module_symbol,
                target_symbol=target,
                relation_type="imports",
                file_path=file_path,
                line_number=lineno,
            )
        )

    i = 0
    covered_ranges: list[tuple[int, int]] = []
    while i < len(lines):
        line = lines[i]
        matched_kind: str | None = None
        matched_name: str | None = None
        for kind, pattern in _BRACE_DECL_PATTERNS:
            m = pattern.match(line)
            if m:
                matched_kind = kind
                matched_name = next((g for g in m.groups() if g), None)
                if matched_name:
                    break
        if not matched_kind or not matched_name:
            i += 1
            continue

        end_idx = _find_brace_block_end(lines, i)
        start_line = i + 1
        end_line = end_idx + 1
        block_text = "\n".join(lines[i : end_idx + 1])
        doc = _extract_leading_doc_comment(lines, i)
        sig = line.strip().rstrip("{").strip()
        calls = _extract_regex_calls(block_text, self_name=matched_name)
        bases: list[str] = []
        ext_match = _EXTENDS_RE.search(line)
        if ext_match:
            bases = [b.strip() for b in ext_match.group(1).split(",") if b.strip()]

        cid = _make_chunk_id(repo_id, file_path, matched_name, matched_kind, start_line)
        chunk = CodeChunk(
            chunk_id=cid,
            repo_id=repo_id,
            file_path=file_path,
            language=language,
            symbol_name=matched_name,
            qualified_name=matched_name,
            chunk_type=matched_kind,
            start_line=start_line,
            end_line=end_line,
            signature=sig,
            docstring=doc,
            content=block_text,
            content_hash=_hash_text(block_text),
            metadata=ChunkMetadata(
                imports=imports,
                calls=calls,
                bases=bases,
                token_estimate=_estimate_tokens(block_text),
            ),
        )
        result.chunks.extend(_split_oversized_chunk(chunk, max_chunk_lines, overlap_lines))
        covered_ranges.append((i, end_idx))

        for base in bases:
            result.relationships.append(
                CodeRelationship(
                    source_chunk_id=cid,
                    source_symbol=matched_name,
                    target_symbol=base,
                    relation_type="inherits",
                    file_path=file_path,
                    line_number=start_line,
                )
            )
        for call_target in calls:
            result.relationships.append(
                CodeRelationship(
                    source_chunk_id=cid,
                    source_symbol=matched_name,
                    target_symbol=call_target,
                    relation_type="calls",
                    file_path=file_path,
                    line_number=start_line,
                )
            )

        # If this is a class/impl/interface, still allow scanning inside for methods if desired,
        # or advance past if simple function. Advancing inside class captures methods too!
        if matched_kind in {"class", "interface", "impl"}:
            i += 1
        else:
            i = end_idx + 1

    if not result.chunks and content.strip():
        return _parse_fallback_windows(
            repo_id, file_path, language, content, max_chunk_lines, overlap_lines, result.warnings
        )
    return result


# ----------------------------------------------------------------------
# Markdown / SQL / Bash / Fallback parsers
# ----------------------------------------------------------------------


def _parse_markdown(
    repo_id: str,
    file_path: str,
    content: str,
    max_chunk_lines: int,
    overlap_lines: int,
) -> ParseResult:
    result = ParseResult()
    lines = content.splitlines()
    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    sections: list[tuple[str, int, int]] = []
    current_title = file_path.rsplit("/", 1)[-1]
    current_start = 1

    for idx, line in enumerate(lines, start=1):
        m = heading_re.match(line)
        if m:
            if idx > current_start:
                sections.append((current_title, current_start, idx - 1))
            current_title = m.group(2)
            current_start = idx
    if lines:
        sections.append((current_title, current_start, len(lines)))

    for title, start, end in sections:
        text = _slice_lines(lines, start, end).strip()
        if not text:
            continue
        cid = _make_chunk_id(repo_id, file_path, title, "section", start)
        chunk = CodeChunk(
            chunk_id=cid,
            repo_id=repo_id,
            file_path=file_path,
            language="markdown",
            symbol_name=title,
            qualified_name=title,
            chunk_type="section",
            start_line=start,
            end_line=end,
            signature=f"# {title}",
            content=text,
            content_hash=_hash_text(text),
            metadata=ChunkMetadata(token_estimate=_estimate_tokens(text)),
        )
        result.chunks.extend(_split_oversized_chunk(chunk, max_chunk_lines, overlap_lines))
    return result


def _parse_fallback_windows(
    repo_id: str,
    file_path: str,
    language: str,
    content: str,
    max_chunk_lines: int,
    overlap_lines: int,
    warnings: list[str] | None = None,
) -> ParseResult:
    result = ParseResult(warnings=list(warnings or []))
    lines = content.splitlines()
    if not lines:
        return result

    window = max(20, max_chunk_lines)
    step = max(1, window - max(0, min(overlap_lines, window - 1)))
    file_stem = file_path.rsplit("/", 1)[-1]
    idx = 0
    block_num = 1
    while idx < len(lines):
        end_idx = min(len(lines), idx + window)
        text = "\n".join(lines[idx:end_idx])
        if text.strip():
            start_line = idx + 1
            end_line = end_idx
            qname = file_stem if block_num == 1 and end_idx == len(lines) else f"{file_stem}#block{block_num}"
            cid = _make_chunk_id(repo_id, file_path, qname, "block", start_line)
            result.chunks.append(
                CodeChunk(
                    chunk_id=cid,
                    repo_id=repo_id,
                    file_path=file_path,
                    language=language,
                    symbol_name=file_stem,
                    qualified_name=qname,
                    chunk_type="block",
                    start_line=start_line,
                    end_line=end_line,
                    signature=f"{language} {qname}",
                    content=text,
                    content_hash=_hash_text(text),
                    metadata=ChunkMetadata(
                        calls=_extract_regex_calls(text),
                        token_estimate=_estimate_tokens(text),
                    ),
                )
            )
        if end_idx >= len(lines):
            break
        idx += step
        block_num += 1
    return result


def parse_source_file(
    repo_id: str,
    file_path: str,
    language: str,
    content: str,
    max_chunk_lines: int = 120,
    overlap_lines: int = 15,
) -> ParseResult:
    """Parse source code into structural chunks and code relationships."""
    if not content.strip():
        return ParseResult()

    if language == "python":
        return _parse_python(repo_id, file_path, content, max_chunk_lines, overlap_lines)
    if language in _BRACE_LANGUAGES:
        return _parse_brace_language(
            repo_id, file_path, language, content, max_chunk_lines, overlap_lines
        )
    if language == "markdown":
        return _parse_markdown(repo_id, file_path, content, max_chunk_lines, overlap_lines)

    return _parse_fallback_windows(
        repo_id, file_path, language, content, max_chunk_lines, overlap_lines
    )
