"""Security invariant tests for .github/workflows/auto-merge.yml (M08-01).

Run: python -I -m unittest scripts.test_workflow_security -v
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTO_MERGE_YML = REPO_ROOT / ".github" / "workflows" / "auto-merge.yml"


def _extract_job_if_expr(workflow_text: str, job_name: str) -> str:
    """Extract the `if:` expression for `job_name` from a GitHub Actions workflow."""
    lines = workflow_text.splitlines()
    in_job = False
    job_indent = -1
    for i, line in enumerate(lines):
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        if not in_job:
            if stripped == f"{job_name}:":
                in_job = True
                job_indent = indent
            continue
        if stripped and not stripped.startswith("#") and indent <= job_indent:
            break
        if stripped.startswith("if:"):
            rest = stripped[3:].strip()
            if rest in (">", ">-", "|", "|-"):
                block_lines: list[str] = []
                block_indent: int | None = None
                for j in range(i + 1, len(lines)):
                    bline = lines[j]
                    bstripped = bline.lstrip(" ")
                    if not bstripped:
                        continue
                    bindent = len(bline) - len(bstripped)
                    if block_indent is None:
                        if bindent <= indent:
                            break
                        block_indent = bindent
                    elif bindent < block_indent:
                        break
                    block_lines.append(bstripped)
                expr = " ".join(block_lines).strip()
            else:
                expr = rest
            if expr.startswith("${{") and expr.endswith("}}"):
                expr = expr[3:-2].strip()
            return expr
    raise AssertionError(f"Could not find if: expression for job {job_name!r}")


_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<op>&&|\|\||==|!=|[!()])"
    r"|'(?P<str>(?:[^']|'')*)'"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_.-]*)"
    r")"
)


def _eval_gha_expr(expr: str, ctx: dict[str, Any]) -> Any:
    """Minimal recursive-descent evaluator for GitHub Actions boolean expressions."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token at offset {pos}: {expr[pos:]!r}")
        pos = m.end()
        if m.group("op") is not None:
            tokens.append(("OP", m.group("op")))
        elif m.group("str") is not None:
            tokens.append(("STR", m.group("str").replace("''", "'")))
        else:
            tokens.append(("IDENT", m.group("ident")))
        while pos < len(expr) and expr[pos].isspace():
            pos += 1

    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> tuple[str, str]:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def lookup(path: str) -> Any:
        if path == "null":
            return None
        if path == "true":
            return True
        if path == "false":
            return False
        cur: Any = ctx
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur

    def gha_eq(lhs: Any, rhs: Any) -> bool:
        if isinstance(lhs, str) and isinstance(rhs, str):
            return lhs.lower() == rhs.lower()
        return lhs == rhs

    def parse_or() -> Any:
        val = parse_and()
        while peek() == ("OP", "||"):
            consume()
            rhs = parse_and()
            val = bool(val) or bool(rhs)
        return val

    def parse_and() -> Any:
        val = parse_eq()
        while peek() == ("OP", "&&"):
            consume()
            rhs = parse_eq()
            val = bool(val) and bool(rhs)
        return val

    def parse_eq() -> Any:
        val = parse_unary()
        while peek() in (("OP", "=="), ("OP", "!=")):
            _, op = consume()
            rhs = parse_unary()
            eq = gha_eq(val, rhs)
            val = eq if op == "==" else not eq
        return val

    def parse_unary() -> Any:
        if peek() == ("OP", "!"):
            consume()
            return not bool(parse_unary())
        return parse_primary()

    def parse_primary() -> Any:
        tok = consume()
        if tok == ("OP", "("):
            val = parse_or()
            closing = consume()
            if closing != ("OP", ")"):
                raise ValueError(f"Expected ')', got {closing!r}")
            return val
        if tok[0] == "STR":
            return tok[1]
        if tok[0] == "IDENT":
            return lookup(tok[1])
        raise ValueError(f"Unexpected token {tok!r}")

    result = parse_or()
    if idx != len(tokens):
        raise ValueError(f"Trailing tokens: {tokens[idx:]!r}")
    return bool(result)


def _pr_context(
    *,
    owner: str = "OwnerUser",
    repo_name: str = "Sonder-Inference",
    pr_author: str = "OwnerUser",
    actor: str = "OwnerUser",
    triggering_actor: str = "OwnerUser",
    head_repo: str | None = None,
    base_ref: str = "main",
    draft: bool = False,
    action: str = "opened",
    changes_base: Any = None,
) -> dict[str, Any]:
    full_repo = f"{owner}/{repo_name}"
    return {
        "github": {
            "repository": full_repo,
            "repository_owner": owner,
            "actor": actor,
            "triggering_actor": triggering_actor,
            "event": {
                "action": action,
                "changes": {"base": changes_base} if changes_base is not None else {},
                "pull_request": {
                    "draft": draft,
                    "base": {"ref": base_ref},
                    "user": {"login": pr_author},
                    "head": {"repo": {"full_name": head_repo or full_repo}},
                },
            },
        }
    }


class AutoMergeWorkflowSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = AUTO_MERGE_YML.read_text(encoding="utf-8")
        self.if_expr = _extract_job_if_expr(self.text, "enable-auto-merge")

    def test_allows_owner_same_repo_pr_into_main(self) -> None:
        self.assertTrue(_eval_gha_expr(self.if_expr, _pr_context()))
        self.assertTrue(
            _eval_gha_expr(
                self.if_expr,
                _pr_context(action="edited", changes_base={"ref": {"from": "feat"}}),
            )
        )

    def test_rejects_non_owner_bots_and_collaborators(self) -> None:
        for author in ("dependabot[bot]", "renovate[bot]", "copilot-swe-agent[bot]", "collaborator"):
            with self.subTest(author=author):
                self.assertFalse(
                    _eval_gha_expr(
                        self.if_expr,
                        _pr_context(pr_author=author, actor=author, triggering_actor=author),
                    ),
                    f"auto-merge must not queue PRs authored by {author!r}",
                )

    def test_rejects_non_owner_actor_or_triggering_actor_on_owner_pr(self) -> None:
        self.assertFalse(
            _eval_gha_expr(
                self.if_expr,
                _pr_context(pr_author="OwnerUser", actor="collaborator", triggering_actor="collaborator"),
            )
        )
        self.assertFalse(
            _eval_gha_expr(
                self.if_expr,
                _pr_context(pr_author="OwnerUser", actor="OwnerUser", triggering_actor="collaborator"),
            )
        )

    def test_rejects_draft_fork_non_main_and_non_base_edit(self) -> None:
        self.assertFalse(_eval_gha_expr(self.if_expr, _pr_context(draft=True)))
        self.assertFalse(_eval_gha_expr(self.if_expr, _pr_context(head_repo="OtherUser/Sonder-Inference")))
        self.assertFalse(_eval_gha_expr(self.if_expr, _pr_context(base_ref="release")))
        self.assertFalse(_eval_gha_expr(self.if_expr, _pr_context(action="edited", changes_base=None)))


if __name__ == "__main__":
    unittest.main()
