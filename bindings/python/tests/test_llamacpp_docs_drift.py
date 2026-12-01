from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LLAMACPP_DOC = REPO_ROOT / "docs" / "integration" / "llamacpp.md"
KV_CACHE_DOC = REPO_ROOT / "docs" / "KV_CACHE.md"


def test_llamacpp_doc_covers_chat_env_overrides_and_live_seam_usage() -> None:
    text = LLAMACPP_DOC.read_text(encoding="utf-8")
    assert not re.search(r"Nothing calls the seam\s+yet", text, flags=re.IGNORECASE), (
        "llamacpp.md still contains stale 'Nothing calls the seam yet' claim"
    )
    assert "SONDER_LLAMACPP_CHAT_TEMPLATE_ENGINE" in text
    assert "SONDER_LLAMACPP_NATIVE_TOOLS" in text
    for val in ("auto", "jinja", "legacy"):
        assert val in text
    for val in ("true", "false", "on", "off"):
        assert val in text


def test_llamacpp_doc_chat_format_paths_are_repo_root_relative() -> None:
    text = LLAMACPP_DOC.read_text(encoding="utf-8")
    assert "`include/sonder/backends/llamacpp/chat_format.h`" not in text
    assert "`tests/golden/chat_format/templates/`" not in text
    assert "`tests/golden/chat_format/*.golden`" not in text

    expected_existing_paths = (
        "src/backends/llamacpp/include/sonder/backends/llamacpp/chat_format.h",
        "src/backends/llamacpp/chat_format.cpp",
        "src/backends/llamacpp/tests/golden/chat_format/templates",
    )
    for rel in expected_existing_paths:
        assert rel in text, f"expected repo-root-relative path {rel!r} in llamacpp.md"
        assert (REPO_ROOT / rel).exists(), f"documented path does not exist in repo: {rel}"
    assert "src/backends/llamacpp/tests/golden/chat_format/*.golden" in text
    assert list((REPO_ROOT / "src/backends/llamacpp/tests/golden/chat_format").glob("*.golden"))


def test_kv_cache_and_llamacpp_docs_cover_llama_attn_rot_disable() -> None:
    kv_text = KV_CACHE_DOC.read_text(encoding="utf-8")
    lc_text = LLAMACPP_DOC.read_text(encoding="utf-8")
    assert "LLAMA_ATTN_ROT_DISABLE" in kv_text
    assert "q4_0" in kv_text.lower()
    assert "attn_rot" in kv_text
    assert "LLAMA_ATTN_ROT_DISABLE" in lc_text

