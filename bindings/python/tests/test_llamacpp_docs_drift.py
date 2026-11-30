from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
LLAMACPP_DOC = REPO_ROOT / "docs" / "integration" / "llamacpp.md"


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
