"""Smoke-test the Streamlit studio: boot, generate sample, scan, redact.

Uses Streamlit's official testing framework (streamlit.testing.v1), so the
whole UI is exercised headlessly — no browser, no server.
"""

from __future__ import annotations

import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest


def test_studio_end_to_end() -> None:
    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised on boot: {at.exception}"

    # Generate a fake sample doc via the sidebar button.
    gen = [b for b in at.sidebar.button if "Sample" in b.label]
    assert gen, "sample-doc button missing from sidebar"
    gen[0].click()
    at.run()
    assert not at.exception, f"App raised on generate: {at.exception}"
    assert at.text_area[0].value.strip(), "sample doc did not populate the text area"

    # Scan.
    scan = [b for b in at.button if "Scan" in b.label]
    assert scan, "Scan button missing"
    scan[0].click()
    at.run()
    assert not at.exception, f"App raised on scan: {at.exception}"

    # Redact (no passphrase -> irreversible masking path).
    red = [b for b in at.button if "Redact" in b.label]
    assert red, "Redact button missing"
    red[0].click()
    at.run()
    assert not at.exception, f"App raised on redact: {at.exception}"

    # The sanitised output must exist and differ from the input.
    result = at.session_state["last_result"]
    assert result.redacted_count > 0, "nothing was redacted"
    assert result.redacted_text.strip()
    assert result.redacted_text != at.text_area[0].value, "output identical to input"


def test_file_panel_only_advertises_formats_this_install_can_finish() -> None:
    """The File panel must not promise screenshot OCR where it cannot run.

    Regression: it advertised "PDF · PNG · JPG" while neither pytesseract
    nor the Tesseract binary was installed, so an uploaded screenshot ended in
    a red "Could not process this file" instead of a result.
    """
    app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised on boot: {at.exception}"

    page = "\n".join(m.value for m in at.markdown)
    ocr_ready = find_spec("pytesseract") is not None and shutil.which("tesseract") is not None
    assert "PDF · TXT · CSV · JSON" in page
    assert ("· PNG · JPG" in page) is ocr_ready
