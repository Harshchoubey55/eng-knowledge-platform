from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

from ekp.config import ROOT, Settings
from ekp.storage.db import Database

CORPUS = ROOT / "data" / "corpus"
MODEL_DIR = ROOT / "var" / "models"


def has_minilm() -> bool:
    return (MODEL_DIR / "all-MiniLM-L6-v2" / "onnx" / "model.onnx").exists()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    keys = ('{"k-eng":{"user":"alice","groups":["engineering"]},'
            '"k-sec":{"user":"sam","groups":["engineering","security"]}}')
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}", embedder="tfidf", var_dir=tmp_path,
                    chunk_size=600, chunk_overlap=80, api_keys_json=keys)


@pytest.fixture
def db(settings: Settings) -> Database:
    d = Database(settings.database_url)
    d.migrate()
    return d


@pytest.fixture
def pg_db() -> Database:
    url = os.environ.get("EKP_TEST_DATABASE_URL")
    if not url:
        pytest.skip("EKP_TEST_DATABASE_URL not set")
    from sqlalchemy import text

    d = Database(url)
    with d.engine.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    d.migrate()
    return d


def make_pdf(pages: list[list[str]], title: str | None = None) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    if title:
        pdf.set_title(title)
    for lines in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        for ln in lines:
            pdf.multi_cell(0, 6, ln)
            pdf.ln(2)
    return bytes(pdf.output())


def make_docx(blocks: list[tuple[str, str]], title: str | None = None) -> bytes:
    import docx

    d = docx.Document()
    if title:
        d.core_properties.title = title
    for kind, text in blocks:
        if kind.startswith("h"):
            d.add_heading(text, level=int(kind[1:]))
        else:
            d.add_paragraph(text)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
