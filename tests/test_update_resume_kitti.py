import pytest

docx = pytest.importorskip("docx")
from docx import Document
from tools.update_resume_kitti import replace_in_paragraph


def test_replace_in_paragraph_preserves_replacement_when_extra_empty_run_exists():
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("old text")
    paragraph.add_run("")

    changed = replace_in_paragraph(paragraph, "old text", "new text")

    assert changed
    assert paragraph.text == "new text"
