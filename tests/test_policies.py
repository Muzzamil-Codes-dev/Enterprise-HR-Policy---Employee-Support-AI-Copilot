import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from docx import Document as DocxDocument
from pypdf import PdfReader, PdfWriter

from app.core.config import get_settings
from app.models import Audience, Role
from app.rag import vectorstore
from app.services import ingestion, policies

DATE = date(2026, 1, 1)
LEAVE_20 = b"# Leave\n\n## Annual Leave\nStaff receive 20 days of annual leave.\n"
LEAVE_25 = b"# Leave\n\n## Annual Leave\nStaff receive 25 days of annual leave.\n"


@pytest.fixture(autouse=True)
def demo_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def publish(content=LEAVE_20, title="Leave Policy", audience=Audience.EMPLOYEE, on=DATE):
    return policies.publish(content, "leave.md", title, audience, on)


def found_text(query="annual leave", role=Role.EMPLOYEE):
    return " ".join(p.text for p in vectorstore.search(query, role))


def make_pdf(pages: list[list[str]], bookmarks: dict[str, int] | None = None) -> bytes:
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    page_ids = []
    for lines in pages:
        stream = "BT /F1 12 Tf 14 TL 72 720 Td " + " ".join(f"({x}) Tj T*" for x in lines) + " ET"
        page_ids.append(len(objects) + 1)
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
                       f"<< /Font << /F1 3 0 R >> >> /Contents {len(objects) + 2} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(out)}\n%%EOF")
    data = out.encode("latin-1")
    if not bookmarks:
        return data
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(data)))
    for title, page in bookmarks.items():
        writer.add_outline_item(title, page)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def sections_of(content: bytes, filename: str) -> list[tuple[str, str]]:
    return ingestion.read_passages(content, filename)


def test_first_publish_is_version_one_and_searchable():
    result = publish()
    assert result.status == "published"
    assert (result.policy.document_id, result.policy.version) == ("leave-policy", 1)
    assert result.policy.active and result.policy.chunks == 1
    passage = vectorstore.search("annual leave", Role.EMPLOYEE)[0]
    assert (passage.title, passage.section, passage.version) == ("Leave Policy", "Annual Leave", 1)
    assert passage.effective_date == DATE


def test_identical_publish_stores_nothing():
    publish()
    result = publish()
    assert result.status == "unchanged"
    assert result.policy.version == 1
    assert len(policies.list_policies()) == 1
    assert len(vectorstore.search("annual leave", Role.EMPLOYEE)) == 1


@pytest.mark.parametrize("change", [
    {"content": LEAVE_25}, {"audience": Audience.HR}, {"on": date(2026, 2, 1)},
])
def test_any_change_makes_a_new_version(change):
    publish()
    result = publish(**change)
    assert (result.status, result.policy.version) == ("published", 2)
    assert [p.active for p in policies.list_policies()] == [True, False]


def test_only_the_active_version_is_searched():
    publish()
    publish(LEAVE_25)
    assert "25 days" in found_text()
    assert "20 days" not in found_text()


def test_republishing_old_content_makes_it_live_again():
    publish()
    publish(LEAVE_25)
    assert publish().policy.version == 3
    assert "20 days" in found_text()


def test_restore_switches_back_without_storing_again(monkeypatch):
    publish()
    publish(LEAVE_25)
    monkeypatch.setattr(vectorstore.get_store(), "add", lambda _: pytest.fail("re-embedded"))
    restored = policies.restore("leave-policy", 1)
    assert restored.active and restored.version == 1
    assert "20 days" in found_text()
    assert "25 days" not in found_text()
    assert [(p.version, p.active) for p in policies.list_policies()] == [(2, False), (1, True)]


@pytest.mark.parametrize(("document_id", "version"), [("leave-policy", 9), ("nope", 1)])
def test_restore_unknown_version_changes_nothing(document_id, version):
    publish()
    with pytest.raises(KeyError):
        policies.restore(document_id, version)
    assert policies.list_policies()[0].active


def test_failed_storage_keeps_the_old_version_live(monkeypatch):
    publish()
    store = vectorstore.get_store()
    real_add = store.add

    def store_then_fail(passages):
        real_add(passages)
        raise RuntimeError("provider down")

    monkeypatch.setattr(store, "add", store_then_fail)
    with pytest.raises(RuntimeError):
        publish(LEAVE_25 + b"## Extra Annual Leave\nUnpublished annual leave draft.\n")
    assert [p.version for p in policies.list_policies()] == [1]
    assert "25 days" not in found_text()
    monkeypatch.setattr(store, "add", real_add)
    publish(b"## Annual Leave\nStaff receive 30 days of annual leave.\n")
    assert "25 days" not in found_text()
    assert "draft" not in found_text()  # a leftover from the failed attempt


def test_active_versions_follow_the_role():
    publish()
    publish(b"## Triage\nPayroll steps.", title="Runbook", audience=Audience.HR)
    assert [p.title for p in policies.active_versions(Role.EMPLOYEE)] == ["Leave Policy"]
    assert {p.title for p in policies.active_versions(Role.HR)} == {"Leave Policy", "Runbook"}


def test_samples_load_once_with_the_right_audiences():
    policies.load_samples()
    policies.load_samples()
    found = {(p.title, p.audience, p.version, p.effective_date) for p in policies.list_policies()}
    assert found == {
        ("Employee Handbook", Audience.EMPLOYEE, 1, DATE),
        ("HR Operations Runbook", Audience.HR, 1, DATE),
    }
    assert len(policies.list_policies()) == 2


def test_samples_do_not_replace_a_newer_published_handbook():
    policies.load_samples()
    publish(LEAVE_25, title="Employee Handbook")
    policies.load_samples()
    assert "25 days" in found_text()


def test_demo_restart_drops_the_registry_with_the_passages():
    policies.load_samples()
    publish()
    get_settings.cache_clear()  # a fresh process: nothing in memory survives
    assert policies.list_policies() == []
    policies.load_samples()
    assert len(policies.list_policies()) == 2
    assert vectorstore.search("annual leave", Role.EMPLOYEE)


@pytest.mark.parametrize(("content", "filename"), [
    (b"", "a.txt"), (b"   \n\n", "a.md"), (b"## Only a heading\n", "a.md"),
    (b"not a pdf", "a.pdf"), (b"not a zip", "a.docx"), (b"\xff\xfe\x00bad", "a.txt"),
    (b"text", "a.exe"), (make_pdf([[]]), "blank.pdf"),
])
def test_unreadable_files_are_rejected_and_not_recorded(content, filename):
    with pytest.raises(ingestion.UnreadableDocument):
        policies.publish(content, filename, "Bad", Audience.EMPLOYEE, DATE)
    assert policies.list_policies() == []


def test_title_without_letters_is_rejected():
    with pytest.raises(ingestion.UnreadableDocument):
        publish(title=" -- ")


def test_markdown_is_split_by_heading_then_size():
    long_body = "word " * 600
    content = f"intro\n\n## First\nshort\n\n## Second\n{long_body}".encode()
    passages = sections_of(content, "a.md")
    assert passages[0] == ("General", "intro")
    assert passages[1] == ("First", "short")
    assert len(passages) > 3
    assert all(name == "Second" and len(text) <= 900 for name, text in passages[2:])


def test_docx_headings_and_tables_are_read():
    document = DocxDocument()
    document.add_heading("Travel", level=1)
    document.add_paragraph("Book early.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Hotel"
    table.rows[0].cells[1].text = "100"
    buffer = io.BytesIO()
    document.save(buffer)
    assert sections_of(buffer.getvalue(), "a.DOCX") == [("Travel", "Book early.\nHotel | 100")]


def test_pdf_without_headings_uses_page_numbers():
    pdf = make_pdf([["First page text."], ["Second page text."]])
    assert sections_of(pdf, "a.pdf") == [
        ("Page 1", "First page text."), ("Page 2", "Second page text.")
    ]


def test_pdf_bookmarks_name_the_sections():
    pdf = make_pdf([["Annual Leave", "Twenty days."], ["Sick Leave", "Ten days."]],
                   bookmarks={"Annual Leave": 0, "Sick Leave": 1})
    assert sections_of(pdf, "a.pdf") == [
        ("Annual Leave", "Twenty days."), ("Sick Leave", "Ten days.")
    ]


def test_a_different_title_with_the_same_id_is_refused():
    publish(title="Pay & Benefits")
    with pytest.raises(ingestion.UnreadableDocument, match="Pay & Benefits"):
        publish(LEAVE_25, title="Pay / Benefits")
    assert [(p.title, p.version) for p in policies.list_policies()] == [("Pay & Benefits", 1)]


@pytest.mark.parametrize("title", ["pay & BENEFITS", "  Pay  &  Benefits ", "Pay&Benefits"])
def test_case_and_spacing_do_not_make_a_different_title(title):
    publish(title="Pay & Benefits")
    assert publish(LEAVE_25, title=title).policy.version == 2


def test_publishes_at_the_same_time_get_separate_versions(monkeypatch):
    store = vectorstore.get_store()
    real_add = store.add

    def slow_add(passages):
        time.sleep(0.1)  # long enough for the other thread to read the same version number
        real_add(passages)

    monkeypatch.setattr(store, "add", slow_add)
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(lambda content: publish(content).policy.version,
                                (LEAVE_20, LEAVE_25)))
    assert sorted(results) == [1, 2]


def test_hash_lines_inside_code_blocks_are_not_headings():
    content = b"## Setup\n```sh\n# install first\nrun\n```\n~~~\n## also code\n~~~\n## Next\nok"
    assert sections_of(content, "a.md") == [
        ("Setup", "```sh\n# install first\nrun\n```\n~~~\n## also code\n~~~"), ("Next", "ok")
    ]


def test_binary_text_file_keeps_its_own_message():
    with pytest.raises(ingestion.UnreadableDocument, match="not a text file"):
        sections_of(b"ab\x00cd", "a.txt")
