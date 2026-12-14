import importlib.util
from pathlib import Path

HOOK_PATH = Path(__file__).parents[1] / "hooks" / "new_tab.py"
SPEC = importlib.util.spec_from_file_location("new_tab", HOOK_PATH)
new_tab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(new_tab)

rewrite_links = new_tab.rewrite_links
SITE_URL = "https://mertkayacs.github.io/jevalt/"


def test_other_host_opens_in_new_tab():
    html = '<a href="https://example.com">Example</a>'
    assert rewrite_links(html, SITE_URL) == (
        '<a href="https://example.com" target="_blank" rel="noopener">Example</a>'
    )


def test_same_host_outside_site_opens_in_new_tab():
    html = '<a href="https://mertkayacs.github.io/jevoss/">JevOss</a>'
    assert rewrite_links(html, SITE_URL) == (
        '<a href="https://mertkayacs.github.io/jevoss/" target="_blank" '
        'rel="noopener">JevOss</a>'
    )


def test_absolute_link_inside_site_is_unchanged():
    html = '<a href="https://mertkayacs.github.io/jevalt/api/">API</a>'
    assert rewrite_links(html, SITE_URL) == html


def test_relative_link_is_unchanged():
    html = '<a href="../api/">API</a>'
    assert rewrite_links(html, SITE_URL) == html


def test_fragment_link_is_unchanged():
    html = '<a href="#install">Install</a>'
    assert rewrite_links(html, SITE_URL) == html


def test_mailto_is_unchanged():
    html = '<a href="mailto:hello@example.com">Email</a>'
    assert rewrite_links(html, SITE_URL) == html


def test_document_link_on_site_opens_in_new_tab():
    html = '<a href="/jevalt/report.pdf">Report</a>'
    assert rewrite_links(html, SITE_URL) == (
        '<a href="/jevalt/report.pdf" target="_blank" rel="noopener">Report</a>'
    )


def test_existing_rel_is_preserved():
    html = '<a href="https://example.com" rel="nofollow">Example</a>'
    assert rewrite_links(html, SITE_URL) == (
        '<a href="https://example.com" rel="nofollow noopener" target="_blank">'
        "Example</a>"
    )


def test_compliant_anchor_is_byte_for_byte_unchanged():
    html = '<a target="_blank" href="https://example.com" rel="noreferrer">Example</a>'
    assert rewrite_links(html, SITE_URL) == html


def test_single_quoted_attributes_are_supported():
    html = "<a href='https://example.com'>Example</a>"
    assert rewrite_links(html, SITE_URL) == (
        "<a href='https://example.com' target='_blank' rel='noopener'>Example</a>"
    )
