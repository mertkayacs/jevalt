import html
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

ANCHOR_RE = re.compile(r"<a\b[^>]*>", re.IGNORECASE)
DOCUMENT_EXTENSIONS = (".pdf", ".bib", ".zip", ".docx", ".pptx", ".xlsx")


class _AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.attributes = {}

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            self.attributes = {
                name.lower(): value for name, value in attrs if value is not None
            }


def _quote_style(anchor):
    match = re.search(r"""(?:^|\s)[\w:-]+\s*=\s*(["'])""", anchor)
    return match.group(1) if match else '"'


def _replace_attribute(anchor, name, value):
    pattern = re.compile(
        rf"""(\s{re.escape(name)}\s*=\s*)(["'])[^"']*\2""",
        re.IGNORECASE,
    )
    replacement = rf"\1{_quote_style(anchor)}{value}{_quote_style(anchor)}"
    updated, count = pattern.subn(replacement, anchor, count=1)
    return updated if count else anchor


def _append_attribute(anchor, name, value):
    quote = _quote_style(anchor)
    return anchor[:-1] + f" {name}={quote}{value}{quote}>"


def _append_rel_noopener(anchor, rel):
    tokens = rel.split()
    if "noopener" not in (token.lower() for token in tokens):
        rel = f"{rel} noopener".strip()
    pattern = re.compile(
        r"""(\srel\s*=\s*)(["'])[^"']*\2""",
        re.IGNORECASE,
    )
    quote = _quote_style(anchor)
    replacement = rf"\1{quote}{rel}{quote}"
    updated, count = pattern.subn(replacement, anchor, count=1)
    if count:
        return updated
    return _append_attribute(anchor, "rel", rel)


def _is_inside_site(href, site_url):
    parsed_href = urlsplit(html.unescape(href))
    parsed_site = urlsplit(html.unescape(site_url))
    if parsed_href.scheme.lower() not in ("http", "https"):
        return False
    if parsed_href.netloc.lower() != parsed_site.netloc.lower():
        return False
    site_path = parsed_site.path or "/"
    href_path = parsed_href.path or "/"
    return href_path == site_path.rstrip("/") or href_path.startswith(site_path)


def _is_external(href, site_url):
    parsed = urlsplit(html.unescape(href))
    return parsed.scheme.lower() in ("http", "https") and not _is_inside_site(
        href, site_url
    )


def _is_document(href):
    parsed = urlsplit(html.unescape(href))
    return parsed.path.lower().endswith(DOCUMENT_EXTENSIONS)


def rewrite_links(html_text, site_url):
    def rewrite_anchor(match):
        anchor = match.group(0)
        parser = _AnchorParser()
        parser.feed(anchor)
        href = parser.attributes.get("href")
        if href is None or not (_is_external(href, site_url) or _is_document(href)):
            return anchor

        target = parser.attributes.get("target")
        rel = parser.attributes.get("rel")
        if target and target.lower() == "_blank":
            rel_tokens = rel.lower().split() if rel else []
            if "noopener" in rel_tokens or "noreferrer" in rel_tokens:
                return anchor

        updated = anchor
        if target:
            updated = _replace_attribute(updated, "target", "_blank")
        else:
            updated = _append_attribute(updated, "target", "_blank")

        rel_value = rel or ""
        updated = _append_rel_noopener(updated, rel_value)
        return updated

    return ANCHOR_RE.sub(rewrite_anchor, html_text)


def on_post_page(output, page, config):
    return rewrite_links(output, config["site_url"])


def on_post_template(output_content, template_name, config):
    if template_name.endswith(".html"):
        return rewrite_links(output_content, config["site_url"])
    return output_content
