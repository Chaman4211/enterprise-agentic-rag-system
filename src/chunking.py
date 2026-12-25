"""Document chunking and embedding-text preparation utilities."""

import re
from typing import Any

DEFAULT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40


def _extract_markdown_paper_title(text: str) -> str | None:
    """Extract a clearly marked Markdown title near the start of raw text."""
    if not isinstance(text, str) or not text.strip():
        return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    limit = min(len(lines), 15)

    for index, line in enumerate(lines[:limit]):
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

        if line == "#":
            if index + 1 >= limit:
                return None
            title_parts = [lines[index + 1]]
            heading_level = 1
            next_index = index + 2
        elif heading_match:
            heading_level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()

            numbered_title = re.match(
                r"^0(?:\.\d+)+\s+(.+)$",
                heading_text,
            )
            if numbered_title:
                heading_text = numbered_title.group(1).strip()
            elif re.match(r"^\d{1,2}(?:\.\d+)*\s+", heading_text):
                continue

            title_parts = [heading_text]
            next_index = index + 1
        else:
            continue

        if _looks_like_publication_metadata(title_parts[0]):
            if next_index >= limit:
                continue
            title_parts = [lines[next_index]]
            next_index += 1

        while next_index < limit:
            continuation = lines[next_index]
            continuation_match = re.match(
                r"^(#{1,6})\s+(.+)$",
                continuation,
            )

            if continuation_match:
                if len(continuation_match.group(1)) != heading_level:
                    break
                continuation_text = continuation_match.group(2).strip()
                if re.match(r"^\d+(?:\.\d+)*\s+", continuation_text):
                    break
                title_parts.append(continuation_text)
                next_index += 1
                continue

            if _is_footnoted_author_line(continuation):
                break

            if _is_contextual_author_boundary(lines, next_index):
                break

            if _contains_email_address(continuation) or _looks_like_author_line(
                continuation
            ):
                break

            if _has_title_footnote_marker(continuation):
                title_parts.append(continuation)
                break

            if continuation[:1].islower():
                if next_index + 1 < limit and _contains_email_address(
                    lines[next_index + 1]
                ):
                    break

                title_parts.append(continuation)
                next_index += 1
                continue

            if next_index + 1 < limit and _looks_like_author_line(
                lines[next_index + 1]
            ):
                title_parts.append(continuation)
                break

            break

        title = " ".join(part for part in title_parts if part)
        title = _clean_title(title)
        if _is_valid_title(title):
            return title

    return None


def extract_paper_title(text: str) -> str | None:
    """Extract a paper title from Markdown or a plain-text opening block."""
    if not isinstance(text, str) or not text.strip():
        return None

    title = _extract_markdown_paper_title(text)
    if title:
        return title

    return _extract_plain_text_paper_title(text)


def _extract_plain_text_paper_title(text: str) -> str | None:
    """Extract a title from a recognizable plain-text document header."""
    lines = text.splitlines()
    start = 0
    skipped_report_identifier = False

    while start < len(lines):
        line = lines[start].strip()
        if not line:
            start += 1
            continue
        if _looks_like_report_identifier(line):
            skipped_report_identifier = True
            start += 1
            continue
        break

    if start >= len(lines):
        return None

    first_line = lines[start].strip()
    if first_line.startswith("#") or first_line.startswith("§"):
        return None

    title_parts: list[str] = []
    stopped_at_blank = False
    numbered_author_boundary = False
    inline_presentation_note = False

    for line_index in range(start, len(lines)):
        line = lines[line_index].strip()

        if not line:
            stopped_at_blank = True
            break

        if _is_plain_text_author_boundary(line) or _is_contextual_author_boundary(
            lines, line_index
        ):
            numbered_author_boundary = _is_numbered_author_line(line)
            break

        if re.search(
            r"111\s*(?:Talk given|Presented at|Contribution to)\b",
            line,
            re.IGNORECASE,
        ):
            title_parts.append(_clean_plain_text_title_line(line))
            inline_presentation_note = True
            break

        title_parts.append(line)

    if not title_parts:
        return None

    has_structural_evidence = (
        skipped_report_identifier
        or len(title_parts) > 1
        or stopped_at_blank
        or numbered_author_boundary
        or inline_presentation_note
    )
    if not has_structural_evidence:
        return None

    title = _clean_title(" ".join(title_parts))
    return title if _is_valid_title(title) else None


def _looks_like_report_identifier(line: str) -> bool:
    """Identify report codes, dates, and institutional document identifiers."""
    value = re.sub(r"[‐‑‒–—−]", "-", line.strip())

    patterns = (
        r"[A-Z]{2,}(?:-[A-Z0-9]+)+",
        r"[A-Z]{2,}-[A-Z]{2,}\s+\d+(?:\s+[A-Z][a-z]+\s+\d{4})?",
        r"[A-Z]{2,}/\d{2,4}/\d+",
        r"[A-Z]{2,}\d{2,4}-\d+",
        r"[A-Z]{2,}\s+\d{2,4}-\d+",
        r"[A-Z]{2,}\s+\d{2,4}\s+\d+",
        r"\d{4}\.\d{4,5}(?:\s+\[[a-z-]+\])?",
        r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}",
        r"\d{4}-\d{2,4}",
        r"\d{4}-\d{2}-\d{2}",
        r"\d{1,2}\.\d{2}\.\d{4}",
    )

    return any(re.fullmatch(pattern, value) for pattern in patterns)


def _is_plain_text_author_boundary(line: str) -> bool:
    """Identify author names, affiliations, and section headings."""
    heading = re.sub(r"^#+\s*", "", line).strip().casefold()

    if heading in {"abstract", "abstract:", "introduction", "1 introduction"}:
        return True

    lowered = line.casefold()
    if lowered.startswith(("file:", "abstract:", "dedicated to ")):
        return True

    if "e-mail address" in lowered or "email address" in lowered:
        return True

    if _contains_email_address(line):
        return True

    if _looks_like_author_line(line) or _is_numbered_author_line(line):
        return True

    return _looks_like_publication_metadata(line)


def _is_contextual_author_boundary(lines: list[str], index: int) -> bool:
    """Recognize a two-part author name when followed by affiliation evidence."""
    line = lines[index].strip()
    name_token = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+"

    if not re.fullmatch(rf"{name_token}\s+{name_token}", line):
        return False

    next_index = index + 1
    if next_index >= len(lines):
        return False

    following_line = lines[next_index].strip()
    if not following_line:
        return False

    return (
        _contains_email_address(following_line)
        or _looks_like_author_line(following_line)
        or _is_numbered_author_line(following_line)
    )


def _is_numbered_author_line(line: str) -> bool:
    """Recognize author names followed by arXiv-style numbered footnotes."""
    match = re.match(r"^(.*?)111(.*)$", line)
    if not match:
        return False

    name = match.group(1).strip()
    suffix = match.group(2).strip().casefold()
    tokens = name.split()

    if not 2 <= len(tokens) <= 4:
        return False

    for token in tokens:
        cleaned = token.strip(".,'’")
        if not cleaned or not cleaned[0].isupper():
            return False

    author_suffixes = (
        "supported",
        "partially",
        "corresponding author",
        "and ",
    )
    return any(suffix.startswith(value) for value in author_suffixes)


def _clean_plain_text_title_line(line: str) -> str:
    """Remove inline presentation notes and LaTeX title footnote markers."""
    line = re.sub(
        r"111\s*(?=(?:Talk given|Presented at|Contribution to)\b).*$",
        "",
        line,
        flags=re.IGNORECASE,
    )
    line = re.split(r"\\star", line, maxsplit=1)[0]
    return line.strip()


def _has_title_footnote_marker(text: str) -> bool:
    return any(
        marker in text
        for marker in ("111", "††thanks:", "†thanks:", "\\thanks{", "\\thanks ")
    )


def _is_footnoted_author_line(text: str) -> bool:
    markers = ("111",)

    for marker in markers:
        if marker not in text:
            continue

        prefix, suffix = text.split(marker, 1)
        prefix = prefix.strip()
        suffix = suffix.strip().casefold()

        if not prefix:
            continue

        support_phrases = (
            "partially supported",
            "supported in part",
            "supported by",
            "corresponding author",
        )

        if any(phrase in suffix for phrase in support_phrases):
            name_pattern = (
                r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+"
                r"(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+){1,3}$"
            )

            if re.match(name_pattern, prefix):
                return True

    return False


def _looks_like_author_line(text: str) -> bool:
    if _contains_email_address(text):
        return True

    lowered = text.casefold()

    author_markers = (
        "university",
        "department",
        "laboratory",
        "institute",
        "institut",
        "college",
        "observatory",
        "research center",
        "research centre",
        "c.n.r.s.",
        "http://",
        "https://",
        "www.",
        "e-mail:",
        "email:",
    )

    if any(marker in lowered for marker in author_markers):
        return True

    name_token = r"[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+"

    # Comma-separated full-name author lists.
    if re.match(
        rf"^{name_token}\s+{name_token},\s*{name_token}",
        text,
    ):
        return True

    # Full names followed by institutional affiliation labels.
    if re.match(
        rf"^{name_token}\s+{name_token}\s+[a-z](?:,[a-z])?\s*,",
        text,
    ):
        return True

    # Initial-based author names, including comma-separated author lists.
    if re.match(
        r"^(?:[A-Z]\.\s*){1,3}[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+",
        text,
    ):
        return (
            "," in text
            or bool(re.search(r"\d", text))
            or bool(re.search(r"\band\b", text))
        )

    # Names written with space-separated initials, e.g. D J Aldous.
    return bool(re.match(r"^(?:[A-Z]\s+){1,2}[A-Z][a-z]", text))


def _looks_like_publication_metadata(text: str) -> bool:
    lowered = text.casefold()
    return "published" in lowered and bool(re.search(r"published.{0,150}in", lowered))


def _clean_title(title: str) -> str:
    title_match = re.search(
        r"111(?=\s*(?i:authors?\b|partially supported\b|"
        r"supported in part\b|supported by\b|corresponding author\b|"
        r"a preliminary version\b|preliminary version\b)|"
        r"[A-Z][A-Za-z.'’ -]+,\s*[A-Z](?:\.[A-Z]){1,3}\.?|"
        r"[A-Z][a-z]+(?:\s+[A-Z][A-Za-z.'’-]+)+)",
        title,
    )
    if title_match and title_match.start() > 0:
        title = title[: title_match.start()]

    for marker in ("††thanks:", "†thanks:", "\\thanks{", "\\thanks "):
        title = title.split(marker, 1)[0]

    return title.strip()


def _contains_email_address(text: str) -> bool:
    return bool(
        re.search(
            r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            text,
            re.IGNORECASE,
        )
    )


def _is_valid_title(title: str) -> bool:
    """Reject obvious metadata and formatting residue without over-filtering."""
    if not title or len(title) > 300:
        return False

    normalized = title.strip().casefold().rstrip(".:").strip()

    if normalized in {
        "abstract",
        "contents",
        "introduction",
        "0pt",
        "figuret",
    }:
        return False

    if re.fullmatch(r"\d+(?:\.\d+)*", normalized):
        return False

    if re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", normalized):
        return False

    if re.fullmatch(r"[\W_]+", normalized):
        return False

    invalid_markers = (
        "institutetext",
        "documentclass",
        "usepackage",
    )

    if any(marker in normalized for marker in invalid_markers):
        return False

    return not _contains_email_address(title) and not title.startswith("\\")


def resolve_paper_title(text: str, existing_title: Any = None) -> str | None:
    """Prefer an existing corpus title and extract one only as a fallback."""
    if isinstance(existing_title, str) and existing_title.strip():
        return existing_title.strip()

    return extract_paper_title(text)


def prepare_embedding_text(text: str, title: str | None = None) -> str:
    """Prepare a document chunk's text for embedding generation."""
    if not title or not title.strip():
        return text
    return f"Title: {title.strip()} | {text}"


def chunk_text(
    text: str,
    tokenizer: Any,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """
    Split text into overlapping token-aware chunks.

    Character offsets preserve the original text instead of decoding
    token IDs, which helps retain formulas and punctuation.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    if not isinstance(text, str) or not text.strip():
        return []

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )

    offsets = encoded["offset_mapping"]

    if not offsets:
        return []

    chunks: list[dict[str, str | int]] = []
    stride = chunk_size - chunk_overlap

    for start in range(0, len(offsets), stride):
        end = min(start + chunk_size, len(offsets))

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        chunk = text[char_start:char_end]

        if chunk.strip():
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "text": chunk,
                    "token_count": end - start,
                    "start_token": start,
                    "end_token": end,
                }
            )

        if end == len(offsets):
            break

    return chunks
