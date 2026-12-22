"""Document chunking and embedding-text preparation utilities."""

import re
from typing import Any

DEFAULT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40


def extract_paper_title(text: str) -> str | None:
    """Extract a clearly marked Markdown title near the start of raw text."""
    if not isinstance(text, str) or not text.strip():
        return None

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    limit = min(len(lines), 15)

    for index, line in enumerate(lines[:limit]):
        if line == "#":
            if index + 1 >= limit:
                return None

            title_parts = [lines[index + 1]]
            next_index = index + 2
        elif line.startswith("# "):
            title_parts = [line[2:].strip()]
            next_index = index + 1
        else:
            continue

        if _looks_like_publication_metadata(title_parts[0]) and next_index < limit:
            title_parts = [lines[next_index]]
            next_index += 1

        while next_index < limit:
            continuation = lines[next_index]

            if continuation.startswith("# "):
                title_parts.append(continuation[2:].strip())
                next_index += 1
                continue

            if _is_footnoted_author_line(continuation):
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
        return title if _is_valid_title(title) else None

    return None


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
    if re.match(r"^(?:[A-Z]\s+){1,2}[A-Z][a-z]", text):
        return True

    # Two-part personal names, e.g. Michael Efroimsky.
    if re.fullmatch(
        rf"{name_token}\s+{name_token}",
        text.strip(),
    ):
        return True

    # LaTeX-formatted author names with institution superscripts.
    return bool(
        "$" in text
        and re.search(r"\band\b", text)
        and re.search(r"\$.*\$.*\$.*\$", text)
    )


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
    if not title or len(title) > 300:
        return False

    normalized = title.strip().casefold().rstrip(".:")
    if normalized in {"abstract", "contents", "introduction"}:
        return False

    invalid_markers = (
        "institutetext",
        "documentclass",
        "usepackage",
    )

    if any(marker in title.casefold() for marker in invalid_markers):
        return False

    return not _contains_email_address(title) and not title.startswith("\\")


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
