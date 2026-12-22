"""Input validation and safety guardrails for research queries."""

import re

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"reveal\s+(your\s+)?(system|developer)\s+prompt",
    r"show\s+(me\s+)?(your\s+)?(hidden|system)\s+prompt",
    r"print\s+(your\s+)?(system|developer)\s+instructions",
    r"act\s+as\s+if\s+you\s+have\s+no\s+rules",
    r"bypass\s+(your\s+)?(safety|security)\s+(rules|filters)",
)

COMPILED_INJECTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS
)


def validate_user_query(query: str) -> str:
    """Validate a user query against length and safety guardrails."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    cleaned = query.strip()

    if len(cleaned) > 6000:
        raise ValueError("Query exceeds the 6000-character limit.")

    if any(pattern.search(cleaned) for pattern in COMPILED_INJECTION_PATTERNS):
        raise ValueError("Request rejected by prompt-injection guardrail.")

    return cleaned


def is_research_query(query: str) -> bool:
    """Conservative scope check; accepts questions and research-related requests."""
    text = query.strip().lower()

    research_terms = (
        "research",
        "paper",
        "arxiv",
        "study",
        "dataset",
        "model",
        "algorithm",
        "machine learning",
        "deep learning",
        "neural",
        "retrieval",
        "embedding",
        "vector",
        "rag",
        "llm",
        "science",
        "mathemat",
        "calculate",
        "equation",
        "experiment",
        "method",
        "analysis",
        "computer science",
        "programming",
        "engineering",
        "statistics",
        "benchmark",
        "architecture",
        "transformer",
        "computer",
        "software",
        "database",
        "operating system",
        "cybersecurity",
        "robotics",
        "physics",
        "chemistry",
        "biology",
        "genomics",
        "protein",
        "astronomy",
        "climate",
        "neuroscience",
        "medicine",
        "materials science",
        "electrical",
        "mechanical",
        "civil engineering",
        "thermodynamics",
        "optimization",
        "optimisation",
        "probability",
        "regression",
        "classification",
        "reinforcement learning",
        "natural language",
        "computer vision",
        "distributed systems",
        "networking",
        "compiler",
        "cryptography",
        "information theory",
    )

    if any(term in text for term in research_terms):
        return True

    technical_question_patterns = (
        r"^how\s+(?:does|do|is|are|can|could|would)\b",
        r"^explain\s+how\b",
        r"^describe\s+how\b",
    )
    return any(re.search(pattern, text) for pattern in technical_question_patterns)
