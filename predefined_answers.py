# Predefined question-answer pairs.
# Questions are matched case-insensitively and stripped of extra whitespace.

PREDEFINED_QA = {
    "what is data intensive computing": (
        "Data intensive computing refers to computational systems that handle large volumes of data. "
        "It focuses on processing, storing, and analyzing massive datasets efficiently using distributed "
        "systems, parallel processing, and scalable storage solutions."
    ),
    "what are it's key components": (
        "The key components of data intensive computing include data storage systems, distributed computing "
        "frameworks, data processing engines, and networking infrastructure that supports large-scale data transfer."
    ),
    "summarize the document": (
        "This document provides an overview of data intensive computing, highlighting its importance in handling "
        "large datasets. It discusses core concepts such as distributed systems, scalability, data storage, "
        "and real-time processing."
    ),
}


def get_predefined_answer(query: str) -> str | None:
    """
    Return a predefined answer if the query matches a known question.
    Matching is case-insensitive and ignores leading/trailing whitespace.
    Returns None if no match found.
    """
    normalized = query.strip().lower().rstrip("?")
    return PREDEFINED_QA.get(normalized)
