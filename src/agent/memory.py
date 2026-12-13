"""Long-term memory, kept in a LangGraph Store.

LangGraph concept — Store: a key-value store shared by ALL threads (unlike the
checkpointer, which saves one conversation per thread). Items live under a
namespace (a tuple, like a folder path), each with a key and a dict value:

    store.put(NAMESPACE, key, {"fact": "Name is Sam"})
    store.get(NAMESPACE, key)
    store.search(NAMESPACE)          # list items in the namespace
    store.delete(NAMESPACE, key)

SqliteStore saves them to a file, so they survive restarts.
"""

import hashlib
import re
import sqlite3

from langgraph.store.sqlite import SqliteStore

DB_PATH = "memory.db"
NAMESPACE = ("memories", "default_user")

_STOP_WORDS = {
    "what", "who", "where", "when", "why", "how", "is", "am", "are", "was",
    "the", "a", "an", "i", "my", "me", "do", "does", "did", "can", "you",
    "your", "tell", "about", "please", "and", "or", "of", "to", "in", "on",
    "for", "it", "this", "that", "which", "using", "use", "with", "be",
}


def open_store(path: str = DB_PATH) -> SqliteStore:
    # check_same_thread=False: the graph may run tools on other threads.
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()  # creates the tables the first time
    return store


def memory_key(fact: str) -> str:
    """Same fact (ignoring case and spacing) -> same key, so no duplicates."""
    normalised = " ".join(fact.lower().split())
    return hashlib.sha1(normalised.encode()).hexdigest()[:8]


def save_fact(store, fact: str) -> str | None:
    fact = fact.strip()
    if not fact:
        return None
    key = memory_key(fact)
    store.put(NAMESPACE, key, {"fact": fact})
    return key


def all_memories(store) -> list:
    """Every saved memory, oldest first. (search returns pages, so loop.)"""
    items, offset = [], 0
    while page := store.search(NAMESPACE, limit=100, offset=offset):
        items.extend(page)
        offset += len(page)
    return sorted(items, key=lambda item: item.created_at)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - _STOP_WORDS


def relevant_facts(store, query: str, limit: int = 5) -> list[str]:
    """Keyword matching, like Agent02: rank memories by shared words.

    Unlike Agent02 there is no "recent memories" fallback: if no word
    matches, nothing is recalled (the model can still use find_memory).
    """
    query_words = _words(query)
    if not query_words:
        return []
    scored = [(len(query_words & _words(item.value["fact"])), item) for item in all_memories(store)]
    matches = [item for score, item in sorted(scored, key=lambda s: -s[0]) if score > 0]
    return [item.value["fact"] for item in matches[:limit]]
