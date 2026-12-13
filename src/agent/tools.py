"""The agent's tools.

LangGraph concept — tools: `@tool` reads each function's name, type hints
and docstring and builds the schema the model sees. No hand-written
declarations or registry needed; the agent just gets a list of these.
"""

import ast
import operator

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain.tools import ToolRuntime, tool

from agent.config import WORKSPACE
from agent.memory import NAMESPACE, all_memories

# ---------- calculator (safe: parses the expression, never eval()s it) ----------

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPONENT = 1000  # stops things like 9**9**9 from hanging the program


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent too large (max {_MAX_EXPONENT}).")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only numbers and + - * / // % ** and parentheses are allowed.")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. '(3 + 4) * 2 ** 3'.

    Use for: arithmetic with real numbers you already have.
    Do not use for: counting words or items, code, functions or text.
    Only numbers, + - * / // % ** and parentheses are accepted.
    """
    return str(_evaluate(ast.parse(expression, mode="eval").body))


# ---------- web ----------


@tool
def web_search(query: str) -> list[dict]:
    """Search the web. Returns up to 5 results with title, url and snippet.

    Use for: current or external facts you do not know.
    Do not use for: questions about this program, its files or its tools.
    Snippets are short and may be outdated: use fetch_page on a result
    when you need the exact figure.
    """
    return [
        {"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")}
        for r in DDGS().text(query, max_results=5)
    ]


@tool
def fetch_page(url: str) -> str:
    """Fetch an http(s) web page and return its readable text (first 5000 characters).

    Use for: reading a specific page, e.g. a URL from web_search or the user.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "nav", "header", "footer"]):
        element.decompose()
    return soup.get_text(separator=" ", strip=True)[:5000]


# ---------- workspace files ----------


def _workspace_path(path: str):
    full = (WORKSPACE / path).resolve()
    if not full.is_relative_to(WORKSPACE):
        raise PermissionError(
            "Access outside the workspace folder is not allowed. This is a "
            "permanent restriction: do not try other paths."
        )
    return full


@tool
def read_file(path: str) -> str:
    """Read a text file from the workspace folder (first 20000 characters).

    The path is relative to the workspace folder, e.g. 'notes/a.md'.
    Files outside the workspace cannot be read.
    """
    full = _workspace_path(path)
    if not full.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return full.read_text(encoding="utf-8")[:20000]


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file in the workspace folder.

    The path is relative to the workspace folder, e.g. 'notes/a.md'.
    Only write when the user asks for a file to be saved.
    """
    full = _workspace_path(path)
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")
    return f"Saved {path}"


# ---------- long-term memory ----------
# `runtime: ToolRuntime` is filled in by the agent when the tool runs, and is
# hidden from the model's view of the tool. runtime.store is the Store we
# passed to create_agent, so tools reach memory without any globals.


@tool
def find_memory(keyword: str, runtime: ToolRuntime) -> list[dict]:
    """Search saved long-term memories about the user for a keyword.

    Returns each match's id and fact. Use when the user asks what you
    remember, or to find a memory's id before deleting it.
    """
    keyword = keyword.lower()
    return [
        {"id": item.key, "fact": item.value["fact"]}
        for item in all_memories(runtime.store)
        if keyword in item.value["fact"].lower()
    ]


@tool
def delete_memory(memory_id: str, runtime: ToolRuntime) -> str:
    """Delete one saved long-term memory by its id (get the id from find_memory).

    Only use when the user asks you to forget something.
    """
    if runtime.store.get(NAMESPACE, memory_id) is None:
        raise ValueError(f"No memory with id {memory_id}. Use find_memory to get ids.")
    runtime.store.delete(NAMESPACE, memory_id)
    return f"Deleted memory {memory_id}."


TOOLS = [calculator, web_search, fetch_page, read_file, write_file, find_memory, delete_memory]
