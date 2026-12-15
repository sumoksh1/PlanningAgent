"""Command-line loop (steps 3-6: streaming, memory, planning, approvals).

LangGraph concept — streaming: `agent.stream(...)` runs the same graph as
`invoke`, but yields results while it runs. We ask for two stream modes:
  - "messages": the model's output in small pieces as Gemini writes it
    -> we print the text pieces live (word by word).
  - "updates": what each node added to the state, right after it finishes
    -> we print ACTION when the model node asks for tools, and OBSERVATION
       when the tools node returns.
Each item arrives as (mode, data), so we can tell which mode it came from.
"""

import uuid

from langchain.messages import AIMessageChunk, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from agent.agent import build_agent
from agent.config import RECURSION_LIMIT
from agent.memory import all_memories, open_store
from agent.planner import build_planner

# How much of each tool result to print. Large enough to show full search
# results, so you can check where the model's facts came from.
TRACE_CHARS = 4000

HELP = (
    "Commands: /new = start a new conversation, /history = this conversation's messages, "
    "/memories = saved long-term memories, /plan <request> = plan and execute, "
    "/graph = show the graphs, exit = quit."
)


class StreamPrinter:
    """Prints stream events live: model text as it arrives, then ACTION /
    OBSERVATION lines when the model and tools nodes finish."""

    def __init__(self):
        self.printing_text = False  # are we in the middle of printing model text?

    def handle(self, mode, data):
        if mode == "messages":
            piece, meta = data
            # Only text from a "model" node. ("messages" also repeats tool
            # results, and streams the JSON of structured-output calls such
            # as memory extraction and planning, which we don't want on screen.)
            if meta["langgraph_node"] == "model" and isinstance(piece, AIMessageChunk) and piece.text:
                if not self.printing_text:
                    print(f"\n[{meta['langgraph_node']}] ", end="")
                    self.printing_text = True
                print(piece.text, end="", flush=True)

        elif mode == "updates":
            for node, update in data.items():
                if not isinstance(update, dict):
                    continue
                for msg in update.get("messages", []):
                    if getattr(msg, "tool_calls", None):
                        for call in msg.tool_calls:
                            print(f"\n[{node}] ACTION: {call['name']}  args={call['args']}")
                    elif isinstance(msg, ToolMessage):
                        label = "OBSERVATION (error)" if msg.status == "error" else "OBSERVATION"
                        print(f"\n[{node}] {label}:\n{str(msg.content)[:TRACE_CHARS]}")
            if self.printing_text:
                print()  # end the line of streamed text
                self.printing_text = False


def ask_human(request: dict) -> str:
    """Show a paused tool call and ask for approval."""
    print(f"\n[approval] {request['tool']}  args={request['args']}")
    try:
        reply = input("Allow? (y/n): ").strip().lower()
    except EOFError:
        reply = "n"
    return "approve" if reply in ("y", "yes") else "reject"


def run_graph(graph, graph_input, config, subgraphs=False):
    """Stream a graph, printing live, and handle approval pauses.

    If the graph pauses (interrupt), the stream ends with an "__interrupt__"
    update. We ask the human, then stream again with Command(resume=...):
    same graph, same thread_id, so it continues from where it paused.
    The loop repeats until a run finishes with no pause.

    With subgraphs=True, items are (namespace, mode, data); namespace is ()
    for the outer graph and non-empty for events from inside a subgraph.
    """
    printer = StreamPrinter()
    while True:
        pending = {}  # interrupt id -> what it asks about
        for item in graph.stream(
            graph_input, config=config, stream_mode=["updates", "messages"], subgraphs=subgraphs
        ):
            namespace, mode, data = item if subgraphs else ((), *item)
            if mode == "updates" and "__interrupt__" in data:
                for pause in data["__interrupt__"]:
                    pending[pause.id] = pause.value
                continue
            if subgraphs and not namespace:
                continue  # the planner's own nodes print their progress themselves
            printer.handle(mode, data)
        if not pending:
            return
        # One answer per pause, matched by id (the model may ask for two
        # risky tools at once).
        graph_input = Command(resume={pause_id: ask_human(value) for pause_id, value in pending.items()})


def run_streaming(agent, request, config):
    """Direct mode: run one request through the ReAct agent."""
    run_graph(agent, {"messages": [{"role": "user", "content": request}]}, config)


def run_plan(planner, request):
    """Plan mode: run the planner graph on its own new thread.

    subgraphs=True also streams events from INSIDE the task agent, so you see
    each task's tool calls live.
    """
    run_graph(planner, {"request": request, "results": []}, new_thread_config(), subgraphs=True)


def new_thread_config():
    """A config pointing at a brand-new thread = a blank conversation."""
    return {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": RECURSION_LIMIT}


def saved_messages(agent, config):
    """Read the thread's saved state from the checkpointer, without running the graph."""
    return agent.get_state(config).values.get("messages", [])


def print_history(messages):
    if not messages:
        print("\n(no messages in this conversation yet)")
        return
    print(f"\n========== HISTORY: {len(messages)} messages ==========")
    for msg in messages:
        if isinstance(msg, HumanMessage):
            who, text = "You", msg.text
        elif isinstance(msg, ToolMessage):
            who, text = f"Tool {msg.name}", str(msg.content)
        elif msg.tool_calls:
            who, text = "Agent", "calls " + ", ".join(c["name"] for c in msg.tool_calls)
        else:
            who, text = "Agent", msg.text
        text = " ".join(text.split())  # flatten newlines
        print(f"- {who}: {text[:80]}{'…' if len(text) > 80 else ''}")


def print_memories(store):
    items = all_memories(store)
    if not items:
        print("\n(no long-term memories saved)")
        return
    print(f"\n========== LONG-TERM MEMORIES: {len(items)} ==========")
    for item in items:
        print(f"- [{item.key}] {item.value['fact']}  (saved {item.created_at:%Y-%m-%d %H:%M})")


def main():
    store = open_store()
    agent = build_agent(store)
    planner = build_planner(store)
    config = new_thread_config()
    print("Agent ready. " + HELP)

    while True:
        request = input("\nYou: ").strip()
        if request.lower() in ("exit", "quit"):
            break
        if not request:
            continue
        if request == "/new":
            config = new_thread_config()
            print("\nStarted a new conversation. (The old one is still in the checkpointer, just not used.)")
            continue
        if request == "/memories":
            print_memories(store)
            continue
        if request == "/graph":
            # LangGraph can describe a compiled graph as a Mermaid diagram
            # (paste it into https://mermaid.live to see it drawn).
            print("\n========== PLANNER GRAPH ==========")
            print(planner.get_graph().draw_mermaid())
            print("========== AGENT GRAPH ==========")
            print(agent.get_graph().draw_mermaid())
            continue
        if request.startswith("/plan"):
            plan_request = request.removeprefix("/plan").strip()
            if not plan_request:
                print("\nUsage: /plan <request>")
                continue
            try:
                run_plan(planner, plan_request)
            except Exception as e:
                print(f"\nPLANNING ERROR: {type(e).__name__}: {e}")
            continue
        if request == "/history":
            print_history(saved_messages(agent, config))
            continue

        try:
            # Same thread_id each time -> the checkpointer loads the earlier
            # messages and the graph appends this one to them.
            run_streaming(agent, request, config)
        except Exception as e:
            reason = "step limit reached before a final answer" if isinstance(e, GraphRecursionError) else f"{type(e).__name__}: {e}"
            print(f"\nAGENT ERROR: {reason}")
            # A run that stopped halfway can leave the saved conversation in a
            # broken state (e.g. a tool call with no result), so start fresh.
            config = new_thread_config()
            print("Started a new conversation to recover. Earlier messages are no longer used.")


if __name__ == "__main__":
    main()
