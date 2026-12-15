"""Plan-and-execute: our own graph, with the ReAct agent as a subgraph.

    START -> plan -> execute_task --(more tasks, no failure?)--> execute_task
                          |
                          +--(otherwise)--> finish -> END

LangGraph concepts used here:
  - StateGraph(PlanState): a graph whose state is OUR typed dict, not just
    "messages". Each node gets the state and returns only the keys it changes.
  - Reducer: `results` is Annotated with operator.add, so a node returning
    {"results": [x]} APPENDS x instead of replacing the list.
  - add_edge: fixed "always go here next" connections.
  - add_conditional_edges: a function reads the state and names the next node.
  - Subgraph: execute_task calls the compiled ReAct agent like a function.
  - compile(store=...): makes the graph runnable; nodes reach the store
    through their `runtime` argument.
"""

import operator
from typing import Annotated, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agent.agent import build_agent, extract_and_save, make_model

PLAN_PROMPT = """You are a task planner.
Break the user's request into 3 to 6 small, clear, actionable tasks, in
execution order. Each task should have a clear outcome. Make sure the final
task completes the requested deliverable, if any.

USER REQUEST:
{request}"""

TASK_PROMPT = """ORIGINAL USER REQUEST:
{request}

COMPLETE PLAN:
{plan}

CURRENT TASK ({number} of {total}):
{task}

RESULTS FROM PREVIOUS TASKS:
{previous}

INSTRUCTIONS:
Focus on completing the CURRENT TASK only, using tools when necessary.
Build on the previous results and do not repeat completed work.
Do not claim completion unless the work has actually been performed.
Finish with a concise summary of what you accomplished."""


class Plan(BaseModel):
    tasks: list[str] = Field(description="3 to 6 tasks, in execution order")


class PlanState(TypedDict):
    request: str  # the user's original request
    tasks: list[str]  # set by the plan node
    current: int  # index of the next task to run
    results: Annotated[list[dict], operator.add]  # one {task, status, result} per task run
    failed: bool  # did a task fail? (then the rest are skipped)


def build_planner(store):
    planner_model = make_model().with_structured_output(Plan)
    task_agent = build_agent(store, for_tasks=True)

    # ---------- nodes ----------

    def plan(state: PlanState) -> dict:
        result = planner_model.invoke(PLAN_PROMPT.format(request=state["request"]))
        if not result or not result.tasks:
            raise ValueError("The model did not return a usable plan.")
        print("\n========== PLAN ==========")
        for i, task in enumerate(result.tasks, start=1):
            print(f"{i}. {task}")
        return {"tasks": result.tasks, "current": 0, "failed": False}

    def execute_task(state: PlanState) -> dict:
        index, tasks = state["current"], state["tasks"]
        task = tasks[index]
        # Note: after an approval pause, this node runs again from the top,
        # so this header prints a second time. The task agent inside resumes
        # where it paused (it does not redo its earlier steps).
        print(f"\n========== TASK {index + 1}/{len(tasks)}: {task} ==========")
        previous = "\n\n".join(f"TASK: {r['task']}\nRESULT: {r['result']}" for r in state["results"])
        prompt = TASK_PROMPT.format(
            request=state["request"],
            plan="\n".join(f"{i}. {t}" for i, t in enumerate(tasks, start=1)),
            number=index + 1,
            total=len(tasks),
            task=task,
            previous=previous or "No previous tasks completed.",
        )
        try:
            # The subgraph: a whole ReAct agent run, from inside this node.
            output = task_agent.invoke({"messages": [{"role": "user", "content": prompt}]})
            entry = {"task": task, "status": "completed", "result": output["messages"][-1].text}
        except Exception as e:
            reason = "step limit reached" if isinstance(e, GraphRecursionError) else f"{type(e).__name__}: {e}"
            entry = {"task": task, "status": "failed", "result": reason}
        print(f"\n[task {index + 1}] {entry['status'].upper()}")
        # `results` has a reducer, so this list is APPENDED to the existing one.
        return {"results": [entry], "current": index + 1, "failed": entry["status"] == "failed"}

    def finish(state: PlanState, runtime: Runtime) -> dict:
        print("\n========== TASK RESULTS ==========")
        for r in state["results"]:
            print(f"\nTASK: {r['task']}\nRESULT: {r['result']}")
        print("\n========== PLAN STATUS ==========")
        for r in state["results"]:
            print(f"{r['status'].upper()}: {r['task']}")
        for task in state["tasks"][len(state["results"]):]:
            print(f"SKIPPED: {task}")
        # Save long-term memories once, from the original request only.
        extract_and_save(runtime.store, state["request"])
        return {}

    # ---------- routing ----------

    def next_step(state: PlanState) -> str:
        if state["failed"] or state["current"] >= len(state["tasks"]):
            return "finish"
        return "execute_task"

    # ---------- wiring ----------

    graph = StateGraph(PlanState)
    graph.add_node("plan", plan)
    graph.add_node("execute_task", execute_task)
    graph.add_node("finish", finish)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute_task")
    graph.add_conditional_edges("execute_task", next_step, ["execute_task", "finish"])
    graph.add_edge("finish", END)
    # The checkpointer lets the planner pause (interrupt) inside a task and
    # resume later. Each /plan run uses its own thread_id.
    return graph.compile(store=store, checkpointer=InMemorySaver(), name="planner")
