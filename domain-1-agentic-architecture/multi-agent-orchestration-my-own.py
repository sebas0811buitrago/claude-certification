from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import anthropic
from anthropic.types import (
    ContentBlock,
    MessageParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlock,
)
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[1] / ".env")

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def print_block(title: str, body: str) -> None:
    print()
    print(f"--- {title} ---")
    print(body)
    print("-" * (len(title) + 8))


# ---------- SPOKES (specialist agents) ----------
def run_spoke(system_prompt: str, user_task: str) -> str:
    """A spoke = a focused Claude call with its own system prompt."""
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_task}],
    )
    block = resp.content[0]
    if block.type != "text":
        raise RuntimeError(f"Expected text block, got {block.type}")
    return block.text


def research_spoke(task: str) -> str:
    print_block("research_spoke · task", task)
    result = run_spoke(
        "You are a research specialist. Return 3 concise factual bullets. be concise",
        task,
    )
    print_block("research_spoke · result", result)
    return result


def math_spoke(task: str) -> str:
    print_block("math_spoke · task", task)
    result = run_spoke(
        "You are a math expert. Solve the problem step by step and give a "
        "final numeric answer. Be concise.",
        task,
    )
    print_block("math_spoke · result", result)
    return result


SPOKES = {
    "research": research_spoke,
    "math": math_spoke,
}
# ---------- HUB (orchestrator) ----------
HUB_TOOLS: list[ToolParam] = [
    {
        "name": "delegate",
        "description": "Delegate a subtask to a specialist spoke agent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "spoke": {"type": "string", "enum": list(SPOKES.keys())},
                "task": {"type": "string", "description": "Self-contained subtask."},
            },
            "required": ["spoke", "task"],
        },
    }
]


HUB_SYSTEM_PROMPT = (
    "You are the HUB orchestrator. Break the user's request into subtasks and "
    "call `delegate` once per subtask, choosing the best spoke. After all "
    "spokes return, synthesize a final answer for the user."
)


def hub(prompt: str) -> list[ContentBlock]:
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]
    turn = 0

    while True:
        turn += 1
        print(f"\n[hub] thinking (turn {turn})...")
        response = client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=HUB_SYSTEM_PROMPT,
            tools=HUB_TOOLS,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            return response.content

        if response.stop_reason == "tool_use":
            tool_use_blocks = [
                cast(ToolUseBlock, block)
                for block in response.content
                if block.type == "tool_use" and block.name == "delegate"
            ]
            print(
                f"[hub] delegating {len(tool_use_blocks)} subtask(s) in parallel"
            )
            messages.append({"role": "assistant", "content": response.content})

            def _run(block: ToolUseBlock) -> ToolResultBlockParam:
                tool_input = cast(dict[str, str], block.input)
                output = SPOKES[tool_input["spoke"]](tool_input["task"])
                return {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                }

            total = len(tool_use_blocks)
            print(f"[hub] {total} subagent(s) working...")
            with ThreadPoolExecutor(max_workers=max(total, 1)) as pool:
                tools_result: list[ToolResultBlockParam] = list(
                    pool.map(_run, tool_use_blocks)
                )

            messages.append({"role": "user", "content": tools_result})


# ---------- Example ----------
if __name__ == "__main__":
    section("Hub start")
    answer = hub(
        "I need to research about best architecture for an static web app "
        "show two distinct research "
        "One showing solutions for best development experience "
        "Another one showing best solution for performance "
        "Also calculate de volume of a square with side 4m"
        "be concise with the context you pass to the subagents"
    )
    section("Final Answer")
    for block in answer:
        if block.type == "text":
            print(block.text)
