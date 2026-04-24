import asyncio
import os
import tempfile
from pathlib import Path

from claude_agent_sdk import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    query,
)
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[1] / ".env", override=True)

HUB_SYSTEM_PROMPT = (
    "You are the HUB orchestrator. Break the user's request into subtasks and "
    "delegate each one to the most suitable subagent (`research` or `math`). "
    "After all subagents return, synthesize a concise final answer for the user."
)


async def hub(prompt: str) -> None:
    options = ClaudeAgentOptions(
        model="claude-sonnet-4-6",
        system_prompt=HUB_SYSTEM_PROMPT,
        allowed_tools=["Agent"],
        setting_sources=[],
        mcp_servers={},
        env={
            **os.environ,
            "HOME": tempfile.mkdtemp(prefix="claude-sdk-home-"),
            "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"],
            "CLAUDE_CODE_OAUTH_TOKEN": "",
        },
        agents={
            "research": AgentDefinition(
                description="Research specialist for fact-finding subtasks.",
                prompt="You are a research specialist. Return 3 concise factual bullets.",
                tools=[],
            ),
            "math": AgentDefinition(
                description="Math expert for numeric calculations.",
                prompt="You are a math expert. Solve step by step and give a final numeric answer.",
                tools=[],
            ),
        },
    )

    spoke_by_tool_id: dict[str, str] = {}

    print(f"\n[USER] {prompt}\n")

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            parent_id = getattr(message, "parent_tool_use_id", None)
            for block in message.content:
                if isinstance(block, TextBlock):
                    who = spoke_by_tool_id.get(parent_id, "subagent") if parent_id else "hub"
                    print(f"[{who}] {block.text}\n")
                elif isinstance(block, ToolUseBlock) and block.name in ("Agent", "Task"):
                    spoke = block.input.get("subagent_type", "subagent")
                    task = block.input.get("prompt", "")
                    spoke_by_tool_id[block.id] = spoke
                    print(f"[hub -> {spoke}] {task}\n")

        elif isinstance(message, UserMessage):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    spoke = spoke_by_tool_id.get(block.tool_use_id, "subagent")
                    if isinstance(block.content, str):
                        text = block.content
                    elif isinstance(block.content, list):
                        text = "\n".join(
                            b.get("text", "")
                            for b in block.content
                            if isinstance(b, dict) and b.get("type") == "text"
                        )
                    else:
                        text = ""
                    if text.strip():
                        print(f"[{spoke} -> hub] {text}\n")

        elif isinstance(message, ResultMessage) and message.subtype == "success":
            print("=" * 60)
            print("[FINAL ANSWER]")
            print("=" * 60)
            if message.result:
                print(message.result)


if __name__ == "__main__":
    asyncio.run(
        hub(
            "I need to research about best architecture for a static web app. "
            "Show two distinct research results: "
            "one showing solutions for best development experience, "
            "another showing best solution for performance. "
            "Also calculate the volume of a cube with side 4m. "
            "Be concise with the context you pass to the subagents."
        )
    )
