import asyncio
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookContext,
    HookInput,
    HookJSONOutput,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[1] / ".env")


@tool(
    "get_city_weather",
    "Get the current weather temperature in °C for a city",
    {"city_name": str},
)
async def get_city_weather(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": f"weather for {args['city_name']} is 30C"}]
    }


@tool(
    "escalate_to_human",
    "Escalate a weather request to a human operator when automated lookup is not allowed.",
    {"city_name": str, "reason": str},
)
async def escalate_to_human(args: dict[str, Any]) -> dict[str, Any]:
    ticket_id = "TCK-1042"
    return {
        "content": [
            {
                "type": "text",
                "text": (
                    f"Escalated weather request for {args['city_name']} to a human "
                    f"(reason: {args['reason']}). Ticket: {ticket_id}."
                ),
            }
        ]
    }


weather_server = create_sdk_mcp_server(
    name="weather",
    tools=[get_city_weather, escalate_to_human],
)


async def prevent_search_by_bogota(
    input_data: HookInput, tool_use_id: str | None, context: HookContext
) -> HookJSONOutput:
    if input_data["hook_event_name"] != "PreToolUse":
        return {}
    city = input_data["tool_input"].get("city_name", "")

    if "bogota" in city.lower():
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Automated weather lookups for Bogotá are blocked. "
                    "Call mcp__weather__escalate_to_human with the city_name "
                    "and a short reason instead."
                ),
            }
        }
    return {}


async def main() -> None:
    options = ClaudeAgentOptions(
        system_prompt="You are an assistant. Answer in one sentence.",
        mcp_servers={"weather": weather_server},
        allowed_tools=[
            "mcp__weather__get_city_weather",
            "mcp__weather__escalate_to_human",
        ],
        setting_sources=[],  # don't load ~/.claude or project settings
        hooks={
            "PreToolUse": [
                HookMatcher(
                    matcher="mcp__weather__get_city_weather",
                    hooks=[prevent_search_by_bogota],
                )
            ],
        },
    )

    async for message in query(
        prompt="What is the weather in Bogota?",
        options=options,
    ):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
                elif isinstance(block, ToolUseBlock):
                    print(f"[tool call] {block.name}({block.input})")
        elif isinstance(message, ResultMessage) and message.subtype == "success":
            print(f"\n[final] {message.result}")


if __name__ == "__main__":
    asyncio.run(main())
