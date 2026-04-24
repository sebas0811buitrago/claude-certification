import asyncio
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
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


weather_server = create_sdk_mcp_server(
    name="weather",
    tools=[get_city_weather],
)


async def main() -> None:
    options = ClaudeAgentOptions(
        system_prompt="You are an assistant. Answer in one sentence.",
        mcp_servers={"weather": weather_server},
        allowed_tools=["mcp__weather__get_city_weather"],
        setting_sources=[],  # don't load ~/.claude or project settings
    )

    async for message in query(
        prompt="What is the weather in Medellín?",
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
