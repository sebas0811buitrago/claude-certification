from pathlib import Path

import anthropic
from anthropic.types import MessageParam, ToolParam
from dotenv import load_dotenv
from rich import print as rprint

load_dotenv(Path(__file__).parents[1] / ".env")


# client = anthropic.Anthropic()

# Simple message anthropic api https://platform.claude.com/docs/en/api/messages/create

# message = client.messages.create(
#     model="claude-sonnet-4-5",
#     max_tokens=1024,
#     system="You are a sisistant. Answer in one sentence.",
#     messages=[{"role": "user", "content": "What is the capital of France?"}],
# )

# print(message.content)


# Agentic loop how it works inside
# the input_schema uses the JSON schema standard
# the tool use id => this is important for the model know which answer belong to which tool call, since the model can call tools in parallel

client = anthropic.Anthropic()
GET_CITY_WEATHER_TOOL = "get_city_weather"
tools: list[ToolParam] = [
    {
        "name": "get_city_weather",
        "description": "Allows getting the weather temperature in C of a city in current time",
        "input_schema": {
            "type": "object",
            "properties": {"city_name": {"type": "string"}},
            "required": ["city_name"],
        },
    }
]


def handle_tool_call(tool_name: str, tool_input: dict) -> str:
    if tool_name == GET_CITY_WEATHER_TOOL:
        return f"weather for {tool_input['city_name']} is 30C"
    return "unknown tool"


# the assistan roles is reserved to thing the model produced
# so the result of the tool calls as taken as an external input to the model and should have the user role


def agentic_loop(user_message: str) -> list[MessageParam]:
    messages: list[MessageParam] = [{"role": "user", "content": user_message}]
    while True:
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            system="You are a sisistant. Answer in one sentence.",
            tools=tools,
            messages=messages,
        )

        print(f"stop_reasoning {response.stop_reason}")

        if response.stop_reason == "end_turn":
            messages.append({"role": "assistant", "content": response.content})
            return messages

        if response.stop_reason == "tool_use":
            tool_block = next(
                block for block in response.content if block.type == "tool_use"
            )  # here we get only one but it could be several tool calls at the same time

            result = handle_tool_call(tool_block.name, tool_block.input)

            messages.append({"role": "assistant", "content": response.content})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_block.id,
                            "content": result,
                        }
                    ],
                }
            )


final_result = agentic_loop("What is the weather in medellin")
rprint(final_result)


## same agent using SDK utilities
