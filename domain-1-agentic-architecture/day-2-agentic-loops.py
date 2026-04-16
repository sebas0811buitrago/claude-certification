from dotenv import load_dotenv
load_dotenv()

import anthropic

client = anthropic.Anthropic()

# Simple message anthropic api https://platform.claude.com/docs/en/api/messages/create

message = client.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=1024,
    system="You are a concise assistant. Answer in one sentence.",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ],
)

print(message.content)


# Agentic loop

# import anthropic

# client = anthropic.Anthropic()
# tools = [{"name": "lookup_customer", "description": "...", "input_schema": {}}]
# messages = [{"role": "user", "content": "Find customer John Smith"}]

# # The Agentic Loop
# while True:
#     response = client.messages.create(
#         model="claude-sonnet-4-20250514",
#         max_tokens=4096,
#         tools=tools,
#         messages=messages
#     )

#     # KEY: Check stop_reason to control the loop
#     if response.stop_reason == "end_turn":
#         break  # Claude is done

#     if response.stop_reason == "tool_use":
#         tool_block = next(
#             b for b in response.content if b.type == "tool_use"
#         )
#         result = execute_tool(tool_block.name, tool_block.input)

#         messages.append({"role": "assistant", "content": response.content})
#         messages.append({
#             "role": "user",
#             "content": [{"type": "tool_result",
#                          "tool_use_id": tool_block.id,
#                          "content": result}]
#         })
