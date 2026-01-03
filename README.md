# Agent tutorial (local)

This repo walks through building a simple tool-using agent that runs fully locally (no hosted inference provider). It loads `mistralai/Ministral-3-3B-Instruct-2512` with Hugging Face Transformers, parses the model’s tool call blocks, runs a calculator tool, and feeds the results back for the final answer.

## How it works
- **Model & tokenizer**: `Mistral3ForConditionalGeneration` + `MistralCommonBackend`, running on your local GPU (`device_map="auto"`). See [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) for model details.
- **Prompting**: `apply_chat_template` to include user messages and tool definitions.
- **Tool calls**: Parse `[TOOL_CALLS]...` blocks, execute the matched Python functions, then add tool result messages with matching `tool_call_id`s.
- **Loop**: Continue generation until the model returns a normal assistant message with no tool calls.

## Running locally
1) Sync the virtual environment with uv: `uv sync`
2) Run `uv run python agent.py` to see the agent call the calculator tool and return the final answer.
3) No external inference services are used, everything runs on your machine.

## Credit
This implementation is based on the walkthrough in this video: https://www.youtube.com/watch?v=vHDwpoSFdQY
