"""Agent implementation using Mistral-3 model with tool calls extraction."""

import json
import re
from typing import Any, Optional

import torch
from pydantic import BaseModel, Field
from transformers import (
    Mistral3ForConditionalGeneration,
    MistralCommonBackend,
)

TOOL_RE = re.compile(r"\[TOOL_CALLS\](.*?)\[ARGS\](\{.*?\})", re.S)


def _parse_assistant_output(text: str):
    """
    Split assistant output into regular text and any tool calls.

    Returns:
        tuple[str, list[dict[str, Any]]]: (assistant_text, tool_calls)
    """
    tool_calls = []
    cleaned = text
    for match in TOOL_RE.finditer(text):
        name, args = match.groups()
        try:
            tool_calls.append({"name": name.strip(), "arguments": json.loads(args)})
        except json.JSONDecodeError:
            continue
        cleaned = cleaned.replace(match.group(0), "")
    return cleaned.strip(), tool_calls


def _generate_response(
    model: Mistral3ForConditionalGeneration,
    tokenizer: MistralCommonBackend,
    messages: list[dict[str, Any]],
    tools: list[Any] | None = None,
):
    """Generate a response from the model given the messages.

    Args:
        model: The Mistral model for conditional generation.
        tokenizer: The tokenizer for the Mistral model.
        messages: A list of message dictionaries representing the conversation.
        tools: An optional list of tool definitions that the model can use.

    Returns:
        The generated response as a string.
    """
    tokenized = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        return_tensors="pt",
        return_dict=True,
    )

    for key, value in tokenized.items():
        if torch.is_tensor(value):
            if key == "pixel_values":
                tokenized[key] = value.to(device="cuda", dtype=torch.bfloat16)
            else:
                tokenized[key] = value.to(device="cuda")

    output = model.generate(
        **tokenized,
        max_new_tokens=512,
    )[0]

    decoded_output = tokenizer.decode(output[len(tokenized["input_ids"][0]) :])
    return decoded_output


def my_calculator(expression: str) -> str:
    """A simple calculator tool that evaluates a mathematical expression."""
    return str(eval(expression))


class GetCalculatorArgs(BaseModel):
    expression: str = Field(..., description="The mathematical expression to evaluate.")


class Agent:
    """Agent that interacts with Mistral-3 model and can call tools."""

    def __init__(self, model_id: str, system: str = "", tools: list[Any] | None = None):
        model_id = "mistralai/Ministral-3-3B-Instruct-2512"

        self.tokenizer = MistralCommonBackend.from_pretrained(model_id)
        self.model = Mistral3ForConditionalGeneration.from_pretrained(
            model_id, device_map="auto"
        )

        self.tools = tools
        self.messages: list[dict[str, Any]] = []
        self._tool_call_counter = 0
        if system:
            self.messages.append({"role": "system", "content": system})

    def __call__(self, message=""):
        """Call the agent with an optional user message."""
        if message:
            self.messages.append({"role": "user", "content": message})

        final_response = self.execute()

        if final_response:
            self.messages.append({"role": "assistant", "content": final_response})

        return final_response

    def execute(self) -> Optional[str]:
        """Execute the agent loop until a final response is generated.

        Mechanism:
        1. Generate a response from the model.
        2. Parse the response for tool calls.
        3. If there are tool calls, execute them and append the results to messages.
        4. Repeat until no tool calls are present.
        Returns:
            The final response from the agent as a string.
        """

        while True:
            # Generate response from model
            raw_response = _generate_response(
                self.model, self.tokenizer, self.messages, self.tools
            )
            assistant_text, tool_calls = _parse_assistant_output(raw_response)

            if not tool_calls:
                return assistant_text or raw_response

            # Build assistant message with tool calls
            assistant_message: dict[str, Any] = {"role": "assistant"}
            if assistant_text:
                assistant_message["content"] = [
                    {"type": "text", "text": assistant_text}
                ]
            assistant_message["tool_calls"] = []

            for idx, call in enumerate(tool_calls):
                self._tool_call_counter += 1
                call_id = (
                    f"C{self._tool_call_counter:08d}"  # Expecting IDs like C00000001
                )
                assistant_message["tool_calls"].append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                )

            self.messages.append(assistant_message)
            tool_outputs = []
            for idx, call in enumerate(tool_calls):
                if call["name"] == "my_calculator":
                    args = GetCalculatorArgs(**call["arguments"])
                    result = my_calculator(args.expression)
                    print(f"Executing tool '{call['name']}' with arguments {args}")
                    tool_outputs.append(
                        {
                            "role": "tool",
                            "tool_call_id": assistant_message["tool_calls"][idx]["id"],
                            "content": result,
                        }
                    )
            self.messages.extend(tool_outputs)


def main():
    agent = Agent(
        model_id="mistralai/Ministral-3-3B-Instruct-2512",
        system="You are a helpful assistant that can use a calculator tool to perform mathematical calculations.",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "my_calculator",
                    "description": "A calculator that can evaluate a mathematical expression.",
                    "parameters": GetCalculatorArgs.model_json_schema(),
                },
            },
        ],
    )

    user_message = "I would like to calculate the area of a rectangle with width 5 and height 10. Can you help me with that?"
    response = agent(user_message)
    print("Final response from agent:")
    print(response)


if __name__ == "__main__":
    main()
