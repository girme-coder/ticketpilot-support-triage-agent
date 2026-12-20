# TicketPilot: Support Ticket Triage Agent

A Python-based AI agent project powered by Google's Gemini API, demonstrating manual function calling and integration between an LLM and external Python functions.

## Overview

TicketPilot explores how Gemini can use external tools to retrieve information and support automated task execution.

The current implementation demonstrates the function-calling mechanism through two tools backed by mock data: an order-status lookup (`lookup_order_status`) and a customer lookup (`lookup_customer`). The model can **chain** them in a single conversation, for example: find a customer's order IDs, then look up the status of each order. This serves as a foundation for building the support ticket triage agent.

## Tools

| Tool | Argument | Returns |
|------|----------|---------|
| `lookup_order_status` | `order_id: str` | Status, carrier, and ETA of an order |
| `lookup_customer` | `email: str` | Customer name and a list of their order IDs |

Both read from in-memory dictionaries (`ORDERS`, `CUSTOMERS`) and are stored in `TOOLS_REGISTRY` (tool name -> Python function). The registry doubles as an allowlist: the model can only trigger functions registered there.

## How It Works

1. **Define the tools:** Implement `lookup_order_status()` and `lookup_customer()` in Python.
2. **Register the tools:** Store the functions in `TOOLS_REGISTRY`.
3. **Declare the schemas:** Define each tool's name, description, and JSON parameters, and combine them in one `types.Tool`.
4. **Configure Gemini:** Pass the tool declaration to `GenerateContentConfig` and disable automatic function calling.
5. **Request a tool call:** Gemini decides whether a tool is needed and which one.
6. **Execute the function:** Extract the model-generated arguments and invoke the registered Python function through `run_tool()`.
7. **Return the result:** Append the model's function-call content and the function response to the conversation.
8. **Repeat or answer:** Send the updated conversation back to Gemini. If it requests more tools, go back to step 5; otherwise it generates the final answer.

## Tool Chaining (Agent Loop)

A two-part question such as *"What's the status of all orders for jane@example.com, and what's her name?"* needs the output of one tool as the input of the next, so a single request/response is not enough. `ask()` runs a loop capped by `max_steps` (default 5):

1. Send the conversation (`contents`) to the model.
2. If the response contains no function calls, print the final answer and stop.
3. Otherwise append the model's tool-call turn unmodified, run **every** requested call (not just the first), and append the results as a function-response turn.
4. Repeat.

Expected trace for the demo question:

1. `lookup_customer(email="jane@example.com")`: the model needs the order IDs first.
2. `lookup_order_status` for `A123` and `C301`, usually both in one step (parallel calls).
3. Final text answer combining the customer name and order statuses.

Key points:

- The API is **stateless**: `contents` is the agent's entire memory and is resent on every call.
- The model never executes code. It only requests a call; your code runs it.
- Schema parameter names (`order_id`, `email`) must match the Python function parameter names, because arguments are passed with `func(**args)`.
- Tool descriptions are the model's only view of your tools. "Returns ... a list of their order IDs" is what lets it chain into `lookup_order_status`.
- `max_steps` is a hard cap that prevents runaway loops and wasted tokens.

## Error Handling

`run_tool()` never lets a tool failure crash the loop. Every failure becomes an `{"error": ...}` result sent back to the model so it can recover:

| Failure | Handled by |
|---------|------------|
| Unknown tool name | `TOOLS_REGISTRY.get()` returns `None`, giving `{"error": "unknown tool ..."}` |
| Wrong, missing, or extra arguments | `except TypeError` gives `{"error": "bad arguments: ..."}` |
| Tool raises an exception | `except Exception` gives `{"error": "tool failed: ..."}` |
| Record not found | Returned by the tool itself: `{"error": "not found", ...}` |

## Requirements

- Python 3.10+
- Google Gemini API key

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

The application loads the API key through `python-dotenv`.

## Run

```bash
python main.py
```

The script runs a chained two-part question (customer lookup, then order lookups). To try other cases, call `ask()` with a different question:

```python
ask("orders for nobody@x.com?")   # not-found handling
```

You can also test the error handling directly, without the model:

```python
print(run_tool("delete_everything", {}))                # unknown tool
print(run_tool("lookup_customer", {"wrong_key": "x"}))  # bad arguments
```

## Dependencies

- `google-genai==3.11.1`
- `python-dotenv==1.2.4`

## Project Structure

```text
ticketpilot-support-triage-agent/
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

**Note:** `.env` contains secrets and should never be committed to version control.