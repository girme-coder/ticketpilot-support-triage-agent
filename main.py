import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

MODEL = "gemini-2.5-flash"

# ---------- 1. The real tool ----------
ORDERS = {
    "A123": {"status": "shipped", "carrier": "DHL", "eta": "2026-12-22"},
    "A124": {"status": "processing", "carrier": None, "eta": "2026-12-26"},
    "B200": {"status": "delivered", "carrier": "FedEx", "eta": "2026-12-15"},
    "B201": {"status": "cancelled", "carrier": None, "eta": None},
    "C300": {"status": "out_for_delivery", "carrier": "UPS", "eta": "2026-12-18"},
    "C301": {"status": "delayed", "carrier": "DHL", "eta": "2026-12-30"},
}

CUSTOMERS = {
    "jane@example.com": {"name": "Jane Doe", "order_ids": ["A123", "C301"]},
    "bob@example.com": {"name": "Bob Lee", "order_ids": ["B200"]},
}

def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": "not found", "order_id": order_id}
    return {"order_id": order_id.strip().upper(), **order}

def lookup_customer(email: str) -> dict:
    customer = CUSTOMERS.get(email.strip().lower())
    if customer is None:
        return {"error": "not found", "email": email}
    return {"email": email.strip().lower(), **customer}

TOOLS_REGISTRY = {"lookup_order_status": lookup_order_status,
                  "lookup_customer": lookup_customer,
}

def run_tool(name: str, args: dict) -> dict:
    func = TOOLS_REGISTRY.get(name)
    if func is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        return func(**args)
    except TypeError as e:          # wrong/missing/extra arguments
        return {"error": f"bad arguments: {e}"}
    except Exception as e:          # the tool itself blew up
        return {"error": f"tool failed: {e}"}

    
# ---------- 2. The tools schema ----------
order_schema = {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status of an order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, e.g. 'A123'.",
                    }
                },
                "required": ["order_id"],
            },
        }

customer_schema = {
    "name": "lookup_customer",
    "description": "Look up a customer by email. Returns their name and a list of their order IDs.",
    "parameters": {
        "type": "object",
        "properties": {
            "email": {"type": "string", "description": "Customer email, e.g. 'jane@example.com'."}
        },
        "required": ["email"],
    },
}

tools = types.Tool(
    function_declarations=[order_schema, customer_schema]
)

config = types.GenerateContentConfig(
    tools=[tools],
    # We run the tool loop manually so every step is visible.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

# API key comes from the environment only, never from source code.
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def ask(question: str, max_steps: int = 5) -> None:
    print(f"\n{'=' * 60}\nUSER: {question}\n{'=' * 60}")
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]

    for step in range(1, max_steps + 1):
        response = client.models.generate_content(model=MODEL,
                                                  contents=contents,
                                                  config=config)

        if not response.function_calls:
            print(f"\nFINAL ANSWER (after {step} model calls):", response.text)
            return

        contents.append(response.candidates[0].content)  # model's tool-call turn, unmodified

        result_parts = []
        for call in response.function_calls:  # handle ALL calls, not just [0]
            print(f"[step {step}] TOOL CALL -> {call.name}({dict(call.args)})")
            result = run_tool(call.name, dict(call.args))
            print(f"[step {step}] TOOL RESULT -> {result}")
            result_parts.append(
                types.Part.from_function_response(name=call.name, response={"result": result})
            )
        contents.append(types.Content(role="user", parts=result_parts))

    print("Stopped: hit max_steps without a final answer.")


if __name__ == "__main__":
    ask("What's the status of all orders for jane@example.com, and what's her name?")