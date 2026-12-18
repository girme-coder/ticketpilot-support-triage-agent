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


def lookup_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": "not found", "order_id": order_id}
    return {"order_id": order_id.strip().upper(), **order}


TOOLS_REGISTRY = {"lookup_order_status": lookup_order_status}

# ---------- 2. The tool schema ----------
tool_schema = {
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

order_tool = types.Tool(
    function_declarations=[tool_schema]
)

config = types.GenerateContentConfig(
    tools=[order_tool],
    # We run the tool loop manually so every step is visible.
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

# API key comes from the environment only, never from source code.
client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def ask(question: str) -> None:
    print(f"\n{'=' * 60}\nUSER: {question}\n{'=' * 60}")
    contents = [types.Content(role="user",
                              parts=[types.Part.from_text(text=question)])]

    # ---------- 3. First call: model decides whether to use the tool ----------
    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=config
    )
    
    print("\n--- RAW RESPONSE #1 (tool-call step) ---")
    print(response.model_dump_json(indent=2, exclude_none=True))

    if not response.function_calls:
        print("\nMODEL (no tool call):", response.text)
        return

    # ---------- 4. Glue: read call, run tool, send result back ----------
    call = response.function_calls[0]
    print(f"\nTOOL CALL -> name={call.name}, args={dict(call.args)}")
    result = TOOLS_REGISTRY[call.name](**call.args)
    print("TOOL RESULT ->", result)

    contents.append(response.candidates[0].content)  # model's tool-call turn, unmodified
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_function_response(name=call.name, response={"result": result})],
        )
    )

    # ---------- 5. Second call: model answers using the tool result ----------
    final = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=config
    )
    
    print("\n--- RAW RESPONSE #2 (final answer) ---")
    print(final.model_dump_json(indent=2, exclude_none=True))
    print("\nFINAL ANSWER:", final.text)


if __name__ == "__main__":
    ask("What's the status of order A123?")  # known order
    ask("What's the status of order Z999?")  # unknown order