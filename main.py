import json
import os
import re
from datetime import date
from pathlib import Path

from google import genai
from google.genai import types
from dotenv import load_dotenv

from policy_retrieval import load_index, search_policy_docs

load_dotenv()

MODEL = "gemini-3.5-flash-lite"

TODAY = date.today()
REFUND_WINDOW_DAYS = 30
MAX_TOOL_ROUNDS = 6

# ---------- 1. The real tools ----------
ORDERS = {
    "A123": {"status": "shipped", "carrier": "DHL", "eta": "2026-12-22"},
    "A124": {"status": "processing", "carrier": None, "eta": "2026-12-26"},
    "B200": {"status": "delivered", "carrier": "FedEx", "eta": "2026-12-15"},
    "B201": {"status": "cancelled", "carrier": None, "eta": None},
    "B202": {"status": "delivered", "carrier": "FedEx", "eta": "2026-11-01"},
    "C300": {"status": "out_for_delivery", "carrier": "UPS", "eta": "2026-12-18"},
    "C301": {"status": "delayed", "carrier": "DHL", "eta": "2026-12-30"},
}

CUSTOMERS = {
    "jane@example.com": {"name": "Jane Doe", "order_ids": ["A123", "C301"]},
    "bob@example.com": {"name": "Bob Lee", "order_ids": ["B200", "B202"]},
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


# first matching category wins, so the order of this dict matters
CATEGORY_KEYWORDS = {
    "billing": ["refund", "charged", "charge", "invoice", "payment", "money back"],
    "bug": ["crash", "crashes", "error", "bug", "login", "log in", "not working", "freezes"],
    "shipping": ["shipping", "shipped", "delivery", "delivered", "package", "parcel", "tracking", "arrive", "arrived", "where is my order"],
}


def classify_ticket_category(text: str) -> dict:
    lowered = text.lower()
    for category, words in CATEGORY_KEYWORDS.items():
        for word in words:
            # \b = whole words only, so "bug" does not match "debug"
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                return {"category": category, "matched": word}
    return {"category": "other", "matched": None}


def check_refund_eligibility(order_id: str) -> dict:
    oid = order_id.strip().upper()
    order = ORDERS.get(oid)
    if order is None:
        return {"error": "not found", "order_id": order_id}

    status = order["status"]
    if status == "delivered":
        days = (TODAY - date.fromisoformat(order["eta"])).days  # eta = delivery date here
        eligible = 0 <= days <= REFUND_WINDOW_DAYS
        reason = f"delivered {days} days ago; window is {REFUND_WINDOW_DAYS} days"
    elif status in ("cancelled", "processing", "delayed"):
        eligible = True
        reason = f"order is {status}; refundable if payment was taken"
    else:
        eligible = False
        reason = f"order is {status}; a return can be requested after delivery"
    return {"order_id": oid, "eligible": eligible, "reason": reason}


def escalate_to_human(reason: str) -> dict:
    return {"status": "escalated", "reason": reason}


TOOLS_REGISTRY = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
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
            "order_id": {"type": "string", "description": "The order ID, e.g. 'A123'."}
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

category_schema = {
    "name": "classify_ticket_category",
    "description": ("Keyword-based guess of a ticket's category: billing, shipping, bug or other. "
                    "Call once per ticket with the subject and body."),
    "parameters": {
        "type": "object",
        "properties": {"text": {"type": "string", "description": "Ticket subject and body."}},
        "required": ["text"],
    },
}

refund_schema = {
    "name": "check_refund_eligibility",
    "description": ("Check whether an order can be refunded, and why. Use only when the customer "
                    "asks for a refund or reports a charge problem."),
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order ID, e.g. 'B200'."}},
        "required": ["order_id"],
    },
}

escalation_schema = {
    "name": "escalate_to_human",
    "description": ("Record that a human should review the ticket when the available facts are "
                    "insufficient or the issue needs judgment outside these tools."),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "Why human review is needed."}
        },
        "required": ["reason"],
    },
}

policy_schema = {
    "name": "search_policy_docs",
    "description": ("Search company policy documents (refunds, shipping, cancellation, escalation). "
                    "Returns the closest chunks with their IDs; they may not answer the question."),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The policy question, in plain words."},
            "top_k": {"type": "integer", "description": "Number of chunks, default 3."},
        },
        "required": ["query"],
    },
}

tools = types.Tool(
    function_declarations=[
        order_schema, customer_schema, category_schema, refund_schema, escalation_schema,
        policy_schema
    ]
)

# ---------- 3. The agent prompt ----------
BASE_PROMPT = f"""You are a support ticket triage agent. Today is {TODAY.isoformat()}.
For each ticket:
1. Call classify_ticket_category.
2. Gather facts with tools. If there is no order ID but the request is about an order,
   call lookup_customer, then look up the relevant orders.
3. Before replying about a refund, always check BOTH order status and refund eligibility.
4. If you cannot confidently answer using the available facts, or the issue needs judgment
   outside these tools, call escalate_to_human with a concise reason.
5. Before drafting any reply that mentions a refund, deadline or policy rule, call
   search_policy_docs. State a rule only if a returned chunk explicitly says it. If none
   does, say you cannot confirm it and call escalate_to_human.
6. Draft a short reply (under 80 words). State only facts returned by tools.
   If information is missing, ask for it. If an ETA has passed and the order is not
   delivered, say it is overdue. Never claim a refund was already issued.

Answer in exactly this format:
CATEGORY: <billing|shipping|bug|other>
REPLY:
<draft>
SOURCES: <IDs of the chunks supporting policy claims, comma-separated, or none>
"""

# the only difference between the "before" and "after" runs
BASELINE_RULE = "Use the category returned by classify_ticket_category exactly."
FIXED_RULE = ("The classifier is only a keyword hint. Choose the category from what the customer "
              "actually wants, and override the classifier when they disagree.")


# config is now a function, so the prompt and test mode can vary
def make_config(rule: str) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=BASE_PROMPT + rule,
        tools=[tools],
        # We run the tool loop manually so every step is visible.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def create_client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY in .env before running the agent.")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=5, initial_delay=5)),
    )


# ---------- 4. The agent loop ----------
def parse_answer(text: str, retrieved: set) -> dict:
    reply, _, sources = text.split("REPLY:", 1)[-1].partition("SOURCES:")
    cited = re.findall(r"[\w-]+\.txt#\d+", sources)
    # the model can invent an ID, so only trust IDs that retrieval actually returned
    return {"reply": reply.strip(),
            "sources": [c for c in cited if c in retrieved],
            "invalid_sources": [c for c in cited if c not in retrieved]}


def triage_ticket(
    ticket: dict,
    config: types.GenerateContentConfig,
    model_client: genai.Client,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> dict:
    # Send only what a real ticket would contain (never the expected answer)
    visible = {k: ticket[k] for k in ("subject", "body", "email", "order_id")}
    contents = [types.Content(role="user",
                              parts=[types.Part.from_text(text=json.dumps(visible))])]
    tools_called = []
    escalation_reason = None
    retrieved = set()

    for round_no in range(1, max_tool_rounds + 2):
        response = model_client.models.generate_content(
            model=MODEL, contents=contents, config=config)

        if not response.function_calls:
            text = response.text or ""
            match = re.search(r"CATEGORY:\W*(billing|shipping|bug|other)", text, re.I)
            return {"category": match.group(1).lower() if match else "unparsed",
                    "tools": tools_called,
                    **parse_answer(text, retrieved),
                    "escalation_reason": escalation_reason}

        if round_no > max_tool_rounds:
            break

        contents.append(response.candidates[0].content)  # model's tool-call turn, unmodified

        result_parts = []
        for call in response.function_calls:
            args = dict(call.args or {})
            print(f"[round {round_no}] TOOL CALL   -> {call.name}({args})")
            result = run_tool(call.name, args)
            print(f"[round {round_no}] TOOL RESULT -> {result}")
            tools_called.append(call.name)
            if call.name == "search_policy_docs":
                retrieved.update(c["id"] for c in result.get("chunks", []))
            if call.name == "escalate_to_human" and result.get("status") == "escalated":
                escalation_reason = result["reason"]
            result_parts.append(types.Part(function_response=types.FunctionResponse(id=call.id,
                                                                                    name=call.name,
                                                                                    response={"result": result})))
        contents.append(types.Content(role="user",
                                      parts=result_parts))

    print(f"WARNING: {ticket['id']} hit the {max_tool_rounds}-round safety cap.")
    return {"category": "other", "tools": tools_called,
            "reply": "[ESCALATE TO HUMAN] Agent could not finish this ticket.",
            "sources": [], "invalid_sources": [],
            "escalation_reason": escalation_reason}


# ---------- 5. Batch run ----------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Triage the sample support tickets.")
    parser.add_argument("ticket_id", nargs="?", help="Process only this ticket ID.")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Use the original rule that trusts the keyword classifier over customer intent.",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=MAX_TOOL_ROUNDS,
        help=f"Maximum tool-call rounds per ticket (default: {MAX_TOOL_ROUNDS}).",
    )
    args = parser.parse_args()
    if args.max_tool_rounds < 1:
        parser.error("--max-tool-rounds must be at least 1")

    tickets = json.loads(Path(__file__).with_name("tickets.json").read_text(encoding="utf-8"))
    if args.ticket_id:
        tickets = [ticket for ticket in tickets if ticket["id"] == args.ticket_id]
        if not tickets:
            parser.error(f"unknown ticket ID: {args.ticket_id}")
    rule = BASELINE_RULE if args.baseline else FIXED_RULE
    config = make_config(rule)
    model_client = create_client()
    load_index(model_client)

    correct = 0
    completed = 0
    escalation_uses = 0
    for ticket in tickets:
        print(f"\n{'=' * 80}\n{ticket['id']}: {ticket['subject']}\n{'=' * 80}")
        try:
            result = triage_ticket(
                ticket, config, model_client, max_tool_rounds=args.max_tool_rounds)
        except Exception as e:  # one failed ticket must not kill the batch
            print(f"ERROR processing {ticket['id']}: {e}")
            continue
        completed += 1
        escalation_uses += result["tools"].count("escalate_to_human")
        if result["escalation_reason"] is not None:
            print(f"ESCALATION: {result['escalation_reason']}")
        ok = result["category"] == ticket["expected_category"]
        correct += ok
        print(f"CATEGORY: {result['category']} "
              f"(expected {ticket['expected_category']}) {'PASS' if ok else 'FAIL'}")
        print(f"TOOLS: {', '.join(result['tools']) or 'none'}")
        print(f"REPLY:\n{result['reply']}")
        print(f"SOURCES: {', '.join(result['sources']) or 'none'}")
        if result["invalid_sources"]:
            print(f"WARNING: cited but never retrieved: {result['invalid_sources']}")

    print(f"\nCategory accuracy: {correct}/{completed} completed "
          f"({completed}/{len(tickets)} tickets completed)")
    print(f"Human escalation tool called: {escalation_uses} times "
          f"across {completed} completed tickets")


if __name__ == "__main__":
    main()