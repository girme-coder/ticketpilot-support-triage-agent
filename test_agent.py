"""Offline agent checks; no API key or network needed. Run: python test_agent.py"""
import contextlib
import io
import json
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

import main


def tool_response(name: str, args: dict, call_id: str):
    call = SimpleNamespace(name=name, args=args, id=call_id)
    content = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name=name, args=args)],
    )
    return SimpleNamespace(
        function_calls=[call],
        candidates=[SimpleNamespace(content=content)],
        text=None,
    )


class ScriptedModel:
    def __init__(self, responses):
        self.models = self
        self.responses = iter(responses)
        self.calls = 0

    def generate_content(self, **_):
        self.calls += 1
        return next(self.responses)


class StuckModel:
    def __init__(self):
        self.models = self
        self.calls = 0

    def generate_content(self, **_):
        self.calls += 1
        return tool_response(
            "lookup_order_status", {"order_id": "A123"}, f"call-{self.calls}")


class TriageAgentTests(unittest.TestCase):
    def test_sample_file_has_10_to_15_well_formed_tickets(self):
        tickets = json.loads(
            Path(__file__).with_name("tickets.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(tickets), 10)
        self.assertLessEqual(len(tickets), 15)
        for ticket in tickets:
            self.assertTrue({"subject", "body", "email", "order_id"} <= ticket.keys())

    def test_classifier_known_ambiguous_case_and_prompt_fix(self):
        text = "There is no error on your side, I only want to know when my parcel will arrive."
        self.assertEqual(main.classify_ticket_category(text)["category"], "bug")
        self.assertIn("override the classifier", main.FIXED_RULE)
        self.assertIn("Use the category returned", main.BASELINE_RULE)

    def test_refund_eligibility_handles_recent_old_and_not_yet_delivered_orders(self):
        test_orders = {
            "TEST_RECENT": {
                "status": "delivered",
                "eta": (main.TODAY - timedelta(days=7)).isoformat(),
            },
            "TEST_OLD": {
                "status": "delivered",
                "eta": (main.TODAY - timedelta(days=31)).isoformat(),
            },
            "TEST_FUTURE": {
                "status": "delivered",
                "eta": (main.TODAY + timedelta(days=1)).isoformat(),
            },
        }
        with patch.dict(main.ORDERS, test_orders):
            self.assertTrue(main.check_refund_eligibility("TEST_RECENT")["eligible"])
            self.assertFalse(main.check_refund_eligibility("TEST_OLD")["eligible"])
            self.assertFalse(main.check_refund_eligibility("TEST_FUTURE")["eligible"])
        self.assertTrue(main.check_refund_eligibility("C301")["eligible"])

    def test_agent_calls_two_tools_in_separate_rounds_before_final_reply(self):
        model = ScriptedModel([
            tool_response("lookup_order_status", {"order_id": "A123"}, "call-1"),
            tool_response("check_refund_eligibility", {"order_id": "A123"}, "call-2"),
            SimpleNamespace(
                function_calls=None,
                text="CATEGORY: billing\nREPLY:\nI checked the order and refund status.",
            ),
        ])
        ticket = {
            "id": "T-test",
            "subject": "Refund request",
            "body": "Please refund order A123.",
            "email": "jane@example.com",
            "order_id": "A123",
        }

        with contextlib.redirect_stdout(io.StringIO()):
            result = main.triage_ticket(
                ticket, main.make_config(main.FIXED_RULE), model, max_tool_rounds=5)

        self.assertEqual(
            result["tools"], ["lookup_order_status", "check_refund_eligibility"])
        self.assertEqual(result["category"], "billing")
        self.assertEqual(model.calls, 3)
        self.assertIn("checked the order", result["reply"])

    def test_agent_records_human_escalation_reason(self):
        model = ScriptedModel([
            tool_response(
                "escalate_to_human",
                {"reason": "The ticket does not identify which order is affected."},
                "call-1",
            ),
            SimpleNamespace(
                function_calls=None,
                text="CATEGORY: other\nREPLY:\nA support specialist will review this.",
            ),
        ])
        ticket = {
            "id": "T-escalate",
            "subject": "Something is wrong",
            "body": "Please fix it.",
            "email": "customer@example.com",
            "order_id": None,
        }

        with contextlib.redirect_stdout(io.StringIO()):
            result = main.triage_ticket(
                ticket, main.make_config(main.FIXED_RULE), model, max_tool_rounds=5)

        self.assertEqual(result["tools"], ["escalate_to_human"])
        self.assertEqual(
            result["escalation_reason"],
            "The ticket does not identify which order is affected.",
        )

    def test_safety_cap_stops_after_limit_and_logs_warning(self):
        model = StuckModel()
        ticket = {
            "id": "T-confusing",
            "subject": "It's wrong again",
            "body": "The thing. Keep checking until you find it.",
            "email": "unknown@example.com",
            "order_id": None,
        }
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            result = main.triage_ticket(
                ticket, main.make_config(main.FIXED_RULE), model, max_tool_rounds=2)

        self.assertEqual(model.calls, 3)
        self.assertEqual(result["tools"], ["lookup_order_status"] * 2)
        self.assertEqual(result["category"], "other")
        self.assertIn("WARNING: T-confusing hit the 2-round safety cap.", output.getvalue())


if __name__ == "__main__":
    unittest.main()
