"""Mocked PayPal API execution.

Per the assignment we mock execution rather than hit PayPal's sandbox, so flows
run end-to-end with zero credentials. Responses are shaped like real PayPal
payloads (ids, statuses, links) so the executor, error handling and the final
answer are exercised realistically. Swapping this for a real HTTP client is a
localized change: implement `execute(tool, args)` to sign and send the request.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .registry import Tool


def _fake_id(prefix: str, seed: str) -> str:
    h = hashlib.sha1(seed.encode()).hexdigest()[:12].upper()
    return f"{prefix}-{h}"


class MockPayPalAPI:
    """Deterministic, offline stand-in for the PayPal REST APIs."""

    def execute(self, tool: Tool, args: dict[str, Any]) -> dict[str, Any]:
        # ---- basic parameter validation (mirrors real 400 responses) ----
        missing = [
            p["name"] for p in tool.parameters
            if p.get("required") and p["name"] not in args
        ]
        if missing:
            raise ToolValidationError(
                f"missing required parameter(s): {', '.join(missing)}",
                missing=missing,
            )

        seed = tool.id + str(sorted(args.items()))
        domain, name = tool.domain, tool.name

        # ---- shaped responses per domain/action ----
        if domain == "invoicing":
            inv = args.get("invoice_id") or _fake_id("INV2", seed)
            if name == "create_draft_invoice":
                return {"id": inv, "status": "DRAFT", "amount": {"value": args.get("amount"),
                        "currency_code": args.get("currency_code", "USD")},
                        "recipient": args.get("recipient_email")}
            if name == "send_invoice":
                return {"id": inv, "status": "SENT",
                        "href": f"https://www.sandbox.paypal.com/invoice/p/#{inv}"}
            if name in ("get_invoice",):
                return {"id": inv, "status": "SENT", "amount": {"value": "50.00", "currency_code": "USD"}}
            if name in ("list_invoices", "search_invoices"):
                return {"total_items": 2, "items": [
                    {"id": _fake_id("INV2", seed + "a"), "status": "PAID", "amount": {"value": "50.00"}},
                    {"id": _fake_id("INV2", seed + "b"), "status": "UNPAID", "amount": {"value": "120.00"}}]}
            return {"id": inv, "status": "OK"}

        if domain in ("orders", "payments"):
            oid = args.get("order_id") or args.get("capture_id") or _fake_id("PAYID", seed)
            if name == "create_order":
                return {"id": oid, "status": "CREATED",
                        "links": [{"rel": "approve", "href": f"https://paypal.com/checkoutnow?token={oid}"}]}
            if name == "capture_order":
                return {"id": oid, "status": "COMPLETED",
                        "capture_id": _fake_id("CAP", seed), "amount": {"value": "50.00"}}
            if name == "refund_captured_payment":
                return {"id": _fake_id("REF", seed), "status": "COMPLETED",
                        "amount": {"value": args.get("amount", "50.00"), "currency_code": "USD"}}
            return {"id": oid, "status": "COMPLETED"}

        if domain == "disputes":
            did = args.get("dispute_id") or _fake_id("PP-D", seed)
            if name == "list_disputes":
                return {"items": [
                    {"dispute_id": _fake_id("PP-D", "user_123"), "status": "OPEN_INQUIRIES",
                     "reason": "MERCHANDISE_OR_SERVICE_NOT_RECEIVED",
                     "disputed_transactions": [{"buyer": {"name": "user_123"}}]}]}
            if name == "get_dispute":
                return {"dispute_id": did, "status": "UNDER_REVIEW", "reason": "ITEM_NOT_RECEIVED",
                        "dispute_amount": {"value": "89.00", "currency_code": "USD"}}
            return {"dispute_id": did, "status": "UPDATED"}

        if domain == "payouts":
            bid = args.get("payout_batch_id") or _fake_id("BATCH", seed)
            if name == "create_batch_payout":
                return {"batch_header": {"payout_batch_id": bid, "batch_status": "PENDING"}}
            return {"batch_header": {"payout_batch_id": bid, "batch_status": "SUCCESS"}}

        if domain == "subscriptions":
            sid = args.get("subscription_id") or _fake_id("I-SUB", seed)
            if name == "create_subscription":
                return {"id": sid, "status": "APPROVAL_PENDING",
                        "links": [{"rel": "approve", "href": f"https://paypal.com/subscribe?ba={sid}"}]}
            return {"id": sid, "status": "ACTIVE"}

        if domain == "reporting":
            if name == "search_transactions":
                return {"transaction_details": [
                    {"transaction_info": {"transaction_amount": {"value": "50.00", "currency_code": "USD"}}},
                    {"transaction_info": {"transaction_amount": {"value": "1725.40", "currency_code": "USD"}}}],
                    "total_items": 2,
                    "aggregate": {"total_sales_volume": {"value": "1775.40", "currency_code": "USD"}}}
            if name == "get_account_balances":
                return {"balances": [{"currency": "USD", "available": {"value": "8420.11"},
                                      "pending": {"value": "150.00"}}]}
            return {"status": "OK"}

        # generic fallback
        return {"id": _fake_id("OBJ", seed), "status": "OK", "domain": domain, "action": name}


class ToolValidationError(Exception):
    """Raised when required parameters are missing -- lets the graph retry with a
    corrective hint instead of crashing (mirrors a real HTTP 400)."""

    def __init__(self, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.missing = missing or []
