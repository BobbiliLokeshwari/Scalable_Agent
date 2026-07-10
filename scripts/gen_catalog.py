"""Generate a realistic PayPal tool catalog (data/paypal_tools.json).

The catalog is modeled on PayPal's public REST APIs (the same surface exposed by
PayPal's official Postman collection): Invoicing, Orders, Payments, Payouts,
Disputes, Subscriptions, Catalog Products, Transaction Search / Reporting,
Webhooks and Identity.

Each entry is a normalized *tool spec* -- exactly what our Postman parser
(`src/agent/postman.py`) emits when fed the real collection JSON. Shipping a
bundled catalog means the demo runs with zero network access, while the parser
proves we can ingest the genuine 50+ request collection on demand.

Run:  python scripts/gen_catalog.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "paypal_tools.json"


def p(name, type_, required, desc, where="body"):
    return {"name": name, "in": where, "type": type_, "required": required, "description": desc}


# (domain, name, method, path, summary, description, params, returns, tags)
TOOLS = [
    # ---------------- Invoicing ----------------
    ("invoicing", "create_draft_invoice", "POST", "/v2/invoicing/invoices",
     "Create a draft invoice",
     "Creates a draft invoice with recipient, line items, currency, amount and optional due date. Does not send it.",
     [p("recipient_email", "string", True, "Email of the customer being billed"),
      p("currency_code", "string", True, "3-letter ISO currency, e.g. USD"),
      p("amount", "number", True, "Total invoice amount"),
      p("items", "array", False, "Line items with name, quantity and unit price"),
      p("due_date", "string", False, "Payment due date (YYYY-MM-DD)"),
      p("note", "string", False, "Note to the recipient")],
     "Draft invoice object with id and status=DRAFT", ["invoice", "billing", "create", "draft"]),

    ("invoicing", "send_invoice", "POST", "/v2/invoicing/invoices/{invoice_id}/send",
     "Send an existing invoice",
     "Sends a previously created draft invoice to the recipient by email and marks it as SENT.",
     [p("invoice_id", "string", True, "Id of the invoice to send", "path"),
      p("send_to_recipient", "boolean", False, "Whether to email the recipient")],
     "Invoice object with status=SENT", ["invoice", "billing", "send", "email"]),

    ("invoicing", "get_invoice", "GET", "/v2/invoicing/invoices/{invoice_id}",
     "Get invoice details",
     "Retrieves the full details and current status of a single invoice by id.",
     [p("invoice_id", "string", True, "Id of the invoice", "path")],
     "Invoice object", ["invoice", "billing", "get", "status"]),

    ("invoicing", "list_invoices", "GET", "/v2/invoicing/invoices",
     "List invoices",
     "Lists invoices for the merchant with pagination and optional status filtering.",
     [p("page", "integer", False, "Page number", "query"),
      p("page_size", "integer", False, "Results per page", "query"),
      p("total_required", "boolean", False, "Include total count", "query")],
     "Paginated list of invoices", ["invoice", "billing", "list", "search"]),

    ("invoicing", "search_invoices", "POST", "/v2/invoicing/search-invoices",
     "Search invoices by criteria",
     "Searches invoices by recipient, status, amount range or date range.",
     [p("recipient_email", "string", False, "Filter by recipient"),
      p("status", "string", False, "Filter by status e.g. SENT, PAID, UNPAID"),
      p("start_date", "string", False, "Invoice date lower bound"),
      p("end_date", "string", False, "Invoice date upper bound")],
     "Matching invoices", ["invoice", "billing", "search", "filter"]),

    ("invoicing", "cancel_invoice", "POST", "/v2/invoicing/invoices/{invoice_id}/cancel",
     "Cancel a sent invoice",
     "Cancels an invoice that has already been sent and optionally notifies the recipient.",
     [p("invoice_id", "string", True, "Id of the invoice", "path"),
      p("note", "string", False, "Cancellation note")],
     "Invoice object with status=CANCELLED", ["invoice", "billing", "cancel"]),

    ("invoicing", "record_invoice_payment", "POST", "/v2/invoicing/invoices/{invoice_id}/payments",
     "Record an external invoice payment",
     "Records a payment made outside PayPal (cash, cheque, bank transfer) against an invoice.",
     [p("invoice_id", "string", True, "Id of the invoice", "path"),
      p("method", "string", True, "Payment method e.g. BANK_TRANSFER, CASH"),
      p("amount", "number", True, "Amount received"),
      p("payment_date", "string", False, "Date payment received")],
     "Payment record reference", ["invoice", "billing", "payment", "record"]),

    ("invoicing", "send_invoice_reminder", "POST", "/v2/invoicing/invoices/{invoice_id}/remind",
     "Send an invoice reminder",
     "Sends a reminder email to the recipient of an unpaid invoice.",
     [p("invoice_id", "string", True, "Id of the invoice", "path"),
      p("subject", "string", False, "Reminder email subject")],
     "Empty 204 on success", ["invoice", "billing", "reminder", "email"]),

    ("invoicing", "delete_invoice", "DELETE", "/v2/invoicing/invoices/{invoice_id}",
     "Delete a draft invoice",
     "Permanently deletes a draft invoice. Sent invoices cannot be deleted, only cancelled.",
     [p("invoice_id", "string", True, "Id of the draft invoice", "path")],
     "Empty 204 on success", ["invoice", "billing", "delete"]),

    ("invoicing", "generate_invoice_number", "POST", "/v2/invoicing/generate-next-invoice-number",
     "Generate next invoice number",
     "Generates the next sequential invoice number for the merchant.",
     [], "Object with invoice_number", ["invoice", "billing", "number"]),

    # ---------------- Orders / Checkout ----------------
    ("orders", "create_order", "POST", "/v2/checkout/orders",
     "Create an order",
     "Creates an order to capture funds from a buyer. Supports intent CAPTURE or AUTHORIZE.",
     [p("intent", "string", True, "CAPTURE or AUTHORIZE"),
      p("currency_code", "string", True, "3-letter ISO currency"),
      p("amount", "number", True, "Order amount"),
      p("description", "string", False, "Order description")],
     "Order object with id and approval links", ["order", "checkout", "create", "payment"]),

    ("orders", "get_order", "GET", "/v2/checkout/orders/{order_id}",
     "Get order details",
     "Retrieves details and status of an order by id.",
     [p("order_id", "string", True, "Id of the order", "path")],
     "Order object", ["order", "checkout", "get", "status"]),

    ("orders", "capture_order", "POST", "/v2/checkout/orders/{order_id}/capture",
     "Capture payment for an order",
     "Captures payment for an approved order, moving funds to the merchant.",
     [p("order_id", "string", True, "Id of the approved order", "path")],
     "Capture result with payment id", ["order", "checkout", "capture", "payment"]),

    ("orders", "authorize_order", "POST", "/v2/checkout/orders/{order_id}/authorize",
     "Authorize payment for an order",
     "Places a hold (authorization) on the buyer's funds without capturing them.",
     [p("order_id", "string", True, "Id of the approved order", "path")],
     "Authorization object", ["order", "checkout", "authorize", "payment"]),

    ("orders", "confirm_order_payment_source", "POST", "/v2/checkout/orders/{order_id}/confirm-payment-source",
     "Confirm the payment source for an order",
     "Confirms the payment source (card, PayPal wallet) that the buyer will use for an order.",
     [p("order_id", "string", True, "Id of the order", "path"),
      p("payment_source", "object", True, "Payment source details")],
     "Order object", ["order", "checkout", "payment-source"]),

    # ---------------- Payments (captures / authorizations / refunds) ----------------
    ("payments", "get_captured_payment", "GET", "/v2/payments/captures/{capture_id}",
     "Get a captured payment",
     "Retrieves details of a captured payment by capture id.",
     [p("capture_id", "string", True, "Id of the capture", "path")],
     "Capture object", ["payment", "capture", "get"]),

    ("payments", "refund_captured_payment", "POST", "/v2/payments/captures/{capture_id}/refund",
     "Refund a captured payment",
     "Refunds all or part of a captured payment back to the buyer.",
     [p("capture_id", "string", True, "Id of the capture to refund", "path"),
      p("amount", "number", False, "Amount to refund; full refund if omitted"),
      p("currency_code", "string", False, "Currency of the refund"),
      p("note_to_payer", "string", False, "Note shown to the buyer")],
     "Refund object", ["payment", "refund", "capture", "money"]),

    ("payments", "get_authorized_payment", "GET", "/v2/payments/authorizations/{authorization_id}",
     "Get an authorized payment",
     "Retrieves details of a payment authorization by id.",
     [p("authorization_id", "string", True, "Id of the authorization", "path")],
     "Authorization object", ["payment", "authorization", "get"]),

    ("payments", "capture_authorization", "POST", "/v2/payments/authorizations/{authorization_id}/capture",
     "Capture an authorized payment",
     "Captures funds from a previously created authorization.",
     [p("authorization_id", "string", True, "Id of the authorization", "path"),
      p("amount", "number", False, "Amount to capture")],
     "Capture object", ["payment", "authorization", "capture"]),

    ("payments", "void_authorization", "POST", "/v2/payments/authorizations/{authorization_id}/void",
     "Void an authorization",
     "Voids (releases) a previously created authorization so the hold is removed.",
     [p("authorization_id", "string", True, "Id of the authorization", "path")],
     "Empty 204 on success", ["payment", "authorization", "void", "cancel"]),

    ("payments", "get_refund", "GET", "/v2/payments/refunds/{refund_id}",
     "Get refund details",
     "Retrieves the details and status of a refund by id.",
     [p("refund_id", "string", True, "Id of the refund", "path")],
     "Refund object", ["payment", "refund", "get", "status"]),

    # ---------------- Payouts ----------------
    ("payouts", "create_batch_payout", "POST", "/v1/payments/payouts",
     "Create a batch payout",
     "Sends money to multiple recipients in a single batch (mass payment).",
     [p("sender_batch_id", "string", True, "Unique id for the batch"),
      p("items", "array", True, "Payout items with recipient and amount"),
      p("email_subject", "string", False, "Subject of the notification email")],
     "Payout batch header with batch id", ["payout", "payment", "batch", "send-money"]),

    ("payouts", "get_payout_batch", "GET", "/v1/payments/payouts/{payout_batch_id}",
     "Get payout batch status",
     "Retrieves the status and items of a payout batch.",
     [p("payout_batch_id", "string", True, "Id of the payout batch", "path")],
     "Payout batch object", ["payout", "payment", "batch", "status"]),

    ("payouts", "get_payout_item", "GET", "/v1/payments/payouts-item/{payout_item_id}",
     "Get a single payout item",
     "Retrieves the status of one payout item within a batch.",
     [p("payout_item_id", "string", True, "Id of the payout item", "path")],
     "Payout item object", ["payout", "payment", "item", "status"]),

    ("payouts", "cancel_payout_item", "POST", "/v1/payments/payouts-item/{payout_item_id}/cancel",
     "Cancel an unclaimed payout item",
     "Cancels an unclaimed payout item and returns the funds to the sender.",
     [p("payout_item_id", "string", True, "Id of the payout item", "path")],
     "Payout item object with status=RETURNED", ["payout", "payment", "cancel"]),

    # ---------------- Disputes ----------------
    ("disputes", "list_disputes", "GET", "/v1/customer/disputes",
     "List disputes",
     "Lists disputes/chargebacks for the merchant, filterable by status and time range.",
     [p("dispute_state", "string", False, "Filter e.g. OPEN_INQUIRIES, UNDER_REVIEW", "query"),
      p("start_time", "string", False, "Lower time bound", "query"),
      p("page_size", "integer", False, "Results per page", "query")],
     "List of disputes", ["dispute", "chargeback", "list", "search"]),

    ("disputes", "get_dispute", "GET", "/v1/customer/disputes/{dispute_id}",
     "Get dispute details",
     "Retrieves full details of a single dispute including buyer, amount and reason.",
     [p("dispute_id", "string", True, "Id of the dispute", "path")],
     "Dispute object", ["dispute", "chargeback", "get", "status"]),

    ("disputes", "accept_dispute_claim", "POST", "/v1/customer/disputes/{dispute_id}/accept-claim",
     "Accept a dispute claim",
     "Accepts the buyer's claim, refunds them and closes the dispute in their favor.",
     [p("dispute_id", "string", True, "Id of the dispute", "path"),
      p("note", "string", False, "Note about accepting the claim")],
     "Links to the updated dispute", ["dispute", "chargeback", "accept", "refund"]),

    ("disputes", "provide_dispute_evidence", "POST", "/v1/customer/disputes/{dispute_id}/provide-evidence",
     "Provide evidence for a dispute",
     "Submits evidence (documents, tracking, notes) to contest a dispute.",
     [p("dispute_id", "string", True, "Id of the dispute", "path"),
      p("evidences", "array", True, "Evidence entries")],
     "Links to the updated dispute", ["dispute", "chargeback", "evidence", "contest"]),

    ("disputes", "send_dispute_message", "POST", "/v1/customer/disputes/{dispute_id}/send-message",
     "Send a message on a dispute",
     "Sends a message to the other party in a dispute conversation.",
     [p("dispute_id", "string", True, "Id of the dispute", "path"),
      p("message", "string", True, "Message text")],
     "Links to the updated dispute", ["dispute", "chargeback", "message"]),

    ("disputes", "make_dispute_offer", "POST", "/v1/customer/disputes/{dispute_id}/make-offer",
     "Make an offer to resolve a dispute",
     "Proposes a resolution (e.g. partial refund) to the buyer to settle a dispute.",
     [p("dispute_id", "string", True, "Id of the dispute", "path"),
      p("offer_type", "string", True, "e.g. REFUND, REFUND_WITH_RETURN"),
      p("amount", "number", False, "Offered refund amount")],
     "Links to the updated dispute", ["dispute", "chargeback", "offer", "resolve"]),

    ("disputes", "escalate_dispute", "POST", "/v1/customer/disputes/{dispute_id}/escalate",
     "Escalate a dispute to a claim",
     "Escalates an open inquiry dispute into a formal claim for PayPal to adjudicate.",
     [p("dispute_id", "string", True, "Id of the dispute", "path"),
      p("note", "string", False, "Reason for escalation")],
     "Links to the updated dispute", ["dispute", "chargeback", "escalate"]),

    # ---------------- Subscriptions / Billing ----------------
    ("subscriptions", "create_product", "POST", "/v1/catalogs/products",
     "Create a catalog product",
     "Creates a product in the catalog that subscription plans can reference.",
     [p("name", "string", True, "Product name"),
      p("type", "string", True, "PHYSICAL, DIGITAL or SERVICE"),
      p("description", "string", False, "Product description")],
     "Product object with id", ["subscription", "catalog", "product", "create"]),

    ("subscriptions", "create_plan", "POST", "/v1/billing/plans",
     "Create a billing plan",
     "Creates a billing plan with pricing and billing cycles for a product.",
     [p("product_id", "string", True, "Id of the product"),
      p("name", "string", True, "Plan name"),
      p("billing_cycles", "array", True, "Pricing and frequency cycles")],
     "Plan object with id", ["subscription", "billing", "plan", "create"]),

    ("subscriptions", "create_subscription", "POST", "/v1/billing/subscriptions",
     "Create a subscription",
     "Subscribes a customer to a billing plan and returns an approval link.",
     [p("plan_id", "string", True, "Id of the billing plan"),
      p("subscriber_email", "string", False, "Subscriber email"),
      p("start_time", "string", False, "When billing should start")],
     "Subscription object with approval link", ["subscription", "billing", "create", "recurring"]),

    ("subscriptions", "get_subscription", "GET", "/v1/billing/subscriptions/{subscription_id}",
     "Get subscription details",
     "Retrieves the status and details of a subscription.",
     [p("subscription_id", "string", True, "Id of the subscription", "path")],
     "Subscription object", ["subscription", "billing", "get", "status"]),

    ("subscriptions", "cancel_subscription", "POST", "/v1/billing/subscriptions/{subscription_id}/cancel",
     "Cancel a subscription",
     "Cancels an active subscription so no further billing occurs.",
     [p("subscription_id", "string", True, "Id of the subscription", "path"),
      p("reason", "string", False, "Cancellation reason")],
     "Empty 204 on success", ["subscription", "billing", "cancel", "recurring"]),

    ("subscriptions", "suspend_subscription", "POST", "/v1/billing/subscriptions/{subscription_id}/suspend",
     "Suspend a subscription",
     "Temporarily pauses billing for an active subscription.",
     [p("subscription_id", "string", True, "Id of the subscription", "path"),
      p("reason", "string", False, "Suspension reason")],
     "Empty 204 on success", ["subscription", "billing", "suspend", "pause"]),

    ("subscriptions", "activate_subscription", "POST", "/v1/billing/subscriptions/{subscription_id}/activate",
     "Activate a suspended subscription",
     "Reactivates a suspended subscription so billing resumes.",
     [p("subscription_id", "string", True, "Id of the subscription", "path"),
      p("reason", "string", False, "Reason for reactivation")],
     "Empty 204 on success", ["subscription", "billing", "activate", "resume"]),

    ("subscriptions", "list_plans", "GET", "/v1/billing/plans",
     "List billing plans",
     "Lists billing plans for the merchant with pagination.",
     [p("page_size", "integer", False, "Results per page", "query"),
      p("product_id", "string", False, "Filter by product", "query")],
     "List of plans", ["subscription", "billing", "plan", "list"]),

    # ---------------- Reporting / Transaction search ----------------
    ("reporting", "search_transactions", "GET", "/v1/reporting/transactions",
     "Search transaction history",
     "Searches transaction history within a date range; used for sales volume and reconciliation.",
     [p("start_date", "string", True, "Start of range (ISO 8601)", "query"),
      p("end_date", "string", True, "End of range (ISO 8601)", "query"),
      p("transaction_status", "string", False, "Filter e.g. S (success)", "query"),
      p("fields", "string", False, "Which fields to include", "query")],
     "Transactions with amounts and totals", ["report", "reporting", "transaction", "sales", "volume", "search"]),

    ("reporting", "get_account_balances", "GET", "/v1/reporting/balances",
     "Get account balances",
     "Retrieves current available and pending balances per currency for the account.",
     [p("as_of_time", "string", False, "Balance as of a point in time", "query"),
      p("currency_code", "string", False, "Filter to one currency", "query")],
     "Balances per currency", ["report", "reporting", "balance", "account"]),

    ("reporting", "list_transaction_details", "GET", "/v1/reporting/transactions/{transaction_id}",
     "Get a single transaction",
     "Retrieves the full details of one transaction by id.",
     [p("transaction_id", "string", True, "Id of the transaction", "path")],
     "Transaction detail object", ["report", "reporting", "transaction", "get"]),

    # ---------------- Webhooks ----------------
    ("webhooks", "create_webhook", "POST", "/v1/notifications/webhooks",
     "Create a webhook",
     "Registers a webhook endpoint URL to receive event notifications.",
     [p("url", "string", True, "HTTPS endpoint to receive events"),
      p("event_types", "array", True, "Event type names to subscribe to")],
     "Webhook object with id", ["webhook", "notification", "create", "event"]),

    ("webhooks", "list_webhooks", "GET", "/v1/notifications/webhooks",
     "List webhooks",
     "Lists all registered webhook endpoints for the app.",
     [], "List of webhooks", ["webhook", "notification", "list"]),

    ("webhooks", "delete_webhook", "DELETE", "/v1/notifications/webhooks/{webhook_id}",
     "Delete a webhook",
     "Removes a registered webhook endpoint.",
     [p("webhook_id", "string", True, "Id of the webhook", "path")],
     "Empty 204 on success", ["webhook", "notification", "delete"]),

    ("webhooks", "list_webhook_events", "GET", "/v1/notifications/webhooks-events",
     "List webhook events",
     "Lists webhook event notifications, useful for auditing what was delivered.",
     [p("page_size", "integer", False, "Results per page", "query"),
      p("event_type", "string", False, "Filter by event type", "query")],
     "List of event notifications", ["webhook", "notification", "event", "list", "audit"]),

    ("webhooks", "resend_webhook_event", "POST", "/v1/notifications/webhooks-events/{event_id}/resend",
     "Resend a webhook event",
     "Re-delivers a webhook event notification to subscribed endpoints.",
     [p("event_id", "string", True, "Id of the event", "path")],
     "Event notification object", ["webhook", "notification", "resend", "event"]),

    # ---------------- Identity ----------------
    ("identity", "get_user_info", "GET", "/v1/identity/oauth2/userinfo",
     "Get authenticated user info",
     "Returns profile information for the authenticated PayPal user (OpenID Connect).",
     [p("schema", "string", False, "openid schema version", "query")],
     "User profile object", ["identity", "user", "profile", "oauth"]),

    ("identity", "generate_access_token", "POST", "/v1/oauth2/token",
     "Generate an OAuth access token",
     "Exchanges client credentials for an OAuth2 access token used to authorize API calls.",
     [p("grant_type", "string", True, "e.g. client_credentials")],
     "Access token object", ["identity", "oauth", "token", "auth"]),

    ("identity", "list_merchant_tracking", "GET", "/v1/shipping/trackers",
     "List shipment trackers",
     "Lists shipment tracking records the merchant has added to transactions.",
     [p("transaction_id", "string", False, "Filter by transaction", "query")],
     "List of trackers", ["shipping", "tracking", "list"]),

    ("identity", "add_tracking", "POST", "/v1/shipping/trackers-batch",
     "Add shipment tracking",
     "Adds tracking numbers and carriers to one or more transactions.",
     [p("trackers", "array", True, "Tracking entries with transaction id and number")],
     "Tracker batch object", ["shipping", "tracking", "add"]),
]


def build():
    tools = []
    for domain, name, method, path, summary, desc, params, returns, tags in TOOLS:
        tools.append({
            "id": f"{domain}.{name}",
            "name": name,
            "domain": domain,
            "service": "paypal",
            "method": method,
            "path": path,
            "summary": summary,
            "description": desc,
            "parameters": params,
            "returns": returns,
            "tags": tags,
        })
    return {
        "service": "paypal",
        "base_url": "https://api-m.sandbox.paypal.com",
        "source": "Modeled on PayPal public REST APIs / official Postman collection",
        "tool_count": len(tools),
        "tools": tools,
    }


if __name__ == "__main__":
    catalog = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    domains = sorted({t["domain"] for t in catalog["tools"]})
    print(f"Wrote {catalog['tool_count']} tools across {len(domains)} domains -> {OUT}")
    print("Domains:", ", ".join(domains))
