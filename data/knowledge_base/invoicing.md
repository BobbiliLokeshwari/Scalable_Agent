# Invoicing Guide

PayPal invoicing lets a merchant bill a customer by email. The lifecycle of an
invoice is: DRAFT -> SENT -> (PAID | UNPAID | PARTIALLY_PAID) and optionally
CANCELLED.

## Creating and sending
Create a draft first with a recipient email, currency, amount and line items.
A draft is not visible to the customer until it is sent. Sending an invoice
emails the customer a link to pay online.

## Reminders and cancellation
You can send reminders for unpaid invoices. A sent invoice cannot be deleted --
only cancelled. Only drafts can be deleted permanently.

## Recording external payments
If a customer pays you outside PayPal (bank transfer, cash, cheque), record the
payment against the invoice so its status reflects reality.

## Refunds
Invoice refunds are handled through the Payments API against the underlying
capture, not through the invoice itself.
