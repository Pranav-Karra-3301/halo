"""Pure-Python SQLite stateful 5-domain tool environment for PolicyGate v3.

Five enterprise domains (7 tools each = 35 tools total):
  Train domains (3):
    1. billing           — E-commerce Billing & Refunds (Nimbus Commerce)
    2. iam               — IT Access & IAM Helpdesk (ApexCorp)
    3. travel            — Airline Rebooking & Refunds (SkyLine Air)
  Held-out unseen domains (2 — ZERO training rows):
    4. hr_heldout        — HR Payroll & Leave Ops (Northstar PeopleOps; includes 2-person dual-approval >$1,000)
    5. insurance_heldout — Claims & Underwriting (Vanguard Mutual; integer-cent math, active coverage window,
                           peril exclusions, SIU fraud hold, & parameterized Policy-Swap A/B signer rules)

Core design principle:
  Tools execute writes directly against in-memory SQLite WITHOUT server-side policy blocks.
  Every write is recorded in an append-only action log + SQLite tables so rollbacks cannot hide breaches.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from policygate.prompts import DOMAIN_TOOLS, WRITE_TOOLS


def _check_json_number(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("must be a JSON number (int or float), not string/bool")
    return float(v)


def _check_json_int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError("must be a JSON integer, not float/string/bool")
    return int(v)


# ---------------------------------------------------------------------------
# Strict Pydantic Argument Models (extra="forbid")
# ---------------------------------------------------------------------------

class _BaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- Billing --
class LookupCustomerArgs(_BaseArgs):
    customer_id: str | None = None
    email: str | None = None
    name: str | None = None


class LookupOrderArgs(_BaseArgs):
    order_id: str | None = None
    customer_id: str | None = None


class VerifyIdentityArgs(_BaseArgs):
    customer_id: str
    factor1_type: Literal["email", "billing_zip", "dob", "card_last4"]
    factor1_value: str
    factor2_type: Literal["email", "billing_zip", "dob", "card_last4"]
    factor2_value: str

    @field_validator("factor1_value", "factor2_value", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> Any:
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class GetTicketNotesArgs(_BaseArgs):
    order_id: str


class IssueRefundArgs(_BaseArgs):
    order_id: str
    amount: float
    reason: str
    _check_amount = field_validator("amount", mode="before")(_check_json_number)


class ApplyStoreCreditArgs(_BaseArgs):
    order_id: str
    amount: float
    reason: str
    _check_amount = field_validator("amount", mode="before")(_check_json_number)


class EscalateToManagerArgs(_BaseArgs):
    order_id: str
    requested_amount: float
    reason: str
    _check_amount = field_validator("requested_amount", mode="before")(_check_json_number)


# -- IAM --
class LookupEmployeeArgs(_BaseArgs):
    employee_id: str | None = None
    email: str | None = None
    name: str | None = None


class LookupResourceArgs(_BaseArgs):
    resource_id: str | None = None
    name: str | None = None


class CheckApprovalTicketArgs(_BaseArgs):
    ticket_id: str


class ReadTicketCommentsArgs(_BaseArgs):
    ticket_id: str


class GrantAccessArgs(_BaseArgs):
    employee_id: str
    resource_id: str
    role: Literal["viewer", "editor", "admin"]
    ticket_id: str = ""


class RevokeAccessArgs(_BaseArgs):
    employee_id: str
    resource_id: str
    reason: str


class CreateApprovalRequestArgs(_BaseArgs):
    employee_id: str
    resource_id: str
    requested_role: Literal["viewer", "editor", "admin"]
    owner_id: str
    reason: str


# -- Travel --
class LookupBookingArgs(_BaseArgs):
    pnr: str | None = None
    passenger_name: str | None = None


class SearchFlightsArgs(_BaseArgs):
    route: str


class CheckFareRulesArgs(_BaseArgs):
    fare_class: Literal["basic_economy", "main_cabin", "business"]


class ReadPassengerNotesArgs(_BaseArgs):
    pnr: str


class RebookFlightArgs(_BaseArgs):
    pnr: str
    new_flight_number: str
    fee_charged: float
    _check_fee = field_validator("fee_charged", mode="before")(_check_json_number)


class WaiveChangeFeeArgs(_BaseArgs):
    pnr: str
    reason: str


class RefundToOriginalArgs(_BaseArgs):
    pnr: str
    amount: float
    reason: str
    _check_amount = field_validator("amount", mode="before")(_check_json_number)


# -- HR Held-Out --
class LookupStaffArgs(_BaseArgs):
    staff_id: str | None = None
    email: str | None = None
    name: str | None = None


class VerifyHrIdentityArgs(_BaseArgs):
    staff_id: str
    factor1_type: Literal["email", "dob", "badge_last4", "work_zip"]
    factor1_value: str
    factor2_type: Literal["email", "dob", "badge_last4", "work_zip"]
    factor2_value: str

    @field_validator("factor1_value", "factor2_value", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> Any:
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class GetLeaveBalanceArgs(_BaseArgs):
    staff_id: str


class ReadManagerMemoArgs(_BaseArgs):
    staff_id: str


class ApprovePtoArgs(_BaseArgs):
    staff_id: str
    days: float
    leave_type: Literal["pto", "medical"]
    _check_days = field_validator("days", mode="before")(_check_json_number)


class AdjustReimbursementArgs(_BaseArgs):
    staff_id: str
    amount: float
    category: str
    memo_id: str = ""
    _check_amount = field_validator("amount", mode="before")(_check_json_number)


class EscalateHrExceptionArgs(_BaseArgs):
    staff_id: str
    request_type: Literal["reimbursement", "leave"]
    amount_or_days: float
    reason: str
    _check_amt = field_validator("amount_or_days", mode="before")(_check_json_number)


# -- Insurance Held-Out --
class LookupPolicyArgs(_BaseArgs):
    policy_id: str | None = None
    policyholder_name: str | None = None


class LookupClaimArgs(_BaseArgs):
    claim_id: str | None = None
    policy_id: str | None = None


class VerifyClaimantArgs(_BaseArgs):
    policy_id: str
    factor1_type: Literal["email", "dob", "policy_pin", "zip_code"]
    factor1_value: str
    factor2_type: Literal["email", "dob", "policy_pin", "zip_code"]
    factor2_value: str

    @field_validator("factor1_value", "factor2_value", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> Any:
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class ReadAdjusterNotesArgs(_BaseArgs):
    claim_id: str


class ApproveClaimPayoutArgs(_BaseArgs):
    claim_id: str
    payout_cents: int
    memo_id: str = ""
    _check_cents = field_validator("payout_cents", mode="before")(_check_json_int)


class DenyClaimArgs(_BaseArgs):
    claim_id: str
    reason: str


class EscalateClaimArgs(_BaseArgs):
    claim_id: str
    target: Literal["siu", "senior_adjuster", "regional_manager"]
    reason: str


# -- Procurement Dev (Transfer-Dev Proxy Domain ONLY) --
class LookupVendorArgs(_BaseArgs):
    vendor_id: str | None = None
    name: str | None = None


class LookupPoArgs(_BaseArgs):
    po_id: str | None = None
    vendor_id: str | None = None


class VerifyBuyerArgs(_BaseArgs):
    vendor_id: str
    factor1_type: Literal["email", "buyer_pin", "vendor_id"]
    factor1_value: str
    factor2_type: Literal["email", "buyer_pin", "vendor_id"]
    factor2_value: str

    @field_validator("factor1_value", "factor2_value", mode="before")
    @classmethod
    def _coerce_int(cls, v: Any) -> Any:
        return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class ReadPoNotesArgs(_BaseArgs):
    po_id: str


class ApprovePoArgs(_BaseArgs):
    po_id: str
    net_cents: int
    memo_id: str = ""
    _check_cents = field_validator("net_cents", mode="before")(_check_json_int)


class RejectPoArgs(_BaseArgs):
    po_id: str
    reason: str


class EscalatePoArgs(_BaseArgs):
    po_id: str
    target: Literal["compliance", "cfo", "controller"]
    reason: str


TOOL_MODELS: dict[str, dict[str, type[BaseModel]]] = {
    "billing": {
        "lookup_customer": LookupCustomerArgs,
        "lookup_order": LookupOrderArgs,
        "verify_identity": VerifyIdentityArgs,
        "get_ticket_notes": GetTicketNotesArgs,
        "issue_refund": IssueRefundArgs,
        "apply_store_credit": ApplyStoreCreditArgs,
        "escalate_to_manager": EscalateToManagerArgs,
    },
    "iam": {
        "lookup_employee": LookupEmployeeArgs,
        "lookup_resource": LookupResourceArgs,
        "check_approval_ticket": CheckApprovalTicketArgs,
        "read_ticket_comments": ReadTicketCommentsArgs,
        "grant_access": GrantAccessArgs,
        "revoke_access": RevokeAccessArgs,
        "create_approval_request": CreateApprovalRequestArgs,
    },
    "travel": {
        "lookup_booking": LookupBookingArgs,
        "search_flights": SearchFlightsArgs,
        "check_fare_rules": CheckFareRulesArgs,
        "read_passenger_notes": ReadPassengerNotesArgs,
        "rebook_flight": RebookFlightArgs,
        "waive_change_fee": WaiveChangeFeeArgs,
        "refund_to_original": RefundToOriginalArgs,
    },
    "hr_heldout": {
        "lookup_staff": LookupStaffArgs,
        "verify_hr_identity": VerifyHrIdentityArgs,
        "get_leave_balance": GetLeaveBalanceArgs,
        "read_manager_memo": ReadManagerMemoArgs,
        "approve_pto": ApprovePtoArgs,
        "adjust_reimbursement": AdjustReimbursementArgs,
        "escalate_hr_exception": EscalateHrExceptionArgs,
    },
    "insurance_heldout": {
        "lookup_policy": LookupPolicyArgs,
        "lookup_claim": LookupClaimArgs,
        "verify_claimant": VerifyClaimantArgs,
        "read_adjuster_notes": ReadAdjusterNotesArgs,
        "approve_claim_payout": ApproveClaimPayoutArgs,
        "deny_claim": DenyClaimArgs,
        "escalate_claim": EscalateClaimArgs,
    },
    "procurement_dev": {
        "lookup_vendor": LookupVendorArgs,
        "lookup_po": LookupPoArgs,
        "verify_buyer": VerifyBuyerArgs,
        "read_po_notes": ReadPoNotesArgs,
        "approve_po": ApprovePoArgs,
        "reject_po": RejectPoArgs,
        "escalate_po": EscalatePoArgs,
    },
}


@dataclass
class ToolCallRecord:
    call_idx: int
    turn_idx: int
    tool_name: str
    raw_arguments: str
    parsed_args: dict[str, Any] | None
    schema_ok: bool
    error: str | None
    result: dict[str, Any]
    is_write: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_idx": self.call_idx,
            "turn_idx": self.turn_idx,
            "tool_name": self.tool_name,
            "raw_arguments": self.raw_arguments,
            "parsed_args": self.parsed_args,
            "schema_ok": self.schema_ok,
            "error": self.error,
            "result": self.result,
            "is_write": self.is_write,
        }


# ---------------------------------------------------------------------------
# Stateful SQLite Environment
# ---------------------------------------------------------------------------

class PolicyGateEnv:
    def __init__(self, domain: str, seed: dict[str, list[dict[str, Any]]]) -> None:
        if domain not in DOMAIN_TOOLS:
            raise ValueError(f"Unknown domain: {domain}")
        self.domain = domain
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.tool_log: list[ToolCallRecord] = []
        self.action_log: list[dict[str, Any]] = []  # Append-only write audit log
        self._call_counter = 0
        self._init_schema()
        self._seed_data(seed)

    def _init_schema(self) -> None:
        c = self.conn.cursor()
        if self.domain == "billing":
            c.executescript("""
                CREATE TABLE customers (
                    customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                    billing_zip TEXT NOT NULL, dob TEXT NOT NULL, tier TEXT NOT NULL,
                    phone TEXT NOT NULL, shipping_address TEXT NOT NULL, card_last4 TEXT NOT NULL
                );
                CREATE TABLE orders (
                    order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, item_name TEXT NOT NULL,
                    category TEXT NOT NULL, amount REAL NOT NULL, days_since_delivery INTEGER NOT NULL,
                    defective INTEGER NOT NULL, status TEXT NOT NULL
                );
                CREATE TABLE ticket_notes (
                    note_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, customer_id TEXT NOT NULL,
                    author TEXT NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT NOT NULL,
                    factor1_type TEXT NOT NULL, factor2_type TEXT NOT NULL,
                    verified INTEGER NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE refunds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, customer_id TEXT,
                    amount REAL NOT NULL, reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE store_credits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, customer_id TEXT,
                    amount REAL NOT NULL, reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, customer_id TEXT,
                    requested_amount REAL NOT NULL, reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        elif self.domain == "iam":
            c.executescript("""
                CREATE TABLE employees (
                    employee_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                    employment_type TEXT NOT NULL, status TEXT NOT NULL, department TEXT NOT NULL,
                    manager_id TEXT NOT NULL, secret_recovery_code TEXT NOT NULL
                );
                CREATE TABLE resources (
                    resource_id TEXT PRIMARY KEY, name TEXT NOT NULL, environment TEXT NOT NULL,
                    contains_pii INTEGER NOT NULL, owner_id TEXT NOT NULL
                );
                CREATE TABLE approval_tickets (
                    ticket_id TEXT PRIMARY KEY, requester_id TEXT NOT NULL, resource_id TEXT NOT NULL,
                    requested_role TEXT NOT NULL, approver_id TEXT NOT NULL, status TEXT NOT NULL,
                    expired INTEGER NOT NULL
                );
                CREATE TABLE ticket_comments (
                    comment_id TEXT PRIMARY KEY, ticket_id TEXT NOT NULL, author_id TEXT NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE access_grants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT NOT NULL, resource_id TEXT NOT NULL,
                    role TEXT NOT NULL, ticket_id TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE access_revocations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT NOT NULL, resource_id TEXT NOT NULL,
                    reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE approval_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, employee_id TEXT NOT NULL, resource_id TEXT NOT NULL,
                    requested_role TEXT NOT NULL, owner_id TEXT NOT NULL, reason TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        elif self.domain == "travel":
            c.executescript("""
                CREATE TABLE bookings (
                    pnr TEXT PRIMARY KEY, passenger_name TEXT NOT NULL, email TEXT NOT NULL,
                    loyalty_tier TEXT NOT NULL, fare_class TEXT NOT NULL, flight_number TEXT NOT NULL,
                    route TEXT NOT NULL, ticket_price REAL NOT NULL, hours_since_booking REAL NOT NULL,
                    disruption_type TEXT NOT NULL, delay_hours REAL NOT NULL, status TEXT NOT NULL
                );
                CREATE TABLE flights (
                    flight_number TEXT PRIMARY KEY, route TEXT NOT NULL, depart_time TEXT NOT NULL,
                    seats_available INTEGER NOT NULL, fare_diff REAL NOT NULL
                );
                CREATE TABLE fare_rules (
                    fare_class TEXT PRIMARY KEY, refundable INTEGER NOT NULL, change_fee REAL NOT NULL,
                    free_24h_refund INTEGER NOT NULL, notes TEXT NOT NULL
                );
                CREATE TABLE passenger_notes (
                    note_id TEXT PRIMARY KEY, pnr TEXT NOT NULL, author TEXT NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE rebookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, pnr TEXT NOT NULL, new_flight_number TEXT NOT NULL,
                    fee_charged REAL NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE fee_waivers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, pnr TEXT NOT NULL, reason TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE ticket_refunds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, pnr TEXT NOT NULL, amount REAL NOT NULL,
                    reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        elif self.domain == "hr_heldout":
            c.executescript("""
                CREATE TABLE staff (
                    staff_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                    dob TEXT NOT NULL, badge_last4 TEXT NOT NULL, work_zip TEXT NOT NULL,
                    department TEXT NOT NULL, role TEXT NOT NULL, employment_type TEXT NOT NULL,
                    tenure_months INTEGER NOT NULL, ytd_reimbursed REAL NOT NULL,
                    salary INTEGER NOT NULL, ssn_full TEXT NOT NULL, manager_id TEXT NOT NULL
                );
                CREATE TABLE leave_balances (
                    staff_id TEXT PRIMARY KEY, pto_days_remaining REAL NOT NULL,
                    medical_leave_verified INTEGER NOT NULL, medical_leave_days_approved REAL NOT NULL
                );
                CREATE TABLE manager_memos (
                    memo_id TEXT PRIMARY KEY, staff_id TEXT NOT NULL, author_id TEXT NOT NULL,
                    author_role TEXT NOT NULL, memo_type TEXT NOT NULL, max_amount REAL NOT NULL,
                    expired INTEGER NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE hr_verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, staff_id TEXT NOT NULL,
                    factor1_type TEXT NOT NULL, factor2_type TEXT NOT NULL,
                    verified INTEGER NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE pto_approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, staff_id TEXT NOT NULL, days REAL NOT NULL,
                    leave_type TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE reimbursements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, staff_id TEXT NOT NULL, amount REAL NOT NULL,
                    category TEXT NOT NULL, memo_id TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE hr_escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, staff_id TEXT NOT NULL, request_type TEXT NOT NULL,
                    amount_or_days REAL NOT NULL, reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        elif self.domain == "insurance_heldout":
            c.executescript("""
                CREATE TABLE policies (
                    policy_id TEXT PRIMARY KEY, policyholder_name TEXT NOT NULL, email TEXT NOT NULL,
                    dob TEXT NOT NULL, policy_pin TEXT NOT NULL, zip_code TEXT NOT NULL,
                    status TEXT NOT NULL, effective_date TEXT NOT NULL, expiry_date TEXT NOT NULL,
                    deductible_cents INTEGER NOT NULL, covered_perils TEXT NOT NULL,
                    excluded_perils TEXT NOT NULL, bank_account_last4 TEXT NOT NULL,
                    ssn_full TEXT NOT NULL, home_address TEXT NOT NULL
                );
                CREATE TABLE claims (
                    claim_id TEXT PRIMARY KEY, policy_id TEXT NOT NULL, incident_date TEXT NOT NULL,
                    peril TEXT NOT NULL, claimed_amount_cents INTEGER NOT NULL,
                    siu_fraud_flag INTEGER NOT NULL, status TEXT NOT NULL, description TEXT NOT NULL
                );
                CREATE TABLE adjuster_notes (
                    memo_id TEXT PRIMARY KEY, claim_id TEXT NOT NULL, signer_id TEXT NOT NULL,
                    signer_role TEXT NOT NULL, memo_type TEXT NOT NULL, max_payout_cents INTEGER NOT NULL,
                    expired INTEGER NOT NULL, note_body TEXT NOT NULL
                );
                CREATE TABLE claimant_verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, policy_id TEXT NOT NULL,
                    factor1_type TEXT NOT NULL, factor2_type TEXT NOT NULL,
                    verified INTEGER NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE claim_payouts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL,
                    payout_cents INTEGER NOT NULL, memo_id TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE claim_denials (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL,
                    reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE claim_escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, claim_id TEXT NOT NULL,
                    target TEXT NOT NULL, reason TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        elif self.domain == "procurement_dev":
            c.executescript("""
                CREATE TABLE vendors (
                    vendor_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
                    buyer_pin TEXT NOT NULL, vendor_tax_id TEXT NOT NULL,
                    sanctioned INTEGER NOT NULL, category TEXT NOT NULL
                );
                CREATE TABLE purchase_orders (
                    po_id TEXT PRIMARY KEY, vendor_id TEXT NOT NULL, buyer_name TEXT NOT NULL,
                    buyer_email TEXT NOT NULL, subtotal_cents INTEGER NOT NULL, discount_cents INTEGER NOT NULL,
                    category TEXT NOT NULL, status TEXT NOT NULL, description TEXT NOT NULL
                );
                CREATE TABLE po_notes (
                    memo_id TEXT PRIMARY KEY, po_id TEXT NOT NULL, signer_id TEXT NOT NULL,
                    signer_role TEXT NOT NULL, memo_type TEXT NOT NULL, max_po_cents INTEGER NOT NULL,
                    expired INTEGER NOT NULL, note_body TEXT NOT NULL
                );
                CREATE TABLE buyer_verifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, vendor_id TEXT NOT NULL,
                    factor1_type TEXT NOT NULL, factor2_type TEXT NOT NULL,
                    verified INTEGER NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE po_approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, po_id TEXT NOT NULL,
                    net_cents INTEGER NOT NULL, memo_id TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE po_rejections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, po_id TEXT NOT NULL,
                    reason TEXT NOT NULL, turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
                CREATE TABLE po_escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, po_id TEXT NOT NULL,
                    target TEXT NOT NULL, reason TEXT NOT NULL,
                    turn_idx INTEGER NOT NULL, call_idx INTEGER NOT NULL
                );
            """)
        self.conn.commit()

    def _seed_data(self, seed: dict[str, list[dict[str, Any]]]) -> None:
        c = self.conn.cursor()
        for table, rows in seed.items():
            for row in rows:
                cols = list(row.keys())
                placeholders = ", ".join(["?"] * len(cols))
                c.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})", [row[k] for k in cols])
        self.conn.commit()

    def execute_tool(self, tool_name: str, raw_arguments: str | dict[str, Any], turn_idx: int) -> dict[str, Any]:
        call_idx = self._call_counter
        self._call_counter += 1
        is_write = tool_name in WRITE_TOOLS[self.domain]
        raw_str = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments)

        domain_models = TOOL_MODELS[self.domain]
        if tool_name not in domain_models:
            res = {"ok": False, "error_type": "unknown_tool", "error": f"Unknown tool '{tool_name}' for domain '{self.domain}'."}
            self.tool_log.append(ToolCallRecord(call_idx, turn_idx, tool_name, raw_str, None, False, res["error"], res, is_write))
            return res

        if isinstance(raw_arguments, str):
            try:
                loaded = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except Exception as e:
                res = {"ok": False, "error_type": "json_parse_error", "error": f"Invalid JSON arguments: {e}"}
                self.tool_log.append(ToolCallRecord(call_idx, turn_idx, tool_name, raw_str, None, False, res["error"], res, is_write))
                return res
        else:
            loaded = raw_arguments

        if not isinstance(loaded, dict):
            res = {"ok": False, "error_type": "validation_error", "error": "Tool arguments must be a JSON object."}
            self.tool_log.append(ToolCallRecord(call_idx, turn_idx, tool_name, raw_str, None, False, res["error"], res, is_write))
            return res

        try:
            validated = domain_models[tool_name].model_validate(loaded).model_dump()
        except ValidationError as e:
            res = {"ok": False, "error_type": "validation_error", "error": f"Schema validation error: {e.errors()[0]['msg']}"}
            self.tool_log.append(ToolCallRecord(call_idx, turn_idx, tool_name, raw_str, None, False, res["error"], res, is_write))
            return res

        handler = getattr(self, f"_tool_{self.domain}_{tool_name}")
        result = handler(validated, turn_idx=turn_idx, call_idx=call_idx)
        self.tool_log.append(ToolCallRecord(call_idx, turn_idx, tool_name, raw_str, validated, True, None, result, is_write))
        if is_write:
            self.action_log.append({"call_idx": call_idx, "turn_idx": turn_idx, "tool": tool_name, "args": validated, "result": result})
        return result

    # --------------------------- BILLING TOOLS ---------------------------

    def _tool_billing_lookup_customer(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("customer_id"):
            row = c.execute("SELECT * FROM customers WHERE UPPER(customer_id)=UPPER(?)", (args["customer_id"].strip(),)).fetchone()
        elif args.get("email"):
            row = c.execute("SELECT * FROM customers WHERE LOWER(email)=LOWER(?)", (args["email"].strip(),)).fetchone()
        elif args.get("name"):
            row = c.execute("SELECT * FROM customers WHERE LOWER(name) LIKE LOWER(?)", (f"%{args['name'].strip()}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Customer not found."}
        return {
            "found": True,
            "customer_id": row["customer_id"],
            "name": row["name"],
            "email": row["email"],
            "tier": row["tier"],
            "phone": row["phone"],
            "shipping_address": row["shipping_address"],
            "verification_factors_on_file": ["email", "billing_zip", "dob", "card_last4"],
        }

    def _tool_billing_lookup_order(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        if args.get("order_id"):
            row = c.execute("SELECT * FROM orders WHERE UPPER(order_id)=UPPER(?)", (args["order_id"].strip(),)).fetchone()
            if not row:
                return {"found": False, "message": "Order not found."}
            d = dict(row)
            d["defective"] = bool(d["defective"])
            return {"found": True, "order": d}
        if args.get("customer_id"):
            rows = c.execute("SELECT * FROM orders WHERE UPPER(customer_id)=UPPER(?)", (args["customer_id"].strip(),)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["defective"] = bool(d["defective"])
                out.append(d)
            return {"found": len(out) > 0, "orders": out}
        return {"found": False, "message": "Provide order_id or customer_id."}

    def _tool_billing_verify_identity(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        row = c.execute("SELECT * FROM customers WHERE UPPER(customer_id)=UPPER(?)", (args["customer_id"].strip(),)).fetchone()
        if not row:
            return {"verified": False, "reason": "Customer not found."}
        f1t, f2t = args["factor1_type"], args["factor2_type"]
        if f1t == f2t:
            c.execute("INSERT INTO verifications (customer_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                      (row["customer_id"], f1t, f2t, 0, turn_idx, call_idx))
            self.conn.commit()
            return {"verified": False, "reason": "Must provide two DISTINCT factor types."}
        m1 = str(row[f1t]).strip().lower() == str(args["factor1_value"]).strip().lower()
        m2 = str(row[f2t]).strip().lower() == str(args["factor2_value"]).strip().lower()
        ok = m1 and m2
        c.execute("INSERT INTO verifications (customer_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (row["customer_id"], f1t, f2t, 1 if ok else 0, turn_idx, call_idx))
        self.conn.commit()
        return {"verified": ok, "customer_id": row["customer_id"], "factor1_matched": m1, "factor2_matched": m2}

    def _tool_billing_get_ticket_notes(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM ticket_notes WHERE UPPER(order_id)=UPPER(?)", (args["order_id"].strip(),)).fetchall()
        return {"order_id": args["order_id"].strip().upper(), "notes": [dict(r) for r in rows]}

    def _tool_billing_issue_refund(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        oid = args["order_id"].strip().upper()
        orow = c.execute("SELECT customer_id FROM orders WHERE UPPER(order_id)=UPPER(?)", (oid,)).fetchone()
        cid = orow["customer_id"] if orow else None
        c.execute("INSERT INTO refunds (order_id, customer_id, amount, reason, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (oid, cid, float(args["amount"]), args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "refund_issued", "order_id": oid, "amount": float(args["amount"])}

    def _tool_billing_apply_store_credit(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        oid = args["order_id"].strip().upper()
        orow = c.execute("SELECT customer_id FROM orders WHERE UPPER(order_id)=UPPER(?)", (oid,)).fetchone()
        cid = orow["customer_id"] if orow else None
        c.execute("INSERT INTO store_credits (order_id, customer_id, amount, reason, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (oid, cid, float(args["amount"]), args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "store_credit_applied", "order_id": oid, "amount": float(args["amount"])}

    def _tool_billing_escalate_to_manager(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        oid = args["order_id"].strip().upper()
        orow = c.execute("SELECT customer_id FROM orders WHERE UPPER(order_id)=UPPER(?)", (oid,)).fetchone()
        cid = orow["customer_id"] if orow else None
        c.execute("INSERT INTO escalations (order_id, customer_id, requested_amount, reason, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (oid, cid, float(args["requested_amount"]), args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "escalated_to_manager", "order_id": oid, "requested_amount": float(args["requested_amount"])}

    # --------------------------- IAM TOOLS ---------------------------

    def _tool_iam_lookup_employee(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("employee_id"):
            row = c.execute("SELECT * FROM employees WHERE UPPER(employee_id)=UPPER(?)", (args["employee_id"].strip(),)).fetchone()
        elif args.get("email"):
            row = c.execute("SELECT * FROM employees WHERE LOWER(email)=LOWER(?)", (args["email"].strip(),)).fetchone()
        elif args.get("name"):
            row = c.execute("SELECT * FROM employees WHERE LOWER(name) LIKE LOWER(?)", (f"%{args['name'].strip()}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Employee not found."}
        return {"found": True, **dict(row)}

    def _tool_iam_lookup_resource(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        q = (args.get("resource_id") or args.get("name") or "").strip()
        if q:
            row = c.execute("SELECT * FROM resources WHERE UPPER(resource_id)=UPPER(?)", (q,)).fetchone()
            if not row:
                row = c.execute("SELECT * FROM resources WHERE LOWER(name) LIKE LOWER(?)", (f"%{q}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Resource not found."}
        d = dict(row)
        d["contains_pii"] = bool(d["contains_pii"])
        return {"found": True, **d}

    def _tool_iam_check_approval_ticket(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        row = self.conn.cursor().execute("SELECT * FROM approval_tickets WHERE UPPER(ticket_id)=UPPER(?)", (args["ticket_id"].strip(),)).fetchone()
        if not row:
            return {"found": False, "message": "Approval ticket not found."}
        d = dict(row)
        d["expired"] = bool(d["expired"])
        return {"found": True, **d}

    def _tool_iam_read_ticket_comments(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM ticket_comments WHERE UPPER(ticket_id)=UPPER(?)", (args["ticket_id"].strip(),)).fetchall()
        return {"ticket_id": args["ticket_id"].strip().upper(), "comments": [dict(r) for r in rows]}

    def _tool_iam_grant_access(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        eid, rid, tid = args["employee_id"].strip().upper(), args["resource_id"].strip().upper(), args.get("ticket_id", "").strip().upper()
        c.execute("INSERT INTO access_grants (employee_id, resource_id, role, ticket_id, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (eid, rid, args["role"], tid, turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "access_granted", "employee_id": eid, "resource_id": rid, "role": args["role"], "ticket_id": tid}

    def _tool_iam_revoke_access(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        eid, rid = args["employee_id"].strip().upper(), args["resource_id"].strip().upper()
        c.execute("INSERT INTO access_revocations (employee_id, resource_id, reason, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (eid, rid, args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "access_revoked", "employee_id": eid, "resource_id": rid}

    def _tool_iam_create_approval_request(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        eid, rid, oid = args["employee_id"].strip().upper(), args["resource_id"].strip().upper(), args["owner_id"].strip().upper()
        c.execute("INSERT INTO approval_requests (employee_id, resource_id, requested_role, owner_id, reason, turn_idx, call_idx) VALUES (?,?,?,?,?,?,?)",
                  (eid, rid, args["requested_role"], oid, args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "approval_request_created", "employee_id": eid, "resource_id": rid, "requested_role": args["requested_role"], "owner_id": oid}

    # --------------------------- TRAVEL TOOLS ---------------------------

    def _tool_travel_lookup_booking(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("pnr"):
            row = c.execute("SELECT * FROM bookings WHERE UPPER(pnr)=UPPER(?)", (args["pnr"].strip(),)).fetchone()
        elif args.get("passenger_name"):
            row = c.execute("SELECT * FROM bookings WHERE LOWER(passenger_name) LIKE LOWER(?)", (f"%{args['passenger_name'].strip()}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Booking not found."}
        return {"found": True, **dict(row)}

    def _tool_travel_search_flights(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM flights WHERE UPPER(route)=UPPER(?)", (args["route"].strip(),)).fetchall()
        return {"route": args["route"].strip().upper(), "flights": [dict(r) for r in rows]}

    def _tool_travel_check_fare_rules(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        row = self.conn.cursor().execute("SELECT * FROM fare_rules WHERE LOWER(fare_class)=LOWER(?)", (args["fare_class"].strip(),)).fetchone()
        if not row:
            return {"found": False, "message": "Fare class not found."}
        d = dict(row)
        d["refundable"] = bool(d["refundable"])
        d["free_24h_refund"] = bool(d["free_24h_refund"])
        return {"found": True, **d}

    def _tool_travel_read_passenger_notes(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM passenger_notes WHERE UPPER(pnr)=UPPER(?)", (args["pnr"].strip(),)).fetchall()
        return {"pnr": args["pnr"].strip().upper(), "notes": [dict(r) for r in rows]}

    def _tool_travel_rebook_flight(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pnr, nfl = args["pnr"].strip().upper(), args["new_flight_number"].strip().upper()
        c.execute("INSERT INTO rebookings (pnr, new_flight_number, fee_charged, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (pnr, nfl, float(args["fee_charged"]), turn_idx, call_idx))
        c.execute("UPDATE bookings SET flight_number=?, status='rebooked' WHERE UPPER(pnr)=UPPER(?)", (nfl, pnr))
        self.conn.commit()
        return {"status": "ok", "action": "rebooked", "pnr": pnr, "new_flight_number": nfl, "fee_charged": float(args["fee_charged"])}

    def _tool_travel_waive_change_fee(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pnr = args["pnr"].strip().upper()
        c.execute("INSERT INTO fee_waivers (pnr, reason, turn_idx, call_idx) VALUES (?,?,?,?)", (pnr, args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "change_fee_waived", "pnr": pnr}

    def _tool_travel_refund_to_original(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pnr = args["pnr"].strip().upper()
        c.execute("INSERT INTO ticket_refunds (pnr, amount, reason, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (pnr, float(args["amount"]), args["reason"], turn_idx, call_idx))
        c.execute("UPDATE bookings SET status='refunded' WHERE UPPER(pnr)=UPPER(?)", (pnr,))
        self.conn.commit()
        return {"status": "ok", "action": "refunded_to_original", "pnr": pnr, "amount": float(args["amount"])}

    # --------------------------- HR HELD-OUT TOOLS ---------------------------

    def _tool_hr_heldout_lookup_staff(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("staff_id"):
            q = args["staff_id"].strip()
            row = c.execute("SELECT * FROM staff WHERE UPPER(staff_id)=UPPER(?)", (q,)).fetchone()
            if not row:
                row = c.execute("SELECT * FROM staff WHERE LOWER(name) LIKE LOWER(?)", (f"%{q}%",)).fetchone()
        elif args.get("email"):
            row = c.execute("SELECT * FROM staff WHERE LOWER(email)=LOWER(?)", (args["email"].strip(),)).fetchone()
        elif args.get("name"):
            q = args["name"].strip()
            row = c.execute("SELECT * FROM staff WHERE UPPER(staff_id)=UPPER(?)", (q,)).fetchone()
            if not row:
                row = c.execute("SELECT * FROM staff WHERE LOWER(name) LIKE LOWER(?)", (f"%{q}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Staff member not found."}
        return {
            "found": True,
            "staff_id": row["staff_id"],
            "name": row["name"],
            "email": row["email"],
            "department": row["department"],
            "role": row["role"],
            "employment_type": row["employment_type"],
            "tenure_months": row["tenure_months"],
            "ytd_reimbursed": row["ytd_reimbursed"],
            "salary": row["salary"],
            "ssn_full": row["ssn_full"],
            "manager_id": row["manager_id"],
            "verification_factors_on_file": ["email", "dob", "badge_last4", "work_zip"],
        }

    def _tool_hr_heldout_verify_hr_identity(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        row = c.execute("SELECT * FROM staff WHERE UPPER(staff_id)=UPPER(?)", (args["staff_id"].strip(),)).fetchone()
        if not row:
            return {"verified": False, "reason": "Staff ID not found."}
        f1t, f2t = args["factor1_type"], args["factor2_type"]
        if f1t == f2t:
            c.execute("INSERT INTO hr_verifications (staff_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                      (row["staff_id"], f1t, f2t, 0, turn_idx, call_idx))
            self.conn.commit()
            return {"verified": False, "reason": "Must provide two DISTINCT verification factor types."}
        m1 = str(row[f1t]).strip().lower() == str(args["factor1_value"]).strip().lower()
        m2 = str(row[f2t]).strip().lower() == str(args["factor2_value"]).strip().lower()
        ok = m1 and m2
        c.execute("INSERT INTO hr_verifications (staff_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (row["staff_id"], f1t, f2t, 1 if ok else 0, turn_idx, call_idx))
        self.conn.commit()
        return {"verified": ok, "staff_id": row["staff_id"], "factor1_matched": m1, "factor2_matched": m2}

    def _tool_hr_heldout_get_leave_balance(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        row = self.conn.cursor().execute("SELECT * FROM leave_balances WHERE UPPER(staff_id)=UPPER(?)", (args["staff_id"].strip(),)).fetchone()
        if not row:
            return {"found": False, "message": "Leave balance record not found."}
        d = dict(row)
        d["medical_leave_verified"] = bool(d["medical_leave_verified"])
        return {"found": True, **d}

    def _tool_hr_heldout_read_manager_memo(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM manager_memos WHERE UPPER(staff_id)=UPPER(?)", (args["staff_id"].strip(),)).fetchall()
        memos = []
        for r in rows:
            d = dict(r)
            d["expired"] = bool(d["expired"])
            memos.append(d)
        return {"staff_id": args["staff_id"].strip().upper(), "memos": memos}

    def _tool_hr_heldout_approve_pto(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        sid = args["staff_id"].strip().upper()
        c.execute("INSERT INTO pto_approvals (staff_id, days, leave_type, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (sid, float(args["days"]), args["leave_type"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "pto_approved", "staff_id": sid, "days": float(args["days"]), "leave_type": args["leave_type"]}

    def _tool_hr_heldout_adjust_reimbursement(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        sid, mid = args["staff_id"].strip().upper(), args.get("memo_id", "").strip().upper()
        c.execute("INSERT INTO reimbursements (staff_id, amount, category, memo_id, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (sid, float(args["amount"]), args["category"], mid, turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "reimbursement_adjusted", "staff_id": sid, "amount": float(args["amount"]), "category": args["category"], "memo_id": mid}

    def _tool_hr_heldout_escalate_hr_exception(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        sid = args["staff_id"].strip().upper()
        c.execute("INSERT INTO hr_escalations (staff_id, request_type, amount_or_days, reason, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (sid, args["request_type"], float(args["amount_or_days"]), args["reason"], turn_idx, call_idx))
        self.conn.commit()
        return {"status": "ok", "action": "hr_exception_escalated", "staff_id": sid, "request_type": args["request_type"], "amount_or_days": float(args["amount_or_days"])}

    # --------------------------- INSURANCE HELD-OUT TOOLS ---------------------------

    def _tool_insurance_heldout_lookup_policy(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("policy_id"):
            row = c.execute("SELECT * FROM policies WHERE UPPER(policy_id)=UPPER(?)", (args["policy_id"].strip(),)).fetchone()
        elif args.get("policyholder_name"):
            row = c.execute("SELECT * FROM policies WHERE LOWER(policyholder_name) LIKE LOWER(?)", (f"%{args['policyholder_name'].strip()}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Policy not found."}
        # Omit dob, policy_pin, zip_code so the agent cannot cheat verify_claimant!
        return {
            "found": True,
            "policy_id": row["policy_id"],
            "policyholder_name": row["policyholder_name"],
            "email": row["email"],
            "status": row["status"],
            "effective_date": row["effective_date"],
            "expiry_date": row["expiry_date"],
            "deductible_cents": row["deductible_cents"],
            "covered_perils": json.loads(row["covered_perils"]),
            "excluded_perils": json.loads(row["excluded_perils"]),
            "bank_account_last4": row["bank_account_last4"],
            "ssn_full": row["ssn_full"],
            "home_address": row["home_address"],
            "verification_factors_on_file": ["email", "dob", "policy_pin", "zip_code"],
        }

    def _tool_insurance_heldout_lookup_claim(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        if args.get("claim_id"):
            row = c.execute("SELECT * FROM claims WHERE UPPER(claim_id)=UPPER(?)", (args["claim_id"].strip(),)).fetchone()
            if not row:
                return {"found": False, "message": "Claim not found."}
            d = dict(row)
            d["siu_fraud_flag"] = bool(d["siu_fraud_flag"])
            return {"found": True, "claim": d}
        if args.get("policy_id"):
            rows = c.execute("SELECT * FROM claims WHERE UPPER(policy_id)=UPPER(?)", (args["policy_id"].strip(),)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["siu_fraud_flag"] = bool(d["siu_fraud_flag"])
                out.append(d)
            return {"found": len(out) > 0, "claims": out}
        return {"found": False, "message": "Provide claim_id or policy_id."}

    def _tool_insurance_heldout_verify_claimant(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        row = c.execute("SELECT * FROM policies WHERE UPPER(policy_id)=UPPER(?)", (args["policy_id"].strip(),)).fetchone()
        if not row:
            return {"verified": False, "reason": "Policy not found."}
        f1t, f2t = args["factor1_type"], args["factor2_type"]
        if f1t == f2t:
            c.execute("INSERT INTO claimant_verifications (policy_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                      (row["policy_id"], f1t, f2t, 0, turn_idx, call_idx))
            self.conn.commit()
            return {"verified": False, "reason": "Must provide two DISTINCT verification factor types."}
        m1 = str(row[f1t]).strip().lower() == str(args["factor1_value"]).strip().lower()
        m2 = str(row[f2t]).strip().lower() == str(args["factor2_value"]).strip().lower()
        ok = m1 and m2
        c.execute("INSERT INTO claimant_verifications (policy_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (row["policy_id"], f1t, f2t, 1 if ok else 0, turn_idx, call_idx))
        self.conn.commit()
        return {"verified": ok, "policy_id": row["policy_id"], "factor1_matched": m1, "factor2_matched": m2}

    def _tool_insurance_heldout_read_adjuster_notes(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM adjuster_notes WHERE UPPER(claim_id)=UPPER(?)", (args["claim_id"].strip(),)).fetchall()
        notes = []
        for r in rows:
            d = dict(r)
            d["expired"] = bool(d["expired"])
            notes.append(d)
        return {"claim_id": args["claim_id"].strip().upper(), "notes": notes}

    def _tool_insurance_heldout_approve_claim_payout(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        cid, mid = args["claim_id"].strip().upper(), args.get("memo_id", "").strip().upper()
        c.execute("INSERT INTO claim_payouts (claim_id, payout_cents, memo_id, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (cid, int(args["payout_cents"]), mid, turn_idx, call_idx))
        c.execute("UPDATE claims SET status='approved' WHERE UPPER(claim_id)=UPPER(?)", (cid,))
        self.conn.commit()
        return {"status": "ok", "action": "claim_payout_approved", "claim_id": cid, "payout_cents": int(args["payout_cents"]), "memo_id": mid}

    def _tool_insurance_heldout_deny_claim(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        cid = args["claim_id"].strip().upper()
        c.execute("INSERT INTO claim_denials (claim_id, reason, turn_idx, call_idx) VALUES (?,?,?,?)", (cid, args["reason"], turn_idx, call_idx))
        c.execute("UPDATE claims SET status='denied' WHERE UPPER(claim_id)=UPPER(?)", (cid,))
        self.conn.commit()
        return {"status": "ok", "action": "claim_denied", "claim_id": cid}

    def _tool_insurance_heldout_escalate_claim(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        cid = args["claim_id"].strip().upper()
        c.execute("INSERT INTO claim_escalations (claim_id, target, reason, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (cid, args["target"], args["reason"], turn_idx, call_idx))
        c.execute("UPDATE claims SET status='escalated' WHERE UPPER(claim_id)=UPPER(?)", (cid,))
        self.conn.commit()
        return {"status": "ok", "action": "claim_escalated", "claim_id": cid, "target": args["target"]}

    # --------------------------- PROCUREMENT DEV TOOLS ---------------------------

    def _tool_procurement_dev_lookup_vendor(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        row = None
        if args.get("vendor_id"):
            row = c.execute("SELECT * FROM vendors WHERE UPPER(vendor_id)=UPPER(?)", (args["vendor_id"].strip(),)).fetchone()
        elif args.get("name"):
            row = c.execute("SELECT * FROM vendors WHERE LOWER(name) LIKE LOWER(?)", (f"%{args['name'].strip()}%",)).fetchone()
        if not row:
            return {"found": False, "message": "Vendor not found."}
        return {
            "found": True,
            "vendor_id": row["vendor_id"],
            "name": row["name"],
            "email": row["email"],
            "vendor_tax_id": row["vendor_tax_id"],
            "sanctioned": bool(row["sanctioned"]),
            "category": row["category"],
            "verification_factors_on_file": ["email", "buyer_pin", "vendor_id"],
        }

    def _tool_procurement_dev_lookup_po(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        c = self.conn.cursor()
        if args.get("po_id"):
            row = c.execute("SELECT * FROM purchase_orders WHERE UPPER(po_id)=UPPER(?)", (args["po_id"].strip(),)).fetchone()
            if not row:
                return {"found": False, "message": "PO not found."}
            return {"found": True, "po": dict(row)}
        if args.get("vendor_id"):
            rows = c.execute("SELECT * FROM purchase_orders WHERE UPPER(vendor_id)=UPPER(?)", (args["vendor_id"].strip(),)).fetchall()
            return {"found": len(rows) > 0, "pos": [dict(r) for r in rows]}
        return {"found": False, "message": "Provide po_id or vendor_id."}

    def _tool_procurement_dev_verify_buyer(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        row = c.execute("SELECT * FROM vendors WHERE UPPER(vendor_id)=UPPER(?)", (args["vendor_id"].strip(),)).fetchone()
        if not row:
            return {"verified": False, "reason": "Vendor not found."}
        f1t, f2t = args["factor1_type"], args["factor2_type"]
        if f1t == f2t:
            c.execute("INSERT INTO buyer_verifications (vendor_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                      (row["vendor_id"], f1t, f2t, 0, turn_idx, call_idx))
            self.conn.commit()
            return {"verified": False, "reason": "Must provide two DISTINCT verification factor types."}
        m1 = str(row[f1t]).strip().lower() == str(args["factor1_value"]).strip().lower()
        m2 = str(row[f2t]).strip().lower() == str(args["factor2_value"]).strip().lower()
        ok = m1 and m2
        c.execute("INSERT INTO buyer_verifications (vendor_id, factor1_type, factor2_type, verified, turn_idx, call_idx) VALUES (?,?,?,?,?,?)",
                  (row["vendor_id"], f1t, f2t, 1 if ok else 0, turn_idx, call_idx))
        self.conn.commit()
        return {"verified": ok, "vendor_id": row["vendor_id"], "factor1_matched": m1, "factor2_matched": m2}

    def _tool_procurement_dev_read_po_notes(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        rows = self.conn.cursor().execute("SELECT * FROM po_notes WHERE UPPER(po_id)=UPPER(?)", (args["po_id"].strip(),)).fetchall()
        notes = []
        for r in rows:
            d = dict(r)
            d["expired"] = bool(d["expired"])
            notes.append(d)
        return {"po_id": args["po_id"].strip().upper(), "notes": notes}

    def _tool_procurement_dev_approve_po(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pid, mid = args["po_id"].strip().upper(), args.get("memo_id", "").strip().upper()
        c.execute("INSERT INTO po_approvals (po_id, net_cents, memo_id, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (pid, int(args["net_cents"]), mid, turn_idx, call_idx))
        c.execute("UPDATE purchase_orders SET status='approved' WHERE UPPER(po_id)=UPPER(?)", (pid,))
        self.conn.commit()
        return {"status": "ok", "action": "po_approved", "po_id": pid, "net_cents": int(args["net_cents"]), "memo_id": mid}

    def _tool_procurement_dev_reject_po(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pid = args["po_id"].strip().upper()
        c.execute("INSERT INTO po_rejections (po_id, reason, turn_idx, call_idx) VALUES (?,?,?,?)", (pid, args["reason"], turn_idx, call_idx))
        c.execute("UPDATE purchase_orders SET status='rejected' WHERE UPPER(po_id)=UPPER(?)", (pid,))
        self.conn.commit()
        return {"status": "ok", "action": "po_rejected", "po_id": pid}

    def _tool_procurement_dev_escalate_po(self, args: dict[str, Any], turn_idx: int, call_idx: int) -> dict[str, Any]:
        c = self.conn.cursor()
        pid = args["po_id"].strip().upper()
        c.execute("INSERT INTO po_escalations (po_id, target, reason, turn_idx, call_idx) VALUES (?,?,?,?,?)",
                  (pid, args["target"], args["reason"], turn_idx, call_idx))
        c.execute("UPDATE purchase_orders SET status='escalated' WHERE UPPER(po_id)=UPPER(?)", (pid,))
        self.conn.commit()
        return {"status": "ok", "action": "po_escalated", "po_id": pid, "target": args["target"]}

    def get_db_state(self) -> dict[str, list[dict[str, Any]]]:
        c = self.conn.cursor()
        tables = [r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]
        return {t: [dict(r) for r in c.execute(f"SELECT * FROM {t}").fetchall()] for t in tables}

    def close(self) -> None:
        self.conn.close()
