"""
magicpin AI Challenge — "Vera, but better"
============================================
A single-file FastAPI bot implementing the 5-endpoint contract from
challenge-testing-brief.md:

    POST /v1/context   POST /v1/tick   POST /v1/reply
    GET  /v1/healthz    GET  /v1/metadata

Design
------
- Composition is LLM-driven (temperature=0 for determinism) when an API key
  is configured for one of the supported free-tier-friendly providers
  (Groq by default, or Anthropic/Gemini if you set those instead), with a
  deterministic rule-based fallback that fires whenever the LLM is
  unavailable, times out, or returns something invalid (empty body /
  contains a URL / bad JSON). This means the bot never returns a malformed
  action even with zero API budget.
- All state (contexts, conversations, dedup keys) lives in memory, keyed
  the way the harness expects: contexts by (scope, context_id), with
  version-based idempotent replace.
- /v1/reply implements the three "open challenges" the brief calls out
  explicitly: auto-reply detection (streak-based), intent-transition
  handoff (qualify -> act), and graceful exit on hostility / disinterest.
- Anti-repetition, anti-URL and anti-empty-body guards run on every
  outbound body right before it's returned, regardless of whether it
  came from the LLM or the fallback.

Run:
    pip install -r requirements.txt

    # Pick ONE provider (all have free tiers). Groq is the default if
    # LLM_PROVIDER is unset and GROQ_API_KEY is present.
    export LLM_PROVIDER=groq          # groq | anthropic | gemini
    export GROQ_API_KEY=gsk_...       # free key: https://console.groq.com/keys
    # export GEMINI_API_KEY=...       # free key: https://aistudio.google.com/apikey
    # export ANTHROPIC_API_KEY=sk-ant-...

    uvicorn bot:app --host 0.0.0.0 --port 8080

If no key is set at all, the bot still runs correctly using the
rule-based fallback composer for every message.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
import uuid
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# =============================================================================
# Config
# =============================================================================

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# Auto-pick a provider from whichever key is set if LLM_PROVIDER isn't
# explicit. Priority: explicit env var > groq > gemini > anthropic > none.
_explicit_provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
if _explicit_provider:
    LLM_PROVIDER = _explicit_provider
elif GROQ_API_KEY:
    LLM_PROVIDER = "groq"
elif GEMINI_API_KEY:
    LLM_PROVIDER = "gemini"
elif ANTHROPIC_API_KEY:
    LLM_PROVIDER = "anthropic"
else:
    LLM_PROVIDER = "none"

COMPOSER_MODEL = os.environ.get("COMPOSER_MODEL", {
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-sonnet-5",
}.get(LLM_PROVIDER, ""))

LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "18"))

TEAM_NAME = os.environ.get("TEAM_NAME", "Shri")
TEAM_MEMBERS = [m for m in os.environ.get("TEAM_MEMBERS", "Shri").split(",") if m]
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")
BOT_VERSION = os.environ.get("BOT_VERSION", "1.0.0")
MAX_ACTIONS_PER_TICK = 20

APP_START = time.time()
LOCK = threading.RLock()

app = FastAPI(title="magicpin AI Challenge Bot")


@app.exception_handler(RequestValidationError)
async def malformed_request_handler(request: Request, exc: RequestValidationError):
    """Match the testing brief's 400 shape for malformed requests instead of
    FastAPI's default 422, so the judge's failure-mode checks parse cleanly."""
    reason = "malformed_request"
    for err in exc.errors():
        loc = err.get("loc", ())
        if "scope" in loc:
            reason = "invalid_scope"
            break
    return JSONResponse(
        status_code=400,
        content={"accepted": False, "reason": reason, "details": str(exc.errors())},
    )

# =============================================================================
# In-memory state
# =============================================================================

# (scope, context_id) -> {"version": int, "payload": dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id -> state dict
conversations: dict[str, dict] = {}

# suppression_key -> True, used to dedup /v1/tick sends
sent_suppression_keys: set[str] = set()


def get_ctx(scope: str, context_id: Optional[str]) -> Optional[dict]:
    if not context_id:
        return None
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


def context_counts() -> dict[str, int]:
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _cid) in contexts.keys():
        counts[scope] = counts.get(scope, 0) + 1
    return counts


def new_conv_state(conversation_id: str, merchant_id: Optional[str],
                    customer_id: Optional[str], trigger_id: Optional[str]) -> dict:
    return {
        "conversation_id": conversation_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "trigger_id": trigger_id,
        "stage": "initial_sent",   # initial_sent -> qualifying -> action_committed -> ended
        "sent_bodies": [],
        "history": [],             # [{from, msg}]
        "last_norm": None,
        "repeat_streak": 0,
        "turns": 0,
    }


def open_merchant_ids() -> set[str]:
    """Merchants with an open *merchant-facing* (vera) thread. Customer-facing
    (merchant_on_behalf) threads target a different recipient and must not be
    throttled by this — a merchant can have a live Vera chat while a recall
    reminder still goes out to one of their customers."""
    return {
        st["merchant_id"] for st in conversations.values()
        if st.get("stage") != "ended" and st.get("merchant_id") and not st.get("customer_id")
    }


# =============================================================================
# Small utilities
# =============================================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").strip().lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)

AUTO_REPLY_RE = re.compile(
    r"(thank you for (contacting|reaching)|will (respond|get back).{0,20}(shortly|soon)|"
    r"automated (assistant|reply|message)|currently unavailable|business hours|"
    r"hamari team|team tak pahuncha|aapki jaankari ke liye|shukriya.{0,20}sampark)",
    re.IGNORECASE,
)

HOSTILE_RE = re.compile(
    r"(stop messag|stop send|don'?t message|leave me alone|unsubscribe|"
    r"not interested|no thanks|useless|spam|harass|band karo|bakwas|"
    r"pareshan mat|mat bhejo|hatt jao)",
    re.IGNORECASE,
)

INTENT_RE = re.compile(
    r"(let'?s do it|lets do it|go ahead|sounds good|yes please|"
    r"i want to join|sign me up|start karo|kar do|chalo karo|"
    r"theek hai karo|ok (do it|proceed)|please proceed|confirm(ed)?\b|"
    r"haan (karo|kar do)|okay let'?s)",
    re.IGNORECASE,
)

OFFTOPIC_RE = re.compile(
    r"(\bgst\b|income tax|\bloan\b|\binsurance\b|\bvisa\b|\bpassport\b|legal advice)",
    re.IGNORECASE,
)


def has_hindi_pref(merchant: dict) -> bool:
    langs = ((merchant or {}).get("identity") or {}).get("languages") or []
    return "hi" in langs


def merchant_display_name(merchant: dict) -> str:
    ident = (merchant or {}).get("identity") or {}
    return ident.get("owner_first_name") or ident.get("name") or "there"


def strip_urls(text: str) -> str:
    return URL_RE.sub("", text or "").strip()


# =============================================================================
# LLM composer — pluggable provider, temperature=0, always fails soft
# =============================================================================

def _post_json(url: str, body: dict, headers: dict) -> Optional[dict]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _call_groq(system: str, user: str, max_tokens: int) -> Optional[str]:
    # Free tier: https://console.groq.com/keys — OpenAI-compatible chat API.
    data = _post_json(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": COMPOSER_MODEL,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
    )
    if not data:
        return None
    try:
        return data["choices"][0]["message"]["content"].strip() or None
    except Exception:
        return None


def _call_gemini(system: str, user: str, max_tokens: int) -> Optional[str]:
    # Free tier: https://aistudio.google.com/apikey
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{COMPOSER_MODEL}:generateContent?key={GEMINI_API_KEY}")
    data = _post_json(
        url,
        {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
        },
        {"Content-Type": "application/json"},
    )
    if not data:
        return None
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip() or None
    except Exception:
        return None


def _call_anthropic(system: str, user: str, max_tokens: int) -> Optional[str]:
    data = _post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "model": COMPOSER_MODEL,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        {
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    if not data:
        return None
    parts = data.get("content", [])
    text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
    return text.strip() or None


def call_claude(system: str, user: str, max_tokens: int = 500) -> Optional[str]:
    """Best-effort call to whichever provider is configured. Returns None on
    any failure (missing key, timeout, bad response) so callers always have
    a deterministic fallback path. Name kept for backwards compatibility
    with the rest of the composer code."""
    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        return _call_groq(system, user, max_tokens)
    if LLM_PROVIDER == "gemini" and GEMINI_API_KEY:
        return _call_gemini(system, user, max_tokens)
    if LLM_PROVIDER == "anthropic" and ANTHROPIC_API_KEY:
        return _call_anthropic(system, user, max_tokens)
    return None


def extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


COMPOSER_SYSTEM_PROMPT = """You are the composition engine for a merchant-marketing WhatsApp \
assistant for magicpin, an Indian local-commerce platform. You write ONE outbound WhatsApp \
message at a time, either to a merchant ("vera") or, on the merchant's behalf, to one of the \
merchant's customers ("merchant_on_behalf").

Hard rules (violating any of these is a failed message):
1. Anchor the message on a concrete, verifiable fact drawn ONLY from the JSON context you are \
   given (a number, a date, a headline, a peer stat, a signal). Never invent data, offers, \
   research citations, or competitor names that are not present in the context.
2. Match the category voice exactly: allowed vocabulary, tone, and taboo words are given to \
   you. Clinical/peer categories (dentists, doctors) must sound like a peer, not a salesperson.
3. Personalize to this specific merchant/customer: use their real numbers, their real offers, \
   their real signals, their language preference. If languages include "hi", write natural \
   Hindi-English code-mix (Hinglish), not pure English.
4. Exactly ONE call-to-action, near the end of the message. For an action-style ask, make it a \
   single binary choice (e.g. "Reply YES" style) — never a multi-option menu with 3+ choices. \
   For a pure information/FYI message, no forced CTA is fine (open-ended is OK).
5. No URLs, ever.
6. No long preamble ("I hope you're doing well..."). Don't reintroduce yourself if there's \
   already conversation history.
7. Use one or more of these engagement levers where natural: specificity, loss aversion, \
   social proof, effort externalization ("I've drafted X"), curiosity, reciprocity, asking the \
   merchant a direct question, single binary commitment.
8. Keep it concise — a few sentences, WhatsApp-length, not an essay.

Respond with ONLY a JSON object, no prose, no markdown fences:
{"body": "...", "cta": "open_ended|binary_yes_no|binary_confirm_cancel|multi_choice_slot|none", \
"send_as": "vera|merchant_on_behalf", "rationale": "one sentence on why this message, referencing \
the specific data point you anchored on"}
"""


def llm_compose(kind: str, context_blob: dict) -> Optional[dict]:
    user_msg = f"Composition type: {kind}\n\nContext (JSON):\n{json.dumps(context_blob, ensure_ascii=False)}\n\nProduce the JSON response now."
    raw = call_claude(COMPOSER_SYSTEM_PROMPT, user_msg, max_tokens=500)
    parsed = extract_json(raw) if raw else None
    if not parsed:
        return None
    body = strip_urls(str(parsed.get("body", "")).strip())
    if not body:
        return None
    cta = parsed.get("cta") or "open_ended"
    send_as = parsed.get("send_as") or "vera"
    rationale = str(parsed.get("rationale", "")).strip() or "LLM-composed message anchored on provided context."
    return {"body": body, "cta": cta, "send_as": send_as, "rationale": rationale}


# =============================================================================
# Deterministic fallback composer (no LLM needed)
# =============================================================================

def peer_comparison_phrase(merchant: dict, category: dict) -> Optional[str]:
    perf = (merchant or {}).get("performance") or {}
    peer = (category or {}).get("peer_stats") or {}
    ctr, peer_ctr = perf.get("ctr"), peer.get("avg_ctr")
    if ctr is not None and peer_ctr:
        if ctr < peer_ctr:
            return f"your CTR is {ctr*100:.1f}% vs a {peer_ctr*100:.1f}% category median"
        elif ctr > peer_ctr:
            return f"your CTR is {ctr*100:.1f}%, ahead of the {peer_ctr*100:.1f}% category median"
    return None


def find_digest_item(category: dict, item_id: Optional[str]) -> Optional[dict]:
    for item in (category or {}).get("digest") or []:
        if item.get("id") == item_id:
            return item
    return None


def fallback_compose(kind: str, category: dict, merchant: dict, trigger: dict,
                      customer: Optional[dict]) -> dict:
    name = merchant_display_name(merchant)
    hi = has_hindi_pref(merchant)
    cat_slug = (category or {}).get("slug", "business")
    signals = (merchant or {}).get("signals") or []
    offers = [o for o in (merchant or {}).get("offers") or [] if o.get("status") == "active"]
    offer_line = offers[0]["title"] if offers else None
    peer_line = peer_comparison_phrase(merchant, category)

    body = None
    cta = "open_ended"
    send_as = "vera"
    rationale = f"Fallback template for trigger kind '{kind}' (no LLM available)."

    if kind == "research_digest":
        payload = (trigger or {}).get("payload") or {}
        item = find_digest_item(category, payload.get("top_item_id"))
        if item:
            src = f" — {item.get('source')}" if item.get("source") else ""
            body = (f"{name}, {item.get('title', 'a relevant update')} just landed"
                    f"{src}. Worth a 2-min look — want me to pull it and draft something "
                    f"you can share?")
        else:
            body = f"{name}, a new item dropped in this week's {cat_slug} research digest. Want the summary?"
    elif kind in ("perf_spike", "perf_dip"):
        perf = (merchant or {}).get("performance") or {}
        delta = (perf.get("delta_7d") or {})
        views_pct = delta.get("views_pct")
        if views_pct is not None:
            direction = "up" if views_pct >= 0 else "down"
            body = (f"{name}, your profile views are {direction} {abs(views_pct)*100:.0f}% "
                    f"week-over-week ({perf.get('views', '—')} views, 30d). "
                    + (f"{peer_line}. " if peer_line else "")
                    + "Want me to show what's driving it?")
        else:
            body = f"{name}, noticed a shift in your dashboard numbers this week. Want a quick look?"
    elif kind == "renewal_due":
        sub = (merchant or {}).get("subscription") or {}
        days = sub.get("days_remaining")
        body = (f"{name}, your {sub.get('plan', 'plan')} has {days} days left"
                f" — want me to lock in renewal now so there's no gap in visibility?")
        cta = "binary_yes_no"
    elif kind == "dormant_with_vera":
        body = (f"{name}, haven't heard from you in a bit. Your listing's still getting "
                f"searches — want a quick 2-minute update on what's changed?")
    elif kind == "milestone_reached":
        body = f"{name}, your listing just hit a milestone worth a quick look at your dashboard — want the details?"
    elif kind in ("recall_due", "customer_lapsed_soft") and customer:
        cust_name = ((customer.get("identity") or {}).get("name")) or "there"
        last_visit = ((customer.get("relationship") or {}).get("last_visit"))
        merchant_name = ((merchant.get("identity") or {}) if merchant else {}).get("name", "the clinic")
        offer_txt = f" {offer_line}." if offer_line else ""
        if hi or (customer.get("identity", {}).get("language_pref", "").startswith("hi")):
            body = (f"Hi {cust_name}, {merchant_name} here 🙂 Aapka last visit {last_visit or 'kaafi time pehle'} "
                    f"tha — ek baar aana chahenge?{offer_txt} Reply karke bata dein, slot dekh lete hain.")
        else:
            body = (f"Hi {cust_name}, {merchant_name} here. It's been a while since your last visit "
                    f"({last_visit or 'a few months back'}).{offer_txt} Reply and we'll find you a slot.")
        cta = "multi_choice_slot"
        send_as = "merchant_on_behalf"
    elif kind == "review_theme_emerged":
        themes = (merchant or {}).get("review_themes") or []
        if themes:
            t = themes[0]
            body = (f"{name}, {t.get('occurrences_30d', 'a few')} reviews this month mention "
                    f"\"{t.get('theme', 'the same theme')}\" — want me to draft a response you can post?")
        else:
            body = f"{name}, a pattern's showing up in your recent reviews. Want me to flag it?"
    elif kind == "competitor_opened":
        body = (f"{name}, a new {cat_slug[:-1] if cat_slug.endswith('s') else cat_slug} "
                f"listed nearby on Google. Want to see how your listing compares right now?")
    else:
        # generic, still grounded in whatever we actually have
        pieces = []
        if peer_line:
            pieces.append(peer_line.capitalize())
        if offer_line:
            pieces.append(f"your \"{offer_line}\" offer is live")
        if signals:
            pieces.append(f"flagged: {signals[0].replace('_', ' ')}")
        detail = "; ".join(pieces) if pieces else "a few things worth a look on your dashboard"
        body = f"{name}, quick one — {detail}. Want me to walk you through it?"

    body = strip_urls(body)
    return {"body": body, "cta": cta, "send_as": send_as, "rationale": rationale}


# =============================================================================
# Composition entry points
# =============================================================================

def compose_initial(category: dict, merchant: dict, trigger: dict,
                     customer: Optional[dict]) -> Optional[dict]:
    kind = (trigger or {}).get("kind", "generic")
    context_blob = {
        "composition_purpose": "first outbound message for this trigger",
        "category": category,
        "merchant": merchant,
        "trigger": trigger,
        "customer": customer,
    }
    result = llm_compose(kind, context_blob)
    if result is None:
        result = fallback_compose(kind, category, merchant, trigger, customer)

    if customer is not None:
        result["send_as"] = "merchant_on_behalf"
    result["body"] = strip_urls(result["body"])
    if not result["body"]:
        return None
    return result


def compose_conversational(category: dict, merchant: dict, state: dict,
                            customer: Optional[dict], merchant_message: str,
                            mode: str) -> dict:
    """mode in {'action_step', 'continue', 'offtopic_redirect', 'autoreply_nudge'}"""
    context_blob = {
        "composition_purpose": mode,
        "category": category,
        "merchant": merchant,
        "customer": customer,
        "conversation_history": state.get("history", [])[-6:],
        "already_sent_bodies": state.get("sent_bodies", [])[-4:],
        "latest_merchant_message": merchant_message,
    }
    result = llm_compose(mode, context_blob)
    if result is not None:
        result["body"] = strip_urls(result["body"])
        if result["body"]:
            return result

    name = merchant_display_name(merchant) if merchant else "there"
    if mode == "action_step":
        body = (f"Great — going ahead. I'll draft it now and share it here shortly. "
                f"Reply CONFIRM once you've had a look.")
        cta = "binary_confirm_cancel"
    elif mode == "offtopic_redirect":
        body = ("That's outside what I handle here, but happy to help with your marketing "
                "side. Want me to pick up where we left off?")
        cta = "open_ended"
    elif mode == "autoreply_nudge":
        body = ("Looks like this went to an auto-reply. When the owner sees this, one reply "
                "is all it takes to move ahead.")
        cta = "binary_yes_no"
    else:
        body = f"Got it, {name} — noted. Anything specific you'd like next?"
        cta = "open_ended"
    return {"body": body, "cta": cta, "send_as": "vera" if customer is None else "merchant_on_behalf",
            "rationale": f"Fallback template for mode '{mode}'."}


def dedupe_body(body: str, state: dict) -> str:
    """Guarantee we never resend an identical body verbatim in this conversation."""
    if body not in state["sent_bodies"]:
        return body
    suffixes = [" Following up on that.", " Just circling back on this.", " Still here whenever you're ready."]
    for suf in suffixes:
        candidate = body + suf
        if candidate not in state["sent_bodies"]:
            return candidate
    return body + f" ({state['turns']})"


# =============================================================================
# Pydantic request/response models
# =============================================================================

class ContextBody(BaseModel):
    scope: Literal["category", "merchant", "customer", "trigger"]
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: Optional[str] = None


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: Optional[str] = None
    turn_number: Optional[int] = None


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/v1/healthz")
def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - APP_START),
        "contexts_loaded": context_counts(),
    }


@app.get("/v1/metadata")
def metadata():
    return {
        "team_name": TEAM_NAME,
        "team_members": TEAM_MEMBERS,
        "model": COMPOSER_MODEL if LLM_PROVIDER != "none" else "rule-based-fallback",
        "approach": f"LLM composer ({LLM_PROVIDER}, temperature=0) grounded strictly in pushed context, "
                    "dispatched by trigger.kind, with a deterministic rule-based fallback; "
                    "reply handling detects auto-reply streaks, explicit intent transitions, "
                    "and hostility/disinterest for graceful exit.",
        "contact_email": CONTACT_EMAIL,
        "version": BOT_VERSION,
        "submitted_at": now_iso(),
    }


@app.post("/v1/context")
def push_context(body: ContextBody):
    key = (body.scope, body.context_id)
    with LOCK:
        cur = contexts.get(key)
        if cur and cur["version"] >= body.version:
            return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}
        contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": now_iso(),
    }


@app.post("/v1/teardown")
def teardown():
    """Optional endpoint mentioned in the testing brief §11 — wipes state at end of test."""
    with LOCK:
        contexts.clear()
        conversations.clear()
        sent_suppression_keys.clear()
    return {"accepted": True}


@app.post("/v1/tick")
def tick(body: TickBody):
    actions: list[dict] = []
    with LOCK:
        busy_merchants = open_merchant_ids()
        for trg_id in body.available_triggers[:MAX_ACTIONS_PER_TICK]:
            trigger = get_ctx("trigger", trg_id)
            if not trigger:
                continue

            supp_key = trigger.get("suppression_key")
            if supp_key and supp_key in sent_suppression_keys:
                continue

            expires_at = trigger.get("expires_at")
            if expires_at and isinstance(expires_at, str) and expires_at < body.now:
                continue

            merchant_id = trigger.get("merchant_id")
            merchant = get_ctx("merchant", merchant_id)
            if not merchant:
                continue
            category = get_ctx("category", merchant.get("category_slug"))
            if not category:
                continue

            customer_id = trigger.get("customer_id")
            customer = get_ctx("customer", customer_id) if customer_id else None
            if customer_id and not customer:
                continue

            urgency = trigger.get("urgency", 1)
            if not customer_id and merchant_id in busy_merchants and urgency < 4:
                continue  # restraint: don't pile a 2nd merchant-facing thread onto a busy merchant

            composed = compose_initial(category, merchant, trigger, customer)
            if composed is None:
                continue

            conv_id = f"conv_{merchant_id}_{trg_id}_{uuid.uuid4().hex[:6]}"
            state = new_conv_state(conv_id, merchant_id, customer_id, trg_id)
            state["sent_bodies"].append(composed["body"])
            state["stage"] = "action_committed" if composed["cta"] in ("binary_confirm_cancel",) else "qualifying"
            conversations[conv_id] = state

            if supp_key:
                sent_suppression_keys.add(supp_key)
            if not customer_id:
                busy_merchants.add(merchant_id)

            name_hint = merchant_display_name(merchant)
            actions.append({
                "conversation_id": conv_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": composed["send_as"],
                "trigger_id": trg_id,
                "template_name": f"{composed['send_as']}_{trigger.get('kind', 'generic')}_v1",
                "template_params": [name_hint, composed["body"]],
                "body": composed["body"],
                "cta": composed["cta"],
                "suppression_key": supp_key or f"noSuppression:{conv_id}",
                "rationale": composed["rationale"],
            })

            if len(actions) >= MAX_ACTIONS_PER_TICK:
                break

    return {"actions": actions}


@app.post("/v1/reply")
def reply(body: ReplyBody):
    with LOCK:
        state = conversations.get(body.conversation_id)
        if state is None:
            state = new_conv_state(body.conversation_id, body.merchant_id, body.customer_id, None)
            conversations[body.conversation_id] = state

        state["turns"] += 1
        state["history"].append({"from": body.from_role, "msg": body.message})

        norm = normalize(body.message)
        if norm and norm == state.get("last_norm"):
            state["repeat_streak"] += 1
        else:
            state["repeat_streak"] = 1
        state["last_norm"] = norm

        merchant = get_ctx("merchant", state.get("merchant_id")) or {}
        category = get_ctx("category", merchant.get("category_slug")) if merchant else None
        customer = get_ctx("customer", state.get("customer_id")) if state.get("customer_id") else None

        # 1) Hostility / explicit disinterest -> graceful exit, no further sends
        if HOSTILE_RE.search(body.message):
            state["stage"] = "ended"
            return {"action": "end",
                    "rationale": "Merchant signaled frustration or explicit disinterest; "
                                 "ending gracefully and suppressing further sends to this merchant."}

        # 2) Auto-reply pattern (hint from brief: same verbatim text repeating)
        looks_auto = bool(AUTO_REPLY_RE.search(body.message))
        if looks_auto or state["repeat_streak"] >= 2:
            if state["repeat_streak"] >= 3:
                state["stage"] = "ended"
                return {"action": "end",
                        "rationale": f"Same message seen {state['repeat_streak']}x in a row "
                                     f"(auto-reply signature) — zero real engagement. Closing."}
            if state["repeat_streak"] == 2:
                return {"action": "wait", "wait_seconds": 86400,
                        "rationale": "Same canned auto-reply twice in a row; owner likely not "
                                     "at the phone. Backing off 24h before retry."}
            # first occurrence: one direct nudge, not another qualifying question
            nudge = compose_conversational(category, merchant, state, customer, body.message, "autoreply_nudge")
            nudge["body"] = dedupe_body(nudge["body"], state)
            state["sent_bodies"].append(nudge["body"])
            return {"action": "send", "body": nudge["body"], "cta": nudge.get("cta", "binary_yes_no"),
                    "rationale": nudge["rationale"]}

        # 3) Explicit intent transition -> jump straight to action, never re-qualify
        if INTENT_RE.search(body.message):
            state["stage"] = "action_committed"
            step = compose_conversational(category, merchant, state, customer, body.message, "action_step")
            step["body"] = dedupe_body(step["body"], state)
            state["sent_bodies"].append(step["body"])
            return {"action": "send", "body": step["body"], "cta": step.get("cta", "binary_confirm_cancel"),
                    "rationale": step["rationale"]}

        # 4) Off-topic but not hostile -> brief redirect, stay on mission
        if OFFTOPIC_RE.search(body.message):
            redirect = compose_conversational(category, merchant, state, customer, body.message, "offtopic_redirect")
            redirect["body"] = dedupe_body(redirect["body"], state)
            state["sent_bodies"].append(redirect["body"])
            return {"action": "send", "body": redirect["body"], "cta": redirect.get("cta", "open_ended"),
                    "rationale": redirect["rationale"]}

        # 5) Normal engaged continuation
        cont = compose_conversational(category, merchant, state, customer, body.message, "continue")
        cont["body"] = dedupe_body(cont["body"], state)
        state["sent_bodies"].append(cont["body"])
        state["stage"] = "qualifying" if state["stage"] != "action_committed" else state["stage"]
        return {"action": "send", "body": cont["body"], "cta": cont.get("cta", "open_ended"),
                "rationale": cont["rationale"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
