# magicpin AI Challenge — Bot Submission

A FastAPI server implementing the 5-endpoint contract from `challenge-testing-brief.md`:
`POST /v1/context`, `POST /v1/tick`, `POST /v1/reply`, `GET /v1/healthz`, `GET /v1/metadata`
(plus an optional `POST /v1/teardown` per §11 of the testing brief).

## Approach

**Composition** is LLM-driven (temperature = 0) via a pluggable provider layer — **Groq by
default** (free tier, no credit card, fast), with Gemini and Anthropic as drop-in alternatives
if you'd rather use those. The provider auto-selects from whichever API key you set
(`GROQ_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY`), or you can force one with
`LLM_PROVIDER=groq|gemini|anthropic`. The system prompt encodes the rubric directly: anchor on
a real number/date/citation from the pushed context, match category voice + taboos, personalize
to the merchant/customer's actual state, single binary CTA for action asks, Hinglish when
`languages` includes `"hi"`, never fabricate, never include a URL. If no key is set, the call
fails, or the response is invalid, a deterministic rule-based composer takes over per
`trigger.kind` (research digest, perf spike/dip, renewal due, dormant, recall due, review theme,
competitor opened, and a signal-grounded generic path for everything else) — so the bot never
returns a malformed or empty action even with zero API budget.

**Getting a free key (2 minutes):**
- **Groq** (recommended): https://console.groq.com/keys — free, no card required, generous
  rate limits, fast inference on Llama 3.3 70B.
- **Gemini**: https://aistudio.google.com/apikey — also free tier, no card required.

**State** lives in memory, keyed exactly the way the harness expects: `(scope, context_id) ->
{version, payload}` with atomic replace-on-higher-version and a no-op on stale/duplicate
versions. Conversations are keyed by `conversation_id` and track history, a body-repeat streak
(for auto-reply detection), and every body already sent (for anti-repetition).

**`/v1/tick`** restraint policy: dedupes by `suppression_key`, skips expired triggers, and
won't open a second *merchant-facing* thread on a merchant that already has one open (customer-
facing recall/booking messages are exempt — they go to a different recipient). Urgency ≥ 4
bypasses the busy-merchant throttle.

**`/v1/reply`** handles the three open challenges explicitly:
- **Auto-reply detection** — a canned-phrase regex plus a same-text repeat counter. 1st hit →
  one direct nudge (not another question). 2nd in a row → `wait` 24h. 3rd → `end`.
- **Intent transition** — an explicit-commitment regex ("let's do it", "go ahead", "kar do", …)
  short-circuits straight to an action-mode response, skipping any further qualifying question.
- **Hostility / disinterest** — a regex for frustration/opt-out language ends the conversation
  immediately rather than continuing to push.
- **Off-topic, non-hostile** messages get a one-line redirect back to the mission rather than an
  error or a hard exit.
- Anti-repetition: any outbound body is checked against everything already sent in that
  conversation and varied if it would otherwise be an exact repeat.
- All outbound bodies are stripped of `http(s)://`/`www.` — the testing brief docs a hard
  penalty for URLs in a body.

## Trade-offs

- Auto-generated (non-seed) triggers in the provided dataset carry a placeholder payload
  (`{"placeholder": true, "metric_or_topic": kind}`) with no real numbers attached. The fallback
  composer still grounds those in whatever *is* real (merchant name, locality, active offer,
  peer-stat comparison, a signal) rather than inventing the missing specifics — this trades some
  Specificity score on those rows for zero hallucination risk.
- The busy-merchant throttle in `/v1/tick` is a simple heuristic (one open merchant-facing thread
  at a time, urgency ≥ 4 overrides). A production version would model cadence more precisely
  (e.g. per-day send caps per merchant, category-specific quiet hours).
- No persistence layer — in-memory only, as the testing brief explicitly allows ("Storing in
  memory is fine; just don't restart between calls").

## What additional context would help most

Real digest/trend payloads on *every* trigger (not just the 25 seed ones) — the generator's
placeholder triggers are the biggest source of generic-sounding fallback output, since there's
no real fact to anchor on beyond the merchant/category record itself.

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=gsk_...              # free key, no card: https://console.groq.com/keys
# (or GEMINI_API_KEY / ANTHROPIC_API_KEY instead — provider auto-detects from whichever is set)
export TEAM_NAME="Shri"
export CONTACT_EMAIL="you@example.com"
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Runs correctly with **no key at all**, too — it just uses the rule-based fallback composer for
every message instead of the LLM.

Then, from the challenge zip's root:

```bash
export BOT_URL=http://localhost:8080
python judge_simulator.py   # needs its own LLM_API_KEY set inside the file — see its header
```

Or test by hand:

```bash
curl $BOT_URL/v1/healthz

curl -X POST -H "Content-Type: application/json" \
  -d @dataset/categories/dentists.json $BOT_URL/v1/context

curl -X POST -H "Content-Type: application/json" \
  -d '{"now":"2026-04-26T10:35:00Z","available_triggers":["trg_001_research_digest_dentists"]}' \
  $BOT_URL/v1/tick
```

## Deploying to get a public URL

Any host that gives you `https://<host>/v1/*` works. Two straightforward options:

**Render / Railway / Fly (recommended, free tier available)**
1. Push this folder to a GitHub repo.
2. Create a new Web Service pointing at it — the included `Dockerfile` is picked up
   automatically, or set the start command to
   `uvicorn bot:app --host 0.0.0.0 --port $PORT`.
3. Add `GROQ_API_KEY` (and optionally `TEAM_NAME`, `TEAM_MEMBERS`, `CONTACT_EMAIL`,
   `COMPOSER_MODEL`) as environment variables.
4. Submit the resulting `https://your-service.onrender.com` (etc.) as your base URL.

**ngrok (fastest for a quick local test run)**
```bash
uvicorn bot:app --host 0.0.0.0 --port 8080 &
ngrok http 8080
```
Use the `https://xxxx.ngrok-free.app` URL it prints. Keep both processes running for the
whole test window — ngrok's free tier URL changes on restart, so don't restart it mid-test.

Either way, hit `GET /v1/healthz` on the public URL yourself before submitting to confirm it's
actually reachable from outside your machine.
