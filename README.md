# nQode Technical Task: AI pipeline for expense processing

A command-line pipeline that reads Example Ltd's expense claims and their PDF documents. For each claim it
decides the **category**, the **amount in EUR** and a **decision** (`APPROVED`, `REJECTED` or `MANUAL_REVIEW`),
with a short explanation a person can act on. Results are written to `results.csv`.

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/), a Python project manager (like npm for
JavaScript). It installs the right Python version (3.12+), creates the virtual environment and installs the exact
dependency versions from `uv.lock`, so the setup is the same on every machine.

```bash
# 1. Install dependencies
uv sync

# 2. Set the API key (free: https://aistudio.google.com/api-keys, use a new project so earlier usage
#    does not count against the daily limit)
cp .env.example .env          # then put your key in .env: GEMINI_API_KEY=...

# 3. Run the pipeline: reads data/claims.csv + data/documents/, writes results.csv (~4 minutes)
uv run expense-pipeline

# 4. Optional: compare results.csv with the hand-labelled expected decisions, and run the unit tests
uv run expense-eval
uv run pytest

# 5. Optional: open the review dashboard
uv run expense-ui
```

Instead of `.env` you can export the key in the shell: `export GEMINI_API_KEY=...` (macOS/Linux) or
`$env:GEMINI_API_KEY="..."` (Windows PowerShell). `.env` is git-ignored; the key never goes into the repository.

Useful options (`uv run expense-pipeline --help`):

| Option | Default | Purpose |
|---|---|---|
| `--claims`, `--documents`, `--policy`, `--output` | `data/claims.csv`, `data/documents`, `policy.toml`, `results.csv` | Input and output paths |
| `--model` | `gemini-3.5-flash-lite` (or `GEMINI_MODEL` env var) | Gemini model |
| `--rpm` | `12` | Max requests per minute (free tier allows ~15; 12 leaves headroom) |
| `--max-attempts` | `6` | Attempts per document on temporary errors |
| `--no-cache` | off | Ignore cached model answers in `.cache/` and call the model again |

Without uv: `python -m venv .venv`, activate it, `pip install -e .`, then run `expense-pipeline`.

## Dashboard (optional UI)

```bash
uv run expense-ui            # opens http://127.0.0.1:8765 in the browser (--port to change)
```

A local page for running the pipeline live and reviewing the results:

- **Run the pipeline live.** **Run pipeline** processes all claims in the background, and the page follows the
  five steps as they happen (Load → Extract → Deduplicate → Decide → Write). It shows an extraction progress bar,
  a tile per claim that changes colour when it is decided, and the pipeline log, including rate-limit retries.
  **Use cache** (on by default) reuses saved model answers, so a re-run is free and instant. Without it, every
  claim is sent to Gemini again. A dashboard run writes to `results.ui.csv` (git-ignored), so it never overwrites
  the committed `results.csv`. The dashboard then shows the new results.
- **Review:** totals per decision and the share of claimed money approved automatically; decisions per category
  (click to filter); search across employee, description, reasoning and file name.
- **Each claim next to its document:** a side panel with the facts, the reasoning ("what the reviewer should
  check" for manual review) and the **original PDF**. Claimed and document amounts are highlighted when they
  differ.
- **Keyboard:** `/` search, `↑`/`↓` move, `Enter` open, `←`/`→` previous/next, `Esc` close. `#claim-13` in the
  URL opens that claim directly.

How it works: a standard-library HTTP server bound to `127.0.0.1` serves one HTML file (no build step, no external
requests). A run happens in a background thread, one at a time. The pipeline reports progress through an
optional `on_event` callback, and the page polls `/api/status`. Starting a run requires a custom request header,
so another website open in the browser cannot trigger a run (and spend API quota). Only PDF files from the
documents folder are served. Without `GEMINI_API_KEY` the page still works for review, and **Run** is disabled.

## AI model and why

**Google Gemini, `gemini-3.5-flash-lite`**, through the official `google-genai` SDK.

- **Fits the free tier.** 40 documents need 40 requests. Flash-Lite allows about 15 per minute and 500 per day.
  Flash allows only about 20 per day, which is not enough for one run plus retries.
- **Reads PDFs natively.** The PDF is sent as-is, so layout and tables are understood and scanned documents
  would work too. There is no separate OCR or text-extraction step to maintain.
- **Structured output.** The response is forced into a JSON schema (`models.Extraction`), so the answer is
  always machine-readable and is validated with pydantic.
- **A small model is enough** because it only has to read and classify. All decisions are made by code (below).
- **A named version, not `gemini-flash-lite-latest`.** The assignment suggests the `-latest` alias, but it
  returned HTTP 404 ("not found … or not supported for generateContent") for the key used here. A named
  version is also the better choice in general: the provider cannot swap the model underneath, so results
  stay reproducible.

## How the pipeline arrives at its results

```
data/claims.csv ─┐
                 ├─► 1. Extract (AI) ──► 2. Find duplicates ──► 3. Apply policy (code) ──► results.csv
data/documents/ ─┘     Gemini reads PDF      file hash and          rules.py, limits
policy.toml ───────►   + claim text          issuer/number/         from policy.toml
                       → JSON facts          date/total
```

**1. Extract facts with the AI model** (`llm.py`). For each claim, the PDF and the claim fields (description,
claimed amount) are sent to Gemini with the expense policy as context. The model returns facts only, never a
decision:

- document type (receipt, invoice, ticket, credit note), vendor, document number, date, currency, total;
- every line item with its amount, its own category, and whether it is **alcohol** or **personal**;
- number of hotel nights; public transport vs taxi; whether it is a client meal and the client's name;
- a judgement of the **business purpose** (`clear` / `unclear` / `personal`) with a one-sentence note citing the
  document, e.g. a "headset" claim whose receipt shows a game controller and a video game.

**2. Find duplicates** (`pipeline.py`). The same document can be submitted twice as two different files, so
duplicates are found by content: same vendor, document number, date and total. Identical files count too.
In this data set claims 8/23 and 21/25 are such pairs.

**3. Apply the policy in code** (`rules.py`). The category is the line-item category with the largest total.
The amount is the document total. Then the rules run, with limits read from `policy.toml`:

| Check | Decision |
|---|---|
| Credit note / negative amount (rule 10) | MANUAL_REVIEW |
| Same document in another claim (rule 9) | MANUAL_REVIEW (all copies, each naming the others) |
| Alcohol on the document (rule 5) | REJECTED |
| Personal items or personal purpose (rule 6) | REJECTED |
| Meal over 30 EUR, or client meal over 80 EUR (rule 1) | REJECTED |
| Room rate over 120 EUR per night (rule 3) | REJECTED |
| Claimed amount differs from the document (rule 8) | MANUAL_REVIEW |
| Line items do not add up to the total (guard against a misread document) | MANUAL_REVIEW |
| Business purpose unclear, incl. a taxi that does not look like business (rules 2, 7) | MANUAL_REVIEW |
| Equipment / software / services over 200 EUR (rule 4) | MANUAL_REVIEW |
| Client meal over 30 EUR without the client's name, hotel bill without nights | MANUAL_REVIEW |
| Non-EUR document | MANUAL_REVIEW |
| Everything else | APPROVED |

Rules 9 and 10 are checked first and always send the claim to a person. After that, a rule violation
(REJECTED) outweighs an open question (MANUAL_REVIEW). The reasoning is the first, most important finding,
written from a template so it is consistent. MANUAL_REVIEW reasoning always says what the reviewer should
check.

**Why the AI does not make the decision.** The model reads messy documents and judges intent, which code
cannot do well. The policy, on the other hand, is a set of exact thresholds, which a model applies
unreliably (for example 200.00 vs 200.01). Splitting the two makes every decision explainable, repeatable
and unit-tested. It also limits prompt injection: text inside a PDF cannot make the pipeline approve
anything, because the model never outputs a decision.

### Interpretations of the policy

The policy leaves some cases open. These are the choices made:

- **REJECTED vs MANUAL_REVIEW.** A broken rule (alcohol, personal, over a meal or nightly limit) is REJECTED.
  Missing or inconsistent information that a person can clear up (vague purpose, amount mismatch, missing
  client name) is MANUAL_REVIEW.
- **Duplicates:** all claims with the same document go to MANUAL_REVIEW, because the pipeline cannot know
  which one is legitimate.
- **Alcohol rejects the whole claim.** There is no partial approval in the output format.
- **Accommodation limit is per night of the room only.** Other items on a hotel bill (dinner, parking) do not
  count toward it (claim 17: 140 EUR bill, 110 EUR room → approved).
- **Rooms, venues and coworking passes are `services`, not `accommodation`.** Accommodation means overnight
  stays (claims 5, 31, 36).
- **`amount_eur` is the amount on the document**, not the claimed amount (claim 13 shows 10.00, claimed 30.00).

## Results of the committed run

`results.csv` comes from one run of `gemini-3.5-flash-lite` over all 40 claims:

| Decision | Claims | Amount |
|---|---|---|
| APPROVED | 22 | 1,651.70 EUR |
| MANUAL_REVIEW | 13 | 1,671.00 EUR |
| REJECTED | 5 | 547.00 EUR |

`uv run expense-eval` reports **40/40 decisions and 40/40 categories** matching the hand-labelled set in
`eval/expected.csv`. That includes the cases that need care:

- **Duplicates under different file names:** 8/23 and 21/25 were found by content and sent to review together.
- **Amount mismatch:** claim 13 claims 30.00, but the ticket shows 10.00.
- **Description contradicts the receipt:** claim 10 says "headset", but the receipt shows a game controller and a
  video game (personal, rejected). Claim 1 says "client lunch", but the receipt shows beer and brandy (alcohol).
- **Suspicious taxi:** claim 33 is a ride at 03:10 on a Saturday, sent to review.
- **Mixed bills:** claim 17 is a hotel bill of 140, but the room is 110 per night (approved). Claim 30 has the
  laptop as its largest item, so the category is equipment.
- **Edge cases:** claim 12 is exactly 200.00 (approved), claim 22 is 150 per night over 2 nights (rejected),
  and claims 15 and 35 are credit notes (review).

The golden labels are my reading of the policy. Borderline cases (33, 36) could reasonably be labelled
differently, and the eval makes any such difference visible rather than hiding it.

## Rate limits and error handling

- **Rate limit:** requests are spaced evenly to stay under `--rpm` (default 12/min). Retries go through the
  same limiter, so they cannot push the pipeline over the limit.
- **Temporary errors** (429, 500, 502, 503, 504, timeouts, network errors, malformed JSON) are retried up to
  `--max-attempts` times with exponential backoff and jitter. For 429 the wait suggested by the API
  (`retryDelay`) is used when present.
- **Daily quota used up:** detected from the 429 details. The pipeline stops calling the API instead of
  retrying for nothing. The remaining claims are written as MANUAL_REVIEW with the reason.
- **Configuration errors** (invalid key, no access, unknown model) stop the run at once with a clear message,
  instead of producing 40 meaningless rows.
- **A document that still fails** (or is missing) becomes MANUAL_REVIEW with the error in the reasoning. One
  bad document never stops the run.
- **Cache:** every successful answer is stored in `.cache/extractions/`. The key covers the model, prompt
  version, prompt and PDF bytes. Re-running costs no requests, and after a quota stop a re-run only processes
  what is missing.

The SDK has built-in retries, but they are not used: they bypass the rate limiter, ignore `retryDelay`, do not
retry invalid JSON and cannot stop on an exhausted daily quota.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Gemini API error 404: models/... is not found` | The model name is not available for this key. List the available ones (below) and pass one with `--model` or `GEMINI_MODEL`. The run stops at once, so this costs no quota. |
| `Gemini API error 400/403 ... API key` | The key is wrong or missing. Check `.env`. |
| `HTTP 429, retrying in ...` | Normal: the per-minute limit was hit, and the pipeline waits and retries. If the *daily* limit is used up, the remaining claims are marked MANUAL_REVIEW. Run again after the reset (09:00 in Serbia); finished claims come from the cache. |
| `uv sync` cannot download packages | Network or proxy problem reaching PyPI. As a last resort, `rm uv.lock && uv sync` resolves the packages fresh. |

List the models your key can use:

```bash
uv run python -c "import os; from dotenv import load_dotenv; from google import genai; load_dotenv(); \
[print(m.name) for m in genai.Client(api_key=os.environ['GEMINI_API_KEY']).models.list() if 'lite' in m.name]"
```

## Project layout

```
policy.toml                   expense policy: limits for the rules engine + policy text for the model
data/                         claims.csv and the 40 PDF documents
src/expense_pipeline/
  models.py                   Claim, Extraction (the model's JSON schema), Result
  llm.py                      Gemini call: prompt, rate limiter, retries, cache
  rules.py                    policy engine: category, amount, decision, reasoning
  pipeline.py                 load claims, extract, find duplicates, decide, write results.csv
  cli.py                      `expense-pipeline` command
  evaluate.py                 `expense-eval` command (regression check)
  ui.py, ui.html              `expense-ui` command: dashboard (live run + review)
eval/expected.csv             hand-labelled expected category and decision for all 40 claims
tests/                        unit tests: rules, error handling, UI, eval (no network needed)
.github/workflows/ci.yml      CI: tests + eval of the committed results.csv on every push
results.csv                   output of one run
pyproject.toml, uv.lock       dependencies and commands; exact locked versions
.python-version               Python version used by uv
.env.example                  template for .env (API key, optional model override)
```

## Protecting against regressions (bonus)

A change to the prompt, the model or the rules can silently change decisions. The safeguards, partly built:

1. **Golden set (built).** `eval/expected.csv` holds the expected category and decision for every claim, with
   a note on why. `uv run expense-eval` compares a `results.csv` with it, checks the output format (valid
   category and decision, two-decimal amounts, non-empty reasoning), prints every difference with the
   model's reasoning, and exits with code 1 on any decision mismatch.
2. **Unit tests for the rules (built).** The policy logic is plain code, so boundaries (30.00 vs 30.01,
   200.00 vs 200.01, per-night rate), duplicates, credit notes and error handling are tested without calling
   the model (`uv run pytest`).
3. **In CI (partly built).** `.github/workflows/ci.yml` runs `pytest` and checks the committed `results.csv`
   with `expense-eval` on every push, with no API key needed. Next step: run the pipeline against the real model whenever
   `llm.py`, `models.py`, `policy.toml` or the model name changes, and block the merge if decisions drop below
   the current baseline. Run it a few times, because model output varies between calls, and track the pass
   rate per claim rather than a single run.
4. **Grow the golden set.** Every case a human reviewer overturns in production is added to it, especially
   the hard ones (vague purposes, mixed invoices, unusual vendors). Bump `PROMPT_VERSION` in `llm.py` with
   every prompt change, so cached answers from the old prompt are not reused and results stay traceable.
5. **Pin the model version (done):** a named model instead of a `-latest` alias, so the provider cannot change
   the model underneath. Upgrade deliberately, with an eval run.

## What I would improve with more time

- **Record the model and prompt version** with each result, so every decision can be traced to what made it.
- **Cross-check the model's totals** against text read locally from the PDF (e.g. `pypdf`), and run a second
  extraction for documents where they disagree.
- **Use a confidence signal:** send low-confidence extractions to MANUAL_REVIEW explicitly instead of relying
  only on the line-item sum check.
- **Process documents concurrently** within the rate limit. Sequential processing at 12/min is fine for 40
  documents, not for thousands.
- **Currency conversion** with the exchange rate on the document date, instead of sending non-EUR documents to
  review.
- **More context for duplicates and patterns:** compare with previously reimbursed claims, not just the current
  batch, and flag claims submitted long after the document date.
- **Make the review UI interactive:** let the reviewer record their decision and feed it back into the golden set.
  Show the extracted line items next to the PDF.
- **Structured logging and metrics** (tokens used, retries, latency, decisions per category) for monitoring.
