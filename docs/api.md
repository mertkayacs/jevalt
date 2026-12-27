---
description: JevAlt's Jev-compatible API accepts Choice, Score and Noul questions and supports reasoning, abstention and conformal coverage sets.
lastmod: 2026-12-25
---

# API

JevAlt speaks TypeSafe's `POST /v1/systemone`. A request that works with Jev works here without changes. A few optional fields add what Jev does not have.

## Routes

| Method | Path | Authentication | Purpose |
|---|---|---|---|
| `GET` | `/health` | Open | Reports server status, loaded model and backend. |
| `GET` | `/v1/models` | Bearer `JEVALT_API_KEY` when set | Lists the loaded model. |
| `POST` | `/v1/systemone` | Bearer `JEVALT_API_KEY` when set | Answers Choice, Score and Noul questions. |

`/health` is open even when `JEVALT_API_KEY` is set. With the key set, `/v1/models` and `/v1/systemone` need the header `Authorization: Bearer <key>`. Without it, or with a wrong key, they return `401` (`missing or invalid API key`).

### GET /health

Returns `200` with the server status, the loaded model name and the backend name (`"llama.cpp"` or `"transformers"`).

```json
{
  "status": "ok",
  "model": "Deem-4B",
  "backend": "llama.cpp"
}
```

### GET /v1/models

Returns `200` with a `models` list containing the loaded model. `jevalt serve` leaves `release_date` empty (`""`); callers of `create_app` can pass a value.

```json
{
  "models": [
    {
      "name": "Deem-4B",
      "description": "JevAlt decision model (local)",
      "release_date": ""
    }
  ]
}
```

## Request

```json
{
  "state": "Hi, we were billed twice for March. Please refund the duplicate today.",
  "model": "jevalt",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {"billing": "Invoices, payments, refunds", "technical": "Bugs and outages"}
    },
    "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "Today", "Now"]},
    "refund": {"type": "noul", "instructions": "Does the customer ask for money back?"}
  }
}
```

| Field | Type | Notes |
|---|---|---|
| `state` | string, object or array | The evidence. Only put what the questions need in it. |
| `questions` | map of id to question | Answers come back under the same ids. |
| `model` | string | Accepted and ignored by a local server; the response names the model that answered. |

Question types:

| Type | `criteria` | Answer |
|---|---|---|
| `choice` | map of option to description (up to 62 options; up to 61 when `abstain` is enabled, because `unknown` takes one slot) | `choice`, `probabilities`, `confidence` |
| `score` | ordered list of 2 to 10 level descriptions or an ordered object mapping at least two level names to descriptions | `score` (probability-weighted zero-based position), `legend`, `probabilities`, `confidence` |
| `noul` | optional `{"true": ..., "false": ...}` | `noul`, the probability of yes |

`confidence` is `(n * p_max - 1) / (n - 1)`: 1 when all mass sits on one option, 0 when the distribution is flat. It matches the worked examples in TypeSafe's documentation.

### Named Score levels

The list above gives each level a numeric key (`"0"`, `"1"`, `"2"`). To give the levels names, send an object with the keys in order from lowest to highest. Make sure your JSON serializer preserves that order.

```json
{
  "state": "Please refund the duplicate charge today.",
  "questions": {
    "urgency": {
      "type": "score",
      "instructions": "How urgent is it?",
      "criteria": {"low": "Can wait", "medium": "Today", "high": "Now"}
    }
  }
}
```

In `answers.urgency`, both `probabilities` and `legend` keep the names. For example, `legend.medium` is `"Today"`. The numeric `score` uses each level's zero-based position in the request. With `probabilities` of `{"low": 0.05, "medium": 0.5, "high": 0.45}`, the score is `0 × 0.05 + 1 × 0.5 + 2 × 0.45 = 1.4`, just as in the list example below.

## When instructions and criteria disagree

Write the criteria so they agree with the instructions. If a Noul asks "Was it on time?" but its criteria say `yes` means "arrived after the deadline", the intended answer follows the criteria, and that is where these models still slip. TypeSafe lists the same case as a known weakness of Jev 1.13. JevAlt was trained on such pairs, yet on the held-out inverted-criteria rows the released models answer by the criteria only 43 to 71% of the time, close to the start checkpoint's 40 to 71% (14 to 41 decisions per language, `results/` in [jevalt-bench](https://huggingface.co/datasets/eschatialabs/jevalt-bench)).

## Extensions

All optional. Leave them out and the response has exactly Jev's shape.

| Field | Values | What it adds |
|---|---|---|
| `reasoning` | `"off"` (default), `"on"`, `"auto"` | `on`: the model writes a short reasoning trace, then decides. `auto`: it decides first and thinks again only for answers below a confidence threshold. Answers that used a trace carry it in `reasoning`. |
| `abstain` | `true` | Adds an `unknown` option to every Choice and Score. Its probability comes back as `unknown`. Without abstention, a user-supplied `unknown` is a regular Choice option or Score level. The added `unknown` consumes one of the 62 answer symbols, so a Choice can carry at most 61 supplied options when abstention is enabled (62 without it). Must be a JSON boolean: a string such as `"false"` or a number is rejected with 422. |
| `coverage` | `number from 0 to 1` | Adds `set`: the smallest group of options that contains the right answer with at least this probability, from conformal thresholds fitted on held-out data. Fitted levels such as `0.8`, `0.9`, `0.95` are examples. For a Noul, the options are `yes` and `no`, and only thresholds fitted for Noul are used, never the `default` ones. If the requested level has no fitted threshold, the smallest fitted level at or above it is used. The level used is returned as `coverage` in the answer. A request for `0.85` can return `coverage: 0.9` when that is the next fitted level. If no fitted level is at or above the request, no set is returned and `coverage` is null. The value must be a number from 0 to 1: anything else is rejected with 422. |
| `language` | `"en"`, `"tr"`, `"de"` | Language for the `unknown` wording and the reasoning trace. If you set `language` yourself, that value is used instead of detection. When it is missing, language is detected from the state and the questions together. |

## Response

```json
{
  "model": "Deem-4B",
  "answers": {
    "team": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.93, "technical": 0.07}, "confidence": 0.86},
    "urgency": {"type": "score", "score": 1.4, "legend": {"0": "Can wait", "1": "Today", "2": "Now"}, "probabilities": {"0": 0.05, "1": 0.5, "2": 0.45}, "confidence": 0.25},
    "refund": {"type": "noul", "noul": 0.97}
  },
  "usage": {"input_tokens": 212, "output_tokens": 3},
  "timing_ms": 42.3
}
```

| Field | Type | When present | Notes |
|---|---|---|---|
| `model` | string | Always | Name of the model that answered. |
| `answers` | map of id to answer | Always | Answers keyed by the request's question ids. |
| `usage` | object | Always | `input_tokens` for the compiled prompt; `output_tokens` counts one token per answer plus the reasoning trace tokens when reasoning runs. |
| `timing_ms` | number | Always | Time of the whole decision in milliseconds, rounded to one decimal. |
| `reasoning_mode` | string | When `reasoning` is `"on"` or `"auto"` | The reasoning mode used (`"on"` or `"auto"`). |
| `reasoned_fields` | array of strings | When `reasoning` is `"on"` or `"auto"` | Question ids that were re-scored with a reasoning trace (all fields for `"on"`, only uncertain fields for `"auto"`, or `[]` if none were uncertain). |

With `"reasoning": "auto"`, only uncertain answers are re-scored and carry `reasoning`:

```json
{
  "model": "Deem-4B",
  "answers": {
    "team": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.93, "technical": 0.07}, "confidence": 0.86},
    "urgency": {
      "type": "score",
      "score": 1.1,
      "legend": {"0": "Can wait", "1": "Today", "2": "Now"},
      "probabilities": {"0": 0.02, "1": 0.86, "2": 0.12},
      "confidence": 0.79,
      "reasoning": "The customer asks for the duplicate charge to be refunded today, so urgency is Today."
    },
    "refund": {"type": "noul", "noul": 0.97}
  },
  "usage": {"input_tokens": 212, "output_tokens": 21},
  "reasoning_mode": "auto",
  "reasoned_fields": ["urgency"],
  "timing_ms": 118.4
}
```

## Errors

| Status | Meaning |
|---|---|
| 401 | The server was started with `JEVALT_API_KEY` and the request did not send it as a bearer token. |
| 422 | The body is not valid: missing `state`, empty `questions`, an unknown type, or too many options. The message names the problem. |
