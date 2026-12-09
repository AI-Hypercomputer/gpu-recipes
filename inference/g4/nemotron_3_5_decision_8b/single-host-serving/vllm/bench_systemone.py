#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Standalone /v1/systemone and /v1/decisions benchmark and boundary probe.

Runs warmed, closed-loop concurrency sweeps against a deployed Nemotron 3.5
Decision vLLM endpoint, and can also export /v1/systemone payloads in NVIDIA
AIPerf inputs-json format (--export-aiperf-inputs). Each tier reports
requests/s, questions/s, amortized ms/q, client p50/p95/p99 latency, and error
and retry counts. The process exits with status 1 when a tier records an error
or a boundary probe fails. Uses Python stdlib only so it runs in any container
without external packages.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import statistics
import sys
import threading
import time
import urllib.parse


DECISION_ATTENTION_LAYOUTS = (
    "state_sees_own_question",
    "state_sees_no_questions",
)


def _systemone_payload(
    model: str,
    state: str,
    questions: dict[str, dict],
    decision_attention_layout: str = "",
) -> dict:
  payload: dict = {
      "model": model,
      "state": state,
      "questions": questions,
  }
  if decision_attention_layout:
    payload["read_kwargs"] = {
        "decision_attention_layout": decision_attention_layout,
    }
  return payload


def _make_questions(count: int) -> dict[str, dict]:
  base = [
      (
          "team",
          {
              "type": "choice",
              "instructions": "Which team should handle this ticket?",
              "criteria": {
                  "billing": "payments, invoices, and refunds",
                  "shipping": "delivery delays and tracking",
                  "tech": "bugs, outages, and login failures",
              },
          },
      ),
      (
          "refund",
          {
              "type": "noul",
              "instructions": "Is the customer asking for a refund?",
          },
      ),
      (
          "severity",
          {
              "type": "score",
              "instructions": "How severe is the customer impact?",
              "criteria": ["Low impact", "Degraded service", "Service outage"],
          },
      ),
  ]
  questions: dict[str, dict] = {}
  for idx in range(count):
    prefix, template = base[idx % len(base)]
    q = dict(template)
    if idx >= len(base):
      q["instructions"] = f"[Check {idx + 1}] {template['instructions']}"
      key = f"{prefix}_{idx}"
    else:
      key = prefix
    questions[key] = q
  return questions


def _make_state(target_tokens: int, variant_id: int) -> str:
  core = (
      f"Ticket #{variant_id}: Customer reports duplicate credit card charge on"
      " their enterprise plan and requests an immediate refund because the"
      " billing portal showed an error during checkout."
  )
  if target_tokens <= 250:
    return core
  filler = (
      "Account audit log entry showing normal service operation, routine"
      " health check passed, regional latency within nominal range, and no"
      " security incidents recorded in the billing ledger. "
  )
  target_chars = max(0, int(target_tokens * 5.9) - len(core))
  repeats = max(1, target_chars // len(filler))
  blob = filler * repeats
  half = len(blob) // 2
  return blob[:half] + "\n" + core + "\n" + blob[half:]


class _ConnPool:
  """Thread-local HTTP keep-alive connection pool."""

  def __init__(self, host: str, port: int, is_https: bool, timeout_s: float):
    self._host = host
    self._port = port
    self._is_https = is_https
    self._timeout_s = timeout_s
    self._local = threading.local()
    self._retry_lock = threading.Lock()
    self._retries = 0

  @property
  def retries(self) -> int:
    """Requests that were resent once after a connection error."""
    with self._retry_lock:
      return self._retries

  def post_json(self, path: str, payload_bytes: bytes) -> tuple[int, bytes, float]:
    """Posts JSON and returns (status, body, seconds).

    A connection error is retried once on a fresh connection. The returned
    time covers both attempts, and the resend is counted in `retries`.
    """
    conn = getattr(self._local, "conn", None)
    t0 = time.perf_counter()
    for attempt in range(2):
      if conn is None:
        cls = (
            http.client.HTTPSConnection
            if self._is_https
            else http.client.HTTPConnection
        )
        conn = cls(self._host, self._port, timeout=self._timeout_s)
        self._local.conn = conn
      try:
        conn.request(
            "POST",
            path,
            body=payload_bytes,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body, time.perf_counter() - t0
      except (http.client.HTTPException, OSError):
        try:
          conn.close()
        except OSError:
          pass
        conn = None
        self._local.conn = None
        if attempt == 1:
          raise
        with self._retry_lock:
          self._retries += 1
    raise RuntimeError("unreachable")


def _percentile_ms(sorted_vals: list[float], pct: float) -> float | None:
  """Returns the interpolated percentile, or None when there are no samples."""
  if not sorted_vals:
    return None
  idx = (len(sorted_vals) - 1) * (pct / 100.0)
  lo = math.floor(idx)
  hi = math.ceil(idx)
  value = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)
  return round(value, 2)


def run_tier(
    pool: _ConnPool,
    path: str,
    model: str,
    concurrency: int,
    num_requests: int,
    questions_per_req: int,
    state_tokens: int,
    warmup: int,
    decision_attention_layout: str = "",
) -> dict:
  questions = _make_questions(questions_per_req)
  payloads = [
      json.dumps(
          _systemone_payload(
              model=model,
              state=_make_state(state_tokens, i),
              questions=questions,
              decision_attention_layout=decision_attention_layout,
          ),
          separators=(",", ":"),
      ).encode("utf-8")
      for i in range(max(warmup, num_requests))
  ]

  warmup_latencies = []
  for i in range(warmup):
    status, body, dt = pool.post_json(path, payloads[i])
    if status != 200:
      raise RuntimeError(
          f"Warmup {i} failed HTTP {status}: {body.decode('utf-8', 'replace')[:300]}"
      )
    warmup_latencies.append(dt * 1000.0)

  latencies_ms: list[float] = []
  input_tokens_list: list[int] = []
  errors: list[str] = []
  lock = threading.Lock()

  def _one(idx: int) -> None:
    try:
      status, body, dt = pool.post_json(path, payloads[idx])
      if status != 200:
        with lock:
          errors.append(f"HTTP {status}: {body.decode('utf-8', 'replace')[:120]}")
        return
      data = json.loads(body)
      answers = data.get("answers", {})
      if len(answers) != questions_per_req:
        with lock:
          errors.append(
              f"expected {questions_per_req} answers, got {len(answers)}"
          )
        return
      usage = data.get("usage") or {}
      with lock:
        latencies_ms.append(dt * 1000.0)
        if "input_tokens" in usage:
          input_tokens_list.append(int(usage["input_tokens"]))
    except Exception as exc:  # pylint: disable=broad-except
      with lock:
        errors.append(f"{type(exc).__name__}: {exc}")

  # Count only the resends that happen inside the timed region.
  retries_before = pool.retries
  t_start = time.perf_counter()
  with ThreadPoolExecutor(max_workers=concurrency) as ex:
    list(ex.map(_one, range(num_requests)))
  wall_s = time.perf_counter() - t_start
  retries = pool.retries - retries_before

  latencies_ms.sort()
  ok = len(latencies_ms)
  req_per_s = ok / wall_s if wall_s > 0 else 0.0
  q_per_s = req_per_s * questions_per_req
  row: dict = {
      "concurrency": concurrency,
      "questions_per_req": questions_per_req,
      "state_tokens_target": state_tokens,
      "input_tokens_mean": (
          round(statistics.mean(input_tokens_list), 1)
          if input_tokens_list
          else None
      ),
      "requests_total": num_requests,
      "requests_ok": ok,
      "errors": len(errors),
      "error_samples": errors[:3],
      "retries": retries,
      "wall_s": round(wall_s, 3),
      "warmup_first_ms": round(warmup_latencies[0], 1) if warmup_latencies else None,
      "warmup_last_ms": round(warmup_latencies[-1], 1) if warmup_latencies else None,
      "req_per_s": round(req_per_s, 2),
      "questions_per_s": round(q_per_s, 2),
      "amortized_ms_per_q": round(1000.0 / q_per_s, 2) if q_per_s > 0 else None,
      "p50_ms": _percentile_ms(latencies_ms, 50),
      "p95_ms": _percentile_ms(latencies_ms, 95),
      "p99_ms": _percentile_ms(latencies_ms, 99),
  }
  if decision_attention_layout:
    row["decision_attention_layout"] = decision_attention_layout
  return row


def _post_probe(pool: _ConnPool, path: str, payload: dict) -> tuple[dict, dict | None]:
  """Posts one boundary probe and never raises.

  Returns:
    A (record, parsed_body) pair. The record always carries `status`. It gains
    `error`, and parsed_body is None, when the request fails, the status is not
    200, or the body is not a JSON object.
  """
  try:
    status, body, dt = pool.post_json(path, json.dumps(payload).encode("utf-8"))
  except (http.client.HTTPException, OSError) as exc:
    return {"status": None, "error": f"{type(exc).__name__}: {exc}"}, None
  rec: dict = {"status": status, "latency_ms": round(dt * 1000.0, 1)}
  if status != 200:
    rec["error"] = body.decode("utf-8", "replace")[:200]
    return rec, None
  try:
    data = json.loads(body)
  except ValueError as exc:
    rec["error"] = f"invalid JSON body: {exc}"
    return rec, None
  if not isinstance(data, dict):
    rec["error"] = f"expected a JSON object, got {type(data).__name__}"
    return rec, None
  return rec, data


def run_boundary_checks(
    pool: _ConnPool,
    model: str,
    decision_attention_layout: str = "",
) -> dict:
  """Probes /v1/decisions, long context scaling, and 256/257 options."""
  out: dict = {}

  rec, data = _post_probe(
      pool,
      "/v1/decisions",
      {
          "model": model,
          "input": "Customer says: I was charged twice for my order and want a refund.",
          "questions": [
              {
                  "type": "choice",
                  "instructions": "Which team should handle this ticket?",
                  "choices": [
                      {"value": "billing", "description": "payments and refunds"},
                      {"value": "shipping", "description": "delivery problems"},
                  ],
              }
          ],
      },
  )
  if data is not None:
    rec["snippet"] = json.dumps(data)[:260]
  out["decisions_api"] = rec

  ctx_results = []
  for tok in (2000, 8500, 16000, 32000):
    rec, data = _post_probe(
        pool,
        "/v1/systemone",
        _systemone_payload(
            model=model,
            state=_make_state(tok, 999),
            questions={
                "refund": {
                    "type": "noul",
                    "instructions": "Is the customer asking for a refund?",
                }
            },
            decision_attention_layout=decision_attention_layout,
        ),
    )
    rec = {"target_tokens": tok, **rec}
    if data is not None:
      try:
        rec["input_tokens"] = (data.get("usage") or {}).get("input_tokens")
        rec["noul"] = round(data["answers"]["refund"]["noul"], 4)
      except (KeyError, TypeError, AttributeError) as exc:
        rec["error"] = f"unexpected response shape: {type(exc).__name__}: {exc}"
    ctx_results.append(rec)
  out["context_scaling"] = ctx_results

  opt_results = []
  for n_opts in (256, 257):
    criteria = {f"dept_{i}": f"Department {i} general queue" for i in range(n_opts)}
    criteria["dept_137"] = "Duplicate billing charges and credit card refunds"
    rec, data = _post_probe(
        pool,
        "/v1/systemone",
        _systemone_payload(
            model=model,
            state="Customer was charged twice on their card and wants a refund.",
            questions={
                "route": {
                    "type": "choice",
                    "instructions": "Pick the exact department for this ticket.",
                    "criteria": criteria,
                }
            },
            decision_attention_layout=decision_attention_layout,
        ),
    )
    rec = {"options": n_opts, **rec}
    if data is not None:
      try:
        route = data["answers"]["route"]
        rec["choice"] = route["choice"]
        confidence = route.get("confidence")
        rec["confidence"] = (
            round(confidence, 4) if isinstance(confidence, (int, float)) else None
        )
      except (KeyError, TypeError, AttributeError) as exc:
        rec["error"] = f"unexpected response shape: {type(exc).__name__}: {exc}"
    opt_results.append(rec)
  out["option_boundary"] = opt_results
  return out


def _boundary_failures(bounds: dict) -> list[str]:
  """Names the probes that did not return a usable HTTP 200 response.

  The 257-option probe is informational, because the option ceiling belongs to
  the served build and a rejection there is the expected outcome.
  """
  failures = []
  if "error" in bounds["decisions_api"]:
    failures.append("decisions_api")
  for rec in bounds["context_scaling"]:
    if "error" in rec:
      failures.append(f"context_{rec['target_tokens']}")
  at_ceiling = bounds["option_boundary"][0]
  if "error" in at_ceiling:
    failures.append(f"options_{at_ceiling['options']}")
  return failures


def export_aiperf_inputs(
    output_path: str,
    model: str,
    num_requests: int,
    questions_per_req: int,
    state_tokens: int,
    decision_attention_layout: str = "",
) -> None:
  """Writes /v1/systemone payloads in AIPerf inputs-json format."""
  questions = _make_questions(questions_per_req)
  data = {
      "data": [
          {
              "session_id": f"req_{i}",
              "payloads": [
                  _systemone_payload(
                      model=model,
                      state=_make_state(state_tokens, i),
                      questions=questions,
                      decision_attention_layout=decision_attention_layout,
                  )
              ],
          }
          for i in range(num_requests)
      ]
  }
  with open(output_path, "w", encoding="utf-8") as f:
    json.dump(data, f, separators=(",", ":"))


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument(
      "--base-url",
      default="http://127.0.0.1:8000",
      help="Server root, for example http://my-service:8000.",
  )
  ap.add_argument("--model", default="nemotron-decide")
  ap.add_argument(
      "--concurrencies",
      default="1,4,8,16,32,64",
      help="Comma-separated closed-loop worker counts, one tier each.",
  )
  ap.add_argument("--questions-per-req", type=int, default=3)
  ap.add_argument(
      "--state-tokens",
      type=int,
      default=200,
      help=(
          "Approximate state length in tokens. Values of 250 or less send the"
          " short base ticket (about 170 input tokens per question)."
      ),
  )
  ap.add_argument(
      "--min-requests",
      type=int,
      default=120,
      help="Requests per tier. Each tier sends at least 10 per worker.",
  )
  ap.add_argument("--warmup", type=int, default=5)
  ap.add_argument("--timeout", type=float, default=180.0)
  ap.add_argument(
      "--boundaries",
      action="store_true",
      help="Also probe /v1/decisions, long contexts, and 256/257 options.",
  )
  ap.add_argument(
      "--decision-attention-layout",
      default=None,
      choices=DECISION_ATTENTION_LAYOUTS,
      help=(
          "Optional per-request read_kwargs.decision_attention_layout for"
          " /v1/systemone payloads. Omit to use the server default."
      ),
  )
  ap.add_argument("--output", default="", help="Write the full report as JSON.")
  ap.add_argument(
      "--export-aiperf-inputs",
      default="",
      help=(
          "Write --min-requests /v1/systemone payloads in AIPerf inputs-json"
          " format to this path and exit without sending requests."
      ),
  )
  args = ap.parse_args()
  layout = args.decision_attention_layout or ""

  if args.questions_per_req < 1:
    ap.error("--questions-per-req must be 1 or greater")
  if args.timeout <= 0:
    ap.error("--timeout must be greater than 0")
  if args.warmup < 0:
    ap.error("--warmup must be 0 or greater")

  if args.export_aiperf_inputs:
    if args.min_requests < 1:
      ap.error("--min-requests must be 1 or greater")
    if args.output or args.boundaries:
      ap.error(
          "--export-aiperf-inputs cannot be combined with --output or"
          " --boundaries"
      )
    export_aiperf_inputs(
        output_path=args.export_aiperf_inputs,
        model=args.model,
        num_requests=args.min_requests,
        questions_per_req=args.questions_per_req,
        state_tokens=args.state_tokens,
        decision_attention_layout=layout,
    )
    summary = {
        "exported_aiperf_inputs": args.export_aiperf_inputs,
        "sessions": args.min_requests,
        "questions_per_req": args.questions_per_req,
        "state_tokens_target": args.state_tokens,
    }
    if layout:
      summary["decision_attention_layout"] = layout
    print(json.dumps(summary), flush=True)
    return

  # A bare host:port parses with the host as the URL scheme, so add http://.
  base_url = args.base_url if "://" in args.base_url else f"http://{args.base_url}"
  parsed = urllib.parse.urlparse(base_url)
  if parsed.scheme not in ("http", "https") or not parsed.hostname:
    ap.error(f"--base-url must be an http or https URL, got {args.base_url!r}")
  is_https = parsed.scheme == "https"
  port = parsed.port or (443 if is_https else 80)
  pool = _ConnPool(parsed.hostname, port, is_https, args.timeout)

  try:
    concurrencies = [
        int(c_str.strip()) for c_str in args.concurrencies.split(",") if c_str.strip()
    ]
  except ValueError:
    ap.error(f"--concurrencies must be integers, got {args.concurrencies!r}")
  if any(c < 1 for c in concurrencies):
    ap.error("--concurrencies values must be 1 or greater")

  report: dict = {"base_url": base_url, "model": args.model, "tiers": []}
  if layout:
    report["decision_attention_layout"] = layout
  try:
    for c in concurrencies:
      n_req = max(args.min_requests, 10 * c)
      row = run_tier(
          pool=pool,
          path="/v1/systemone",
          model=args.model,
          concurrency=c,
          num_requests=n_req,
          questions_per_req=args.questions_per_req,
          state_tokens=args.state_tokens,
          warmup=args.warmup,
          decision_attention_layout=layout,
      )
      report["tiers"].append(row)
      print(json.dumps(row), flush=True)

    if args.boundaries:
      # Ensure at least one warmup call ran before timing boundaries.
      if not concurrencies and args.warmup > 0:
        _post_probe(
            pool,
            "/v1/systemone",
            _systemone_payload(
                model=args.model,
                state=_make_state(200, 0),
                questions=_make_questions(1),
                decision_attention_layout=layout,
            ),
        )
      report["boundaries"] = run_boundary_checks(
          pool, args.model, decision_attention_layout=layout
      )
      print(json.dumps({"boundaries": report["boundaries"]}), flush=True)
  finally:
    # Keep the tiers that finished even when a later step fails.
    if args.output:
      with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

  failures = [
      f"tier c={t['concurrency']}"
      for t in report["tiers"]
      if t["errors"] or not t["requests_ok"]
  ]
  if "boundaries" in report:
    failures += _boundary_failures(report["boundaries"])
  if failures:
    print(f"FAILED: {', '.join(failures)}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
  main()
