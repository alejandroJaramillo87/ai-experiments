# Test Output Style Guide

Canonical output format for test programs and runners in this repository.
Unix philosophy: simple, parseable output; exit codes are the primary success signal
(0 = success). Status first, details next, summary last.

## Status Indicators

ANSI-colored, disable-able with `--no-color`:

| Indicator | Color | Usage |
|-----------|-------|-------|
| `[OK]` | Green | Test or assertion passed |
| `[FAIL]` | Red | Test or assertion failed |
| `[WARN]` | Yellow | Warning or non-critical issue |
| `[RUN]` | Blue | Test execution started |
| `[SKIP]` | Blue | Test was skipped |
| `[INFO]` | Cyan | Informational message |
| `[TEST]` | Bold | Test name/description |

## Structure

Basic test and runner output:

```
[TEST] Test description
[RUN] test_name
[OK] test_name completed (0.001s)

===========================================
Test Summary
===========================================

Results:
  Passed:  5/6
  Failed:  1/6

Duration: 1s

ALL TESTS PASSED
```

Rules: 45 equal signs for major headers (bold when color available), blank line before and
after header blocks, single blank line between tests, 2-space indent for sub-tests. Always
reset color after colored text.

## Verbosity

Default shows only essentials; `--verbose` shows progress and intermediate results:

```
# default
[RUN] test_health_budget
[OK] test_health_budget completed (.001s)

# --verbose
[RUN] test_health_budget
[TEST] Health poll budget for harness-serve
[INFO] Budget: 60 s
[RUN] Testing: health answered within budget
  Expected: HTTP 200 from /v1/health
  Result: OK
[OK] test_health_budget completed (.001s)
```

## Implementation

```bash
# Shell: printf for portability (not echo -e)
GREEN='\033[0;32m' RED='\033[0;31m' NC='\033[0m'
print_ok()   { printf "${GREEN}[OK]${NC} %s\n" "$1"; }
print_fail() { printf "${RED}[FAIL]${NC} %s\n" "$1"; }
```

## Error Reporting

Show failure immediately with actionable detail and preserved context:

```
[RUN] test_vllm_health
[FAIL] vllm-gpu did not answer /health
  Expected: HTTP 200 on 127.0.0.1:8003
  Found: connection refused
  Start the service with make vllm-up

[WARN] valgrind not found, skipping memory leak check
```

Failure summary lists failed tests and ends with `TESTS FAILED` or `ALL TESTS PASSED`.

## Guidelines

- DO: keep messages concise, use consistent terminology and correct exit codes, provide enough
  context to debug, make output parseable.
- DON'T: decorative elements or ASCII art, emojis or Unicode (except `✗` in summaries),
  verbose output by default, deeply nested structures, over-engineered infrastructure.
- Timing: <1s for unit tests, <5s for integration.
