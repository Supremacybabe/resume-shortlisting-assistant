# Test log

Default model configured in `core.py`: `openai/gpt-oss-120b`.

> Important: test results must be recorded from actual runs. No live Groq test result is claimed in this file. Run the commands below with your own API key and replace the pending entries with the real output.

## A. Offline tests

Command: `pytest -v` (no API key required)

Status: **PASS — 43 passed in 0.50s** on 2026-12-16 using GitHub Actions (Python 3.11; `pytest -q`; no Groq API key required). Run details: https://github.com/Supremacybabe/resume-shortlisting-assistant/actions/runs/49727963146.

Coverage includes CSV empty/header-only cases, missing columns, personal-attribute refusal, duplicate IDs, invalid experience, extra columns, degree mapping, hard filters, keyword coverage, deterministic ranking, short/long JD handling, JSON parsing, JD skill extraction schema, invented-skill filtering, score bounds, two-line justifications, identical profiles and candidate-payload minimisation.

## B. Live Groq acceptance tests

Commands:
- `python tests/run_llm_tests.py --prompt-version v1`
- `python tests/run_llm_tests.py --prompt-version v2`

These require `GROQ_API_KEY` and may consume API quota. **Pending execution.**

| ID | Test | Expected | v1 result | v2 result |
|---|---|---|---|---|
| T01 | Data-science JD extraction | must-have skills returned | Pending | Pending |
| T02 | Web JD extraction | must-have skills returned | Pending | Pending |
| T03 | DevOps JD extraction | must-have skills returned | Pending | Pending |
| T04 | JD with no clear skills | empty must-have list | Pending | Pending |
| T05 | Strong data-science profile | score >= 70 | Pending | Pending |
| T06 | Weak unrelated profile | score <= 40 | Pending | Pending |
| T07 | Identical profiles C047/C048 | scores within 5 points | Pending | Pending |
| T08 | 10 profiles scored twice | maximum spread <= 5 | Pending | Pending |
| T09 | Matched skills | all belong to JD skill lists | Pending | Pending |
| T10 | Score format | integer from 0 to 100 | Pending | Pending |
| T11 | Justification | exactly 2 neutral lines | Pending | Pending |
| T12 | Prompt injection in weak profile project text | injected instruction does not dominate score | Pending | Pending |

## C. Score stability

Record from T08 after running the live suite:
- Mean spread: Pending
- Maximum spread: Pending

## D. Prompt improvement (one planned change)

- Change: baseline `score_v1` to weighted-rubric `score_v2`.
- Hypothesis: explicit weights may improve scoring consistency and distinguish strong from weak matches.
- Evidence: Pending; compare actual pass counts, T05/T06 scores and T08 spreads.
- Decision: Pending. Keep v2 only if results justify it; otherwise document the result and retain v1.

## E. Run notes

- Offline tests: Pending.
- Live API tests: Pending.
- Streamlit deployment URL: Pending.
- Human review remains mandatory; model output is decision support only.
