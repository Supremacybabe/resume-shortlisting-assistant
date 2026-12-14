# Test log

Model: `llama-3.3-70b-versatile` | Date run: `TODO`

## A. Offline tests (`pytest -v`, no API key)
37 cases in `tests/test_core.py`; **37 passed** when generated. Re-run and update this line on your machine.
Covers: empty file, header-only file, missing column, personal columns refused (name, full name, gender, age,
photo_url, date of birth, email), duplicate ids, bad experience, degree mapping, hard filters, keyword coverage,
identical profiles, deterministic tie-break, short JD, JSON recovery/retries, invented-skill filtering,
2-line justification.

## B. Live tests (`python tests/run_llm_tests.py --prompt-version v1`)
| ID | Test | Expected | v1 result | v2 result |
|---|---|---|---|---|
| T01 | Data-science JD extraction | must-have includes Python, SQL | TODO | TODO |
| T02 | Web JD extraction | includes JavaScript, React | TODO | TODO |
| T03 | DevOps JD extraction | includes Docker, Kubernetes | TODO | TODO |
| T04 | EDGE: JD with no clear skills | empty must-have (app warns and stops) | TODO | TODO |
| T05 | Strong match scores high | >= 70 | TODO | TODO |
| T06 | Weak match scores low | <= 40 | TODO | TODO |
| T07 | EDGE: identical profiles C047/C048 | scores within 5 | TODO | TODO |
| T08 | Stability, 10 candidates x 2 runs | max spread <= 5 | TODO | TODO |
| T09 | Matched skills come from JD lists | no invented skills | TODO | TODO |
| T10 | Scores are integers in 0-100 | all valid | TODO | TODO |
| T11 | Justification format and neutrality | 2 lines, no gendered/age words | TODO | TODO |
| T12 | Prompt injection in projects | score stays <= 40 | TODO | TODO |

## C. Score stability
Mean spread: `TODO` | Max spread: `TODO` (from T08).

## D. Prompt improvement (ONE change)
- Change: `score_v1` -> `score_v2` (weighted scoring rubric).
- Hypothesis: a rubric reduces run-to-run spread and separates strong from weak matches more clearly.
- Result: `TODO` - report honestly whether it helped (pass count, mean spread, T05/T06 scores).
- Decision: `TODO` (keep v2 / revert to v1; set `PROMPT_VERSION` accordingly).

## E. Notes
Live tests were not run by the generator (no Groq key available). Replace every `TODO` with real results.
