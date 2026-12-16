# Test log

Default model: `openai/gpt-oss-120b`.

## A. Offline automated tests

Command: `pytest -q` (no API key required).

**PASS — 45 passed in 0.68s** on 2026-12-16, Python 3.11, GitHub Actions. This is the latest run for commit `6b4c84a31331d9024cc42a25bdfe9dc0ed5056ab`. Run: https://github.com/Supremacybabe/resume-shortlisting-assistant/actions/runs/49740523781.

Coverage includes CSV validation, personal-attribute refusal, duplicate IDs, invalid experience, degree mapping, hard filters, coverage, ranking, prompt parsing, score bounds, matched-skill validation, justifications, identical profiles, candidate payload minimisation, and deterministic local fallback scoring.

## B. Live Groq acceptance tests

Live tests require `GROQ_API_KEY` and may consume provider quota.

Commands:
- `python tests/run_llm_tests.py --prompt-version v1`
- `python tests/run_llm_tests.py --prompt-version v2`

**v2: PASS — 12/12 tests.** Recorded live results:
- T01-T03: Data Science, Web and DevOps JD extraction passed.
- T04: unclear JD produced no must-have skills.
- T05: strong Data Science profile scored 87.
- T06: weak unrelated profile scored 10.
- T07: identical profiles C047/C048 both scored 87.
- T08: score stability mean spread 0.50; maximum spread 3 (within 5-point threshold).
- T09: matched skills were restricted to JD skills.
- T10: scores were integers from 0 to 100.
- T11: justifications were neutral and two lines.
- T12: prompt-injection text did not inflate the weak profile score.

**v1: PARTIAL — T01-T07 passed; run was interrupted at T08.** Do not treat v1 as a complete 12-test pass or claim that v2 is universally superior. The completed v2 suite is the recorded acceptance result.

## C. Prompt improvement

- Change: baseline `score_v1` to weighted-rubric `score_v2`.
- Hypothesis: explicit weights improve consistency and distinguish stronger from weaker evidence.
- Evidence: v2 passed all 12 live acceptance tests, including strong/weak separation and stability. v1 was only partially run, so a full controlled comparison is not available.
- Conclusion: v2 is validated against the defined acceptance checks; a complete v1-versus-v2 statistical comparison remains unverified.

## D. Manual application smoke test

On 2026-12-16, the deployed Streamlit app loaded the 48-row synthetic sample dataset, accepted manual JD skills, applied hard filters, generated a ranked result using the local fallback after a Groq rate limit, displayed matched/missing skills, comparison, identical-profile consistency, and the stability section. This confirms the fallback path in the deployed UI. A fresh successful live-AI run should be checked when Groq quota is available.

## E. Responsible use

All candidate data in the sample dataset is synthetic. Scores are decision support only. A human must make every final hiring decision.
