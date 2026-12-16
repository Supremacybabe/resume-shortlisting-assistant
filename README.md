# Resume Shortlisting Assistant (AI-12)

A Streamlit + Groq + pandas mini-project that ranks anonymised, synthetic candidate profiles against a job description and explains the evidence behind each match.

**Live app:** https://resume-shortlisting-assistant-9tnis6nhxscsnjbnftryof.streamlit.app/ (Streamlit Community Cloud). Add `GROQ_API_KEY` in app Secrets for live AI scoring.

## 1. Problem and dataset
The app helps demonstrate a structured, explainable shortlisting workflow. It is a classroom decision-support prototype, not an automated hiring system.

The included dataset `data/candidates.csv` contains **48 synthetic rows**. It can be regenerated with `python scripts/generate_sample_data.py`. It contains only `candidate_id, degree, experience_years, skills, projects, certifications`. C047 and C048 are deliberately identical profiles to test repeatability. No real candidate or personal data is included.

## 2. Workflow and division of work

| Step | Component | Responsibility |
|---|---|---|
| CSV upload, preview and validation | Streamlit + pandas | Required columns, empty/invalid data, duplicate IDs and invalid experience |
| Personal-attribute safety | Python | Refuses files with columns such as name, gender, age, photo, email or phone |
| Hard filters | pandas | Minimum experience and minimum degree |
| Job-description extraction | Groq LLM | Extracts must-have and nice-to-have skill lists as JSON |
| Pre-ranking | pandas | Computes exact skill coverage and limits AI scoring to the selected top N |
| Candidate scoring | Groq LLM | Returns a 0-100 score and matched JD skills |
| Missing skills | Python | Derives missing skills and removes any AI-claimed skill not in the JD list |
| Explanation | Groq LLM | Produces two concise, neutral lines for shortlisted candidates |
| Counts, averages, ordering and comparisons | pandas + Streamlit | Deterministic calculations and side-by-side comparison |

Only experience, skills, projects and certifications are sent in each candidate scoring profile. Candidate IDs and degree are not sent to the scoring model. The whole CSV is never sent to the model. Candidate text is explicitly marked as untrusted data in prompts.

## 3. Model and prompts
Default model: `openai/gpt-oss-120b` through the Groq API. Override it with `GROQ_MODEL`.

Prompt files:
- `prompts/jd_extract.txt`: extracts JD skill lists.
- `prompts/score_v1.txt`: baseline scoring instructions.
- `prompts/score_v2.txt`: revised scoring prompt with a weighted 100-point rubric (55 must-have, 15 nice-to-have, 15 projects, 10 experience, 5 certifications).
- `prompts/justify.txt`: neutral two-line explanation.

The prompt improvement to evaluate is v1 -> v2. Do not claim v2 is better unless the live test results support that conclusion. Run both versions and record actual outcomes in `test-log.md`.

## 4. Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
# Add your own GROQ_API_KEY to .env; never commit it.
streamlit run app.py
```

Offline tests (no API key required):

```bash
pytest -v
```

Optional live Groq acceptance tests (requires your own API key and may consume API quota):

```bash
python tests/run_llm_tests.py --prompt-version v1
python tests/run_llm_tests.py --prompt-version v2
```

The live suite covers JD extraction, an unclear JD, strong/weak matches, identical profiles, score stability, allowed matched skills, score bounds, neutral justifications and prompt-injection resistance. Record the real pass/fail output in `test-log.md`.

## 5. Secrets
The app reads `GROQ_API_KEY` from Streamlit secrets first, then the local environment/`.env`. For Streamlit Community Cloud, add this under **App settings -> Secrets**:

```toml
GROQ_API_KEY = "your-key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Never paste a real API key into source code, README, screenshots, or Git history. `.env` and `.streamlit/secrets.toml` are ignored by Git.

## 6. Responsible AI
- Use only the supplied synthetic dataset or other fully anonymised, authorised test data.
- The app refuses personal-attribute columns; it does not evaluate names, gender, age, photos or similar attributes.
- The model receives only the minimum candidate profile fields required for matching.
- AI scores and explanations can be wrong or inconsistent. Review the evidence and compare profiles manually.
- Identical-profile and repeated-score checks are included to expose instability.
- **A human must make every final hiring decision.** This prototype must not be used as the sole basis for hiring or rejection.

## 7. Deployment (Streamlit Community Cloud)
1. Open Streamlit Community Cloud and choose **New app**.
2. Select `Supremacybabe/resume-shortlisting-assistant`, branch `main`, main file `app.py`.
3. Add `GROQ_API_KEY` in app Secrets (never in GitHub).
4. Deploy, open the app and test with the synthetic sample data.
5. Paste the actual deployed URL into the Live app line above.

## Project structure

```text
app.py
core.py
requirements.txt
requirements-dev.txt
.env.example
README.md
test-log.md
data/candidates.csv
prompts/jd_extract.txt
prompts/score_v1.txt
prompts/score_v2.txt
prompts/justify.txt
scripts/generate_sample_data.py
tests/test_core.py
tests/run_llm_tests.py
.github/workflows/tests.yml
```
