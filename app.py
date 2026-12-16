"""Streamlit UI for the Resume Shortlisting Assistant (AI-12)."""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

import core

load_dotenv()

SAMPLE_PATH = Path(__file__).parent / "data" / "candidates.csv"
SAMPLE_JD = """We are hiring a Data Scientist.
Must have: Python, SQL, Pandas and Machine Learning experience, plus solid Statistics.
Nice to have: Scikit-learn, Data Visualization and exposure to NLP.
The role involves building predictive models and presenting insights to stakeholders."""

st.set_page_config(page_title="Resume Shortlisting Assistant", page_icon="📋", layout="wide")


def get_secret(name: str, default=None):
    """st.secrets first (Streamlit Cloud), then environment / .env (local)."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.getenv(name, default)


def _cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(df, jd, min_exp, min_level, top_k, max_score, prompt_version, model,
                 manual_must_have="", manual_nice_to_have=""):
    st.session_state.pop("result", None)

    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is not set. Add it to Streamlit secrets (or a local .env file).")
        return
    try:
        jd = core.check_jd(jd)
    except core.ValidationError as e:
        st.error(str(e))
        return

    client = Groq(api_key=api_key) if api_key else None

    manual_must = core._clean_list([s for s in manual_must_have.split(";")])
    manual_nice = core._clean_list([s for s in manual_nice_to_have.split(";")])
    if manual_must:
        skills = {"must_have": manual_must,
                  "nice_to_have": [s for s in manual_nice
                                   if core.norm_skill(s) not in {core.norm_skill(x) for x in manual_must}]}
    else:
        if client is None:
            st.error("GROQ_API_KEY is missing. Add it to Streamlit Cloud secrets.")
            return
        jd_key = _cache_key("jd_skills", model, jd)
        cached_skills = st.session_state.setdefault("jd_skill_cache", {})
        try:
            if jd_key not in cached_skills:
                with st.spinner("Extracting skills from the job description..."):
                    cached_skills[jd_key] = core.extract_jd_skills(client, model, jd)
            skills = cached_skills[jd_key]
        except core.AIError as e:
            st.error(f"Could not extract skills: {e}")
            st.info("Enter the must-have skills below, separated by semicolons, then click Shortlist candidates again.")
            return
    if not skills["must_have"]:
        st.warning(
            "No clear must-have skills were found in this job description, so candidates cannot be "
            "scored fairly. Add specific required skills or tools and try again."
        )
        return

    filtered, stats = core.apply_hard_filters(df, min_exp, min_level)
    if filtered.empty:
        st.warning(
            f"No candidates passed the hard filters ({stats['failed_experience']} failed experience, "
            f"{stats['failed_degree']} failed degree). Relax the filters in the sidebar."
        )
        return

    filtered = core.add_coverage(filtered, skills["must_have"])
    to_score = filtered.sort_values(
        ["must_have_coverage", "experience_years", "candidate_id"], ascending=[False, False, True]
    ).head(max_score)

    cache = st.session_state.setdefault("ai_cache", {})
    rows, failures, local_fallback = [], [], False
    bar = st.progress(0.0, text="Scoring candidates...")
    for i, (_, row) in enumerate(to_score.iterrows(), start=1):
        key = _cache_key("score", model, prompt_version, skills, core.build_profile(row))
        try:
            if key not in cache:
                if client is None:
                    raise core.AIError("Groq API key is unavailable.", fatal=True)
                cache[key] = core.score_candidate(client, model, skills, row, prompt_version)
            rows.append({"candidate_id": row["candidate_id"], **cache[key]})
        except core.AIError as e:
            if e.fallback_allowed:
                local_fallback = True
                break
            failures.append((row["candidate_id"], str(e)))
            if e.fatal:
                break
        bar.progress(i / len(to_score), text=f"Scored {i} of {len(to_score)}")
    bar.empty()

    if local_fallback:
        rows = [{"candidate_id": row["candidate_id"],
                 **core.local_score_candidate(skills, row)}
                for _, row in to_score.iterrows()]
        st.warning("Groq rate limit reached. Results below use the transparent local fallback rubric, "
                   "not AI-generated scores. Retry AI scoring after the quota resets.")
    elif not rows:
        st.error("AI scoring failed for every candidate. " + (failures[0][1] if failures else ""))
        return

    cols = ["candidate_id", "degree", "experience_years", "must_have_coverage", "skills", "projects", "certifications"]
    ranked = core.rank_results(pd.DataFrame(rows).merge(to_score[cols], on="candidate_id"))
    ranked["justification"] = "Not shortlisted"

    with st.spinner("Writing justifications..."):
        for idx in ranked.head(top_k).index:
            row = ranked.loc[idx]
            res = {k: row[k] for k in ("score", "matched_skills", "missing_skills")}
            if local_fallback:
                ranked.at[idx, "justification"] = (
                    f"Local rubric matched {len(res['matched_skills'])} listed JD skill(s).\n"
                    f"Missing skills: {', '.join(res['missing_skills']) or 'none'}."
                )
                continue
            key = _cache_key("justify", model, res, core.build_profile(row))
            try:
                if key not in cache:
                    cache[key] = core.justify_candidate(client, model, row, res)
                ranked.at[idx, "justification"] = cache[key]
            except core.AIError as e:
                ranked.at[idx, "justification"] = f"(justification unavailable: {e})"

    st.session_state["result"] = {
        "ranked": ranked, "skills": skills, "stats": stats, "failures": failures,
        "top_k": top_k, "model": model, "prompt_version": prompt_version,
        "local_fallback": local_fallback,
    }


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def render_results(res):
    ranked, top_k = res["ranked"], res["top_k"]
    stats, skills = res["stats"], res["skills"]

    st.subheader("3. Ranked shortlist")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates in file", stats["total"])
    c2.metric("Passed hard filters", stats["passed"])
    c3.metric("Scored by local fallback" if res.get("local_fallback") else "Scored by AI", len(ranked))
    c4.metric("Average score", f"{ranked['score'].mean():.1f}")

    st.markdown(
        f"**Must-have:** {', '.join(skills['must_have'])}  \n"
        f"**Nice-to-have:** {', '.join(skills['nice_to_have']) or '-'}"
    )
    if res["failures"]:
        with st.expander(f"{len(res['failures'])} candidate(s) could not be scored"):
            for cid, msg in res["failures"]:
                st.write(f"- {cid}: {msg}")

    for g in core.find_identical_profile_groups(ranked):
        if g["consistent"]:
            st.info(f"Identical profiles {', '.join(g['ids'])} received the same score ({g['scores'][0]}).")
        else:
            st.warning(f"Identical profiles {', '.join(g['ids'])} received different scores {g['scores']}. Review manually.")
    if ranked.head(top_k)["score"].duplicated().any():
        st.caption("Ties are broken by keyword coverage, then experience, then candidate_id.")

    table = ranked.head(top_k)[
        ["rank", "candidate_id", "score", "must_have_coverage", "matched_skills", "missing_skills", "justification"]
    ].copy()
    for col in ("matched_skills", "missing_skills"):
        table[col] = table[col].map("; ".join)
    table["justification"] = table["justification"].str.replace("\n", " ")
    st.dataframe(
        table, hide_index=True,
        column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
            "must_have_coverage": st.column_config.NumberColumn("Keyword coverage", format="%.2f"),
        },
    )
    st.download_button("Download shortlist (CSV)", table.to_csv(index=False), "shortlist.csv", "text/csv")

    if len(ranked) > top_k:
        with st.expander(f"Other scored candidates ({len(ranked) - top_k})"):
            rest = ranked.iloc[top_k:][["rank", "candidate_id", "score", "must_have_coverage"]]
            st.dataframe(rest, hide_index=True)

    render_comparison(ranked)
    render_stability(res)


def render_comparison(ranked):
    st.subheader("4. Side-by-side comparison")
    ids = ranked["candidate_id"].tolist()
    if len(ids) < 2:
        st.info("At least two scored candidates are needed to compare.")
        return
    a_col, b_col = st.columns(2)
    a = a_col.selectbox("Candidate A", ids, index=0, key="cmp_a")
    b = b_col.selectbox("Candidate B", ids, index=1, key="cmp_b")
    if a == b:
        st.warning("Pick two different candidates.")
        return
    ra, rb = (ranked[ranked["candidate_id"] == x].iloc[0] for x in (a, b))

    def col(r):
        return {
            "Rank": r["rank"], "Score": r["score"], "Experience (years)": f"{r['experience_years']:g}",
            "Degree": r["degree"], "Keyword coverage": f"{r['must_have_coverage']:.2f}",
            "Matched skills": "; ".join(r["matched_skills"]) or "-",
            "Missing skills": "; ".join(r["missing_skills"]) or "-",
            "Certifications": r["certifications"], "Projects": r["projects"],
            "Justification": r["justification"].replace("\n", " "),
        }

    st.table(pd.DataFrame({a: col(ra), b: col(rb)}).astype(str))
    diff = int(ra["score"]) - int(rb["score"])
    st.caption(f"{a} vs {b}: score difference {diff:+d}." if diff else f"{a} and {b} have the same score.")


def render_stability(res):
    with st.expander("Responsible AI: score stability check"):
        st.caption("Re-scores one candidate twice (bypassing the cache) and compares the results.")
        ranked = res["ranked"]
        cid = st.selectbox("Candidate", ranked["candidate_id"].tolist(), key="stab_id")
        if st.button("Run stability check"):
            api_key = get_secret("GROQ_API_KEY")
            if not api_key:
                st.error("GROQ_API_KEY is not set.")
                return
            row = ranked[ranked["candidate_id"] == cid].iloc[0]
            try:
                with st.spinner("Scoring twice..."):
                    out = core.stability_check(
                        Groq(api_key=api_key), res["model"], res["skills"], row, res["prompt_version"]
                    )
            except core.AIError as e:
                st.error(str(e))
                return
            st.write(f"Scores: {out['scores']} - spread {out['spread']} point(s).")
            (st.success if out["spread"] <= 5 else st.warning)(
                "Stable (within 5 points)." if out["spread"] <= 5 else "Unstable: treat this score with caution."
            )


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.title("📋 Resume Shortlisting Assistant")
st.caption("Ranks anonymised candidate profiles against a job description and explains each match.")

model = get_secret("GROQ_MODEL", core.DEFAULT_MODEL)
versions = ["v1", "v2"]

with st.sidebar:
    st.header("Settings")
    st.caption(f"Model: `{model}`")
    prompt_version = st.selectbox(
        "Scoring prompt version", versions,
        index=versions.index(core.DEFAULT_PROMPT_VERSION) if core.DEFAULT_PROMPT_VERSION in versions else 0,
    )
    st.subheader("Hard filters (pandas)")
    min_exp = st.number_input("Minimum experience (years)", 0.0, 40.0, 0.0, 0.5)
    min_degree = st.selectbox("Minimum degree", list(core.DEGREE_OPTIONS))
    st.subheader("Shortlist")
    top_k = st.slider("Candidates to shortlist", 1, 15, 5)
    max_score = st.slider("Maximum candidates to score", 5, 40, 20)
    st.info(
        "Scores use skills, experience, projects and certifications only. "
        "**Final hiring decisions stay with a human.**"
    )

st.subheader("1. Candidate data")
uploaded = st.file_uploader("Upload candidates CSV", type="csv")
use_sample = st.checkbox("Use the sample dataset (used when no file is uploaded)", value=True)
if uploaded is None and not use_sample:
    st.info("Upload a CSV or tick the sample dataset to begin.")
    st.stop()

try:
    df = core.load_csv(uploaded if uploaded is not None else SAMPLE_PATH)
except core.ValidationError as e:
    st.error(str(e))
    st.stop()

ignored = df.attrs.get("ignored_columns", [])
st.caption(f"{len(df)} candidates loaded." + (f" Ignored extra columns: {', '.join(ignored)}." if ignored else ""))
st.dataframe(df, hide_index=True)

st.subheader("2. Job description")
jd = st.text_area("Paste the job description", value=SAMPLE_JD, height=180)
with st.expander("Manual JD skills (use if Groq quota is temporarily unavailable)"):
    st.caption("Enter skill names separated by semicolons. Must-have is required for manual mode.")
    manual_must_have = st.text_input("Must-have skills", placeholder="Python; SQL; Pandas; Machine Learning; Statistics")
    manual_nice_to_have = st.text_input("Nice-to-have skills", placeholder="Scikit-learn; TensorFlow; NLP")

if st.button("Shortlist candidates", type="primary"):
    run_pipeline(df, jd, min_exp, core.DEGREE_OPTIONS[min_degree], top_k, max_score,
                 prompt_version, model, manual_must_have, manual_nice_to_have)

if "result" in st.session_state:
    render_results(st.session_state["result"])

st.divider()
st.caption("AI-generated scores are decision support only. A human must make the final hiring decision.")
