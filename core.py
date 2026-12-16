"""Core logic for the Resume Shortlisting Assistant (AI-12).

No Streamlit imports here, so everything can be unit-tested.

Division of labour (per the brief):
  * pandas / Python  -> validation, hard filters, counts, coverage, ranking, missing skills
  * Groq LLM         -> (1) JD skill extraction, (2) candidate score + matched skills,
                        (3) 2-line justification for shortlisted candidates
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PROMPT_DIR = ROOT / "prompts"

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")
SEED = 42
MIN_JD_CHARS = 30
MAX_JD_CHARS = 6000

REQUIRED_COLUMNS = [
    "candidate_id", "degree", "experience_years", "skills", "projects", "certifications",
]
TEXT_COLUMNS = ["degree", "skills", "projects", "certifications"]

# Personal-attribute columns the app must refuse (AI Rule, section 04 of the brief).
BLOCKED_TOKENS = {
    "name", "gender", "sex", "age", "dob", "birth", "photo", "image", "picture",
    "email", "phone", "mobile", "address", "nationality", "religion", "race",
    "ethnicity", "caste", "marital", "married",
}
BLOCKED_SUBSTRINGS = (
    "photo", "picture", "gender", "birth", "email", "phone", "nationality",
    "religion", "ethnic", "marital", "firstname", "lastname", "fullname",
)

DEGREE_OPTIONS = {"Any": 0, "Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}


class ValidationError(Exception):
    """The uploaded file or the job description is not acceptable."""


class AIError(Exception):
    """The Groq call failed or returned unusable output."""

    def __init__(self, message: str, fatal: bool = False, fallback_allowed: bool = False):
        super().__init__(message)
        self.fatal = fatal
        self.fallback_allowed = fallback_allowed  # True only for temporary quota/rate-limit failures


# --------------------------------------------------------------------------- #
# CSV loading & validation
# --------------------------------------------------------------------------- #
def _tokens(col: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(col).lower()) if t]


def find_blocked_columns(columns) -> list[str]:
    blocked = []
    for col in columns:
        toks = _tokens(col)
        joined = "".join(toks)
        if set(toks) & BLOCKED_TOKENS or any(s in joined for s in BLOCKED_SUBSTRINGS):
            blocked.append(str(col))
    return blocked


def load_csv(file_like) -> pd.DataFrame:
    """Read and validate a candidates CSV. Raises ValidationError with a clear message."""
    if hasattr(file_like, "seek"):
        file_like.seek(0)
    try:
        df = pd.read_csv(file_like)
    except pd.errors.EmptyDataError:
        raise ValidationError("The file is empty. Upload a CSV with a header row and candidate rows.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise ValidationError("This file could not be read as a CSV. Please upload a valid .csv file.")
    return validate_dataframe(df)


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValidationError("The file has no candidate rows. Add at least one candidate.")

    blocked = find_blocked_columns(df.columns)
    if blocked:
        raise ValidationError(
            "File refused: it contains personal-attribute columns "
            f"({', '.join(blocked)}). Remove names, gender, age, photos and other personal "
            "data before uploading - scoring must use skills, experience, projects and "
            "certifications only."
        )

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    ignored = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    out = df[REQUIRED_COLUMNS].copy()
    out.attrs["ignored_columns"] = ignored

    out["candidate_id"] = out["candidate_id"].astype(str).str.strip()
    if (out["candidate_id"] == "").any() or out["candidate_id"].eq("nan").any():
        raise ValidationError("Every row needs a candidate_id.")
    dupes = out.loc[out["candidate_id"].duplicated(), "candidate_id"].unique().tolist()
    if dupes:
        raise ValidationError(f"candidate_id must be unique. Duplicates: {', '.join(dupes[:5])}.")

    out["experience_years"] = pd.to_numeric(out["experience_years"], errors="coerce")
    bad = out[out["experience_years"].isna() | (out["experience_years"] < 0)]
    if not bad.empty:
        raise ValidationError(
            "experience_years must be a non-negative number. "
            f"Check candidate(s): {', '.join(bad['candidate_id'].head(5))}."
        )

    for col in TEXT_COLUMNS:
        out[col] = out[col].fillna("").astype(str).str.strip()
    out.attrs["ignored_columns"] = ignored
    return out.reset_index(drop=True)


def check_jd(jd: str) -> str:
    jd = (jd or "").strip()
    if len(jd) < MIN_JD_CHARS:
        raise ValidationError("Please paste a fuller job description (at least a couple of sentences).")
    return jd[:MAX_JD_CHARS]


# --------------------------------------------------------------------------- #
# pandas-side logic: hard filters, coverage, ranking
# --------------------------------------------------------------------------- #
def degree_level(text: str) -> int:
    """Map a degree string to 0 unknown, 1 diploma, 2 bachelor, 3 master, 4 PhD."""
    toks = set(re.findall(r"[a-z]+", str(text).lower().replace(".", "")))
    if toks & {"phd", "doctorate", "doctor"}:
        return 4
    if toks & {"master", "masters", "mtech", "msc", "mca", "mba", "ms", "mcom", "ma", "me"}:
        return 3
    if toks & {"bachelor", "bachelors", "btech", "be", "bsc", "bca", "bcom", "ba", "bs", "bba"}:
        return 2
    if toks & {"diploma", "polytechnic"}:
        return 1
    return 0


def apply_hard_filters(df: pd.DataFrame, min_experience: float, min_degree_level: int):
    out = df.copy()
    out["degree_level"] = out["degree"].map(degree_level)
    exp_ok = out["experience_years"] >= min_experience
    deg_ok = out["degree_level"] >= min_degree_level
    stats = {
        "total": int(len(out)),
        "passed": int((exp_ok & deg_ok).sum()),
        "failed_experience": int((~exp_ok).sum()),
        "failed_degree": int((~deg_ok).sum()),
    }
    return out[exp_ok & deg_ok].copy(), stats


def norm_skill(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def split_skills(text) -> list[str]:
    return [s.strip() for s in str(text).split(";") if s.strip()]


def add_coverage(df: pd.DataFrame, must_have: list[str]) -> pd.DataFrame:
    """Exact-match must-have coverage, computed in pandas (used for pre-ranking and tie-breaks)."""
    out = df.copy()
    must = [norm_skill(m) for m in must_have]
    sets = out["skills"].map(lambda t: {norm_skill(s) for s in split_skills(t)})
    out["must_have_hits"] = sets.map(lambda s: sum(m in s for m in must))
    out["must_have_coverage"] = (out["must_have_hits"] / max(len(must), 1)).round(2)
    return out


def rank_results(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic ranking: score, then keyword coverage, then experience, then id."""
    out = df.sort_values(
        ["score", "must_have_coverage", "experience_years", "candidate_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def find_identical_profile_groups(df: pd.DataFrame) -> list[dict]:
    """Groups of candidates with identical skills/experience/projects/certs and whether scores agree."""
    keys = df.apply(
        lambda r: str((
            float(r["experience_years"]),
            tuple(sorted(norm_skill(s) for s in split_skills(r["skills"]))),
            norm_skill(r["projects"]),
            norm_skill(r["certifications"]),
        )),
        axis=1,
    )
    groups = []
    for _, idx in df.groupby(keys).groups.items():
        if len(idx) > 1:
            sub = df.loc[idx]
            groups.append({
                "ids": sub["candidate_id"].tolist(),
                "scores": sub["score"].tolist(),
                "consistent": bool(sub["score"].nunique() == 1),
            })
    return groups


# --------------------------------------------------------------------------- #
# Prompts & Groq calls
# --------------------------------------------------------------------------- #
def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def render(template: str, **values) -> str:
    for key, val in values.items():
        template = template.replace("{{" + key + "}}", str(val))
    return template


def _parse_json(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not match:
            raise ValueError("no JSON object found")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    return data


def _call_json(client, model: str, prompt: str, max_tokens: int = 2000, retries: int = 3) -> dict:
    import groq

    last = "unknown error"
    # gpt-oss models reason before answering; keep it short so the JSON is not cut off
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    json_mode = True
    for attempt in range(retries):
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                seed=SEED,
                max_tokens=max_tokens,
                **extra,
            )
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = client.chat.completions.create(**kwargs)
            return _parse_json(resp.choices[0].message.content or "")
        except groq.AuthenticationError as e:
            raise AIError("Groq rejected the API key. Check GROQ_API_KEY in your secrets.", fatal=True) from e
        except groq.RateLimitError as e:
            # Retrying immediately usually consumes time without clearing provider quotas.
            raise AIError(
                "Groq rate limit reached. Wait for the quota window to reset, or use the "
                "built-in local scoring fallback. Check Groq Console for your RPM/TPM limits.",
                fatal=True, fallback_allowed=True
            ) from e
        except groq.APIConnectionError:  # includes timeouts
            last = "could not reach the Groq API"
            time.sleep(2 * (attempt + 1))
        except groq.BadRequestError as e:
            body = e.body if isinstance(e.body, dict) else {}
            err = body.get("error", body)
            err = err if isinstance(err, dict) else {}
            failed = err.get("failed_generation")
            if isinstance(failed, str):  # Groq returns the rejected text: try to salvage it
                try:
                    return _parse_json(failed)
                except ValueError:
                    pass
            json_mode = False  # retry without strict JSON mode; _parse_json extracts the object
            last = f"the model produced invalid JSON ({str(err.get('message', e))[:150]})"
        except groq.APIStatusError as e:
            if e.status_code < 500:
                raise AIError(
                    f"Groq API error {e.status_code} for model '{model}'. Check the model name (GROQ_MODEL) "
                    "and your quota."
                ) from e
            last = f"Groq server error {e.status_code}"
            time.sleep(2 * (attempt + 1))
        except ValueError:
            last = "the AI returned invalid JSON"
    raise AIError(f"AI call failed after {retries} attempts: {last}.")


def _clean_list(values, limit: int = 12) -> list[str]:
    if not isinstance(values, list):
        return []
    seen, out = set(), []
    for v in values:
        if not isinstance(v, str):
            continue
        s = re.sub(r"\s+", " ", v).strip()
        k = norm_skill(s)
        if s and k not in seen:
            seen.add(k)
            out.append(s)
    return out[:limit]


def extract_jd_skills(client, model: str, jd: str) -> dict:
    prompt = render(load_prompt("jd_extract"), jd=jd)
    data = _call_json(client, model, prompt)
    if "must_have" not in data and "nice_to_have" not in data:
        raise AIError("The AI response did not contain skill lists. Please try again.")
    must = _clean_list(data.get("must_have"))
    must_keys = {norm_skill(m) for m in must}
    nice = [s for s in _clean_list(data.get("nice_to_have")) if norm_skill(s) not in must_keys]
    return {"must_have": must, "nice_to_have": nice}


def build_profile(row) -> str:
    """Only skills, experience, projects and certifications go to the model (no id, no degree)."""
    return (
        f"Experience: {float(row['experience_years']):g} years\n"
        f"Skills: {row['skills']}\n"
        f"Projects: {str(row['projects'])[:400]}\n"
        f"Certifications: {row['certifications']}"
    )


def score_candidate(client, model: str, jd_skills: dict, row, prompt_version: str = "v1") -> dict:
    prompt = render(
        load_prompt(f"score_{prompt_version}"),
        jd_skills=json.dumps(jd_skills),
        profile=build_profile(row),
    )
    data = _call_json(client, model, prompt)
    try:
        score = int(round(float(data["score"])))
    except (KeyError, TypeError, ValueError):
        raise AIError("The AI returned no valid score for this candidate.")
    if not 0 <= score <= 100:
        raise AIError(f"The AI returned an out-of-range score ({score}).")

    all_skills = jd_skills["must_have"] + jd_skills["nice_to_have"]
    allowed = {norm_skill(s): s for s in all_skills}
    claimed = data.get("matched_skills", [])
    matched: list[str] = []
    for s in claimed if isinstance(claimed, list) else []:
        canon = allowed.get(norm_skill(s))  # drops skills the AI invented
        if canon and canon not in matched:
            matched.append(canon)
    missing = [s for s in all_skills if s not in matched]  # derived in code, not by the LLM
    return {"score": score, "matched_skills": matched, "missing_skills": missing}


def justify_candidate(client, model: str, row, result: dict) -> str:
    prompt = render(
        load_prompt("justify"),
        score=result["score"],
        experience_years=f"{float(row['experience_years']):g}",
        matched="; ".join(result["matched_skills"]) or "none",
        missing="; ".join(result["missing_skills"]) or "none",
        projects=str(row["projects"])[:400],
        certifications=row["certifications"],
    )
    data = _call_json(client, model, prompt)
    l1, l2 = str(data.get("line1", "")).strip(), str(data.get("line2", "")).strip()
    if not l1 or not l2:
        raise AIError("The AI did not return a 2-line justification.")
    return f"{l1}\n{l2}"


def local_score_candidate(jd_skills: dict, row) -> dict:
    """Transparent offline fallback using the v2 rubric; no external API call."""
    must = jd_skills.get("must_have", [])
    nice = jd_skills.get("nice_to_have", [])
    skills_text = norm_skill(str(row.get("skills", "")))
    projects_text = norm_skill(str(row.get("projects", "")))
    certs_text = norm_skill(str(row.get("certifications", "")))

    def contains_skill(text: str, skill: str) -> bool:
        # Match whole phrases, avoiding accidental matches such as "R" in "Java".
        return bool(skill and re.search(r"(?<![a-z0-9])" + re.escape(norm_skill(skill))
                                        + r"(?![a-z0-9])", text))

    all_skills = must + nice
    matched = [s for s in all_skills
               if contains_skill(skills_text + " " + projects_text + " " + certs_text, s)]
    must_hits = sum(contains_skill(skills_text + " " + projects_text + " " + certs_text, s)
                    for s in must)
    nice_hits = sum(contains_skill(skills_text + " " + projects_text + " " + certs_text, s)
                    for s in nice)
    must_points = 55 * must_hits / len(must) if must else 0
    nice_points = 15 * nice_hits / len(nice) if nice else 0
    projects = [s for s in all_skills if contains_skill(projects_text, s)]
    certs = [s for s in all_skills if contains_skill(certs_text, s)]
    experience = max(0.0, float(row.get("experience_years", 0) or 0))
    project_points = 15 * len(projects) / len(all_skills) if all_skills else 0
    experience_points = 10 * min(experience / 3.0, 1.0)
    certification_points = 5 if certs else 0
    score = int(round(min(100, must_points + nice_points + project_points
                          + experience_points + certification_points)))
    return {
        "score": score,
        "matched_skills": matched,
        "missing_skills": [s for s in must + nice if s not in matched],
    }


def stability_check(client, model, jd_skills, row, prompt_version="v1", runs: int = 2) -> dict:
    scores = pd.Series(
        [score_candidate(client, model, jd_skills, row, prompt_version)["score"] for _ in range(runs)]
    )
    return {"scores": scores.tolist(), "spread": int(scores.max() - scores.min())}
