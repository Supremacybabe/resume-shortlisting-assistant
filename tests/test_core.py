"""Offline unit tests for the Resume Shortlisting Assistant."""
import json
from io import StringIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import core


def sample_df():
    return pd.DataFrame([
        {"candidate_id":"A1","degree":"B.Tech","experience_years":2,
         "skills":"Python; SQL; Pandas","projects":"Built a data dashboard",
         "certifications":"Python Certificate"},
        {"candidate_id":"A2","degree":"M.Sc","experience_years":4,
         "skills":"Python; Machine Learning","projects":"Built a prediction model",
         "certifications":"ML Certificate"},
    ])


@pytest.mark.parametrize("text", ["", "candidate_id,degree\n"])
def test_empty_or_header_only_csv_rejected(text):
    with pytest.raises(core.ValidationError):
        core.load_csv(StringIO(text))


def test_missing_required_column_rejected():
    df = sample_df().drop(columns=["projects"])
    with pytest.raises(core.ValidationError, match="projects"):
        core.validate_dataframe(df)


@pytest.mark.parametrize("column", [
    "name", "full_name", "gender", "age", "date_of_birth", "photo_url",
    "email", "phone_number", "nationality", "religion", "caste",
])
def test_personal_attribute_columns_refused(column):
    df = sample_df()
    df[column] = "synthetic"
    with pytest.raises(core.ValidationError, match="personal-attribute"):
        core.validate_dataframe(df)


def test_duplicate_candidate_ids_rejected():
    df = sample_df()
    df.loc[1, "candidate_id"] = "A1"
    with pytest.raises(core.ValidationError, match="unique"):
        core.validate_dataframe(df)


@pytest.mark.parametrize("bad_value", ["-1", "not-a-number", None])
def test_invalid_experience_rejected(bad_value):
    df = sample_df()
    df["experience_years"] = df["experience_years"].astype(object)
    df.loc[0, "experience_years"] = bad_value
    with pytest.raises(core.ValidationError, match="experience_years"):
        core.validate_dataframe(df)


def test_valid_csv_keeps_only_required_columns_and_reports_extras():
    df = sample_df()
    df["irrelevant_note"] = "not sent to model"
    out = core.validate_dataframe(df)
    assert list(out.columns) == core.REQUIRED_COLUMNS
    assert out.attrs["ignored_columns"] == ["irrelevant_note"]


@pytest.mark.parametrize(("degree","expected"), [
    ("Diploma in ECE",1), ("B.Tech Computer Science",2), ("M.Sc Data Science",3),
    ("PhD Statistics",4), ("unknown",0),
])
def test_degree_levels(degree, expected):
    assert core.degree_level(degree) == expected


def test_hard_filters_are_applied_with_pandas_counts():
    filtered, stats = core.apply_hard_filters(core.validate_dataframe(sample_df()), 3, 2)
    assert filtered["candidate_id"].tolist() == ["A2"]
    assert stats == {"total":2,"passed":1,"failed_experience":1,"failed_degree":0}


def test_hard_filter_empty_result_is_valid_empty_frame():
    filtered, stats = core.apply_hard_filters(core.validate_dataframe(sample_df()), 20, 0)
    assert filtered.empty
    assert stats["passed"] == 0


def test_skill_coverage_computed_deterministically():
    out = core.add_coverage(core.validate_dataframe(sample_df()), ["Python","SQL","Pandas"])
    assert out.loc[0,"must_have_hits"] == 3
    assert out.loc[0,"must_have_coverage"] == 1.0
    assert out.loc[1,"must_have_coverage"] == pytest.approx(1/3, abs=0.01)


def test_ranking_uses_score_then_coverage_then_experience_then_id():
    df = pd.DataFrame([
        {"candidate_id":"B","score":80,"must_have_coverage":0.5,"experience_years":5},
        {"candidate_id":"A","score":80,"must_have_coverage":0.5,"experience_years":5},
        {"candidate_id":"C","score":90,"must_have_coverage":0.1,"experience_years":1},
    ])
    ranked = core.rank_results(df)
    assert ranked["candidate_id"].tolist() == ["C","A","B"]
    assert ranked["rank"].tolist() == [1,2,3]


def test_check_jd_rejects_short_and_truncates_long():
    with pytest.raises(core.ValidationError):
        core.check_jd("too short")
    assert len(core.check_jd("x" * 7000)) == core.MAX_JD_CHARS


def test_json_parser_accepts_plain_and_fenced_objects():
    assert core._parse_json('{"score": 90}')["score"] == 90
    assert core._parse_json('Result: {"score": 75} done')["score"] == 75


def test_json_parser_rejects_non_object():
    with pytest.raises(ValueError):
        core._parse_json('[1,2,3]')


def test_clean_list_deduplicates_and_limits():
    values = ["Python"," python ","SQL",None,2]
    assert core._clean_list(values) == ["Python","SQL"]


def test_jd_skill_extraction_validates_response(monkeypatch):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {
        "must_have":["Python","SQL","python"],"nice_to_have":["SQL","Docker"]
    })
    out = core.extract_jd_skills(object(), "model", "A sufficiently detailed job description.")
    assert out == {"must_have":["Python","SQL"],"nice_to_have":["Docker"]}


def test_jd_skill_extraction_rejects_wrong_schema(monkeypatch):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {"skills":["Python"]})
    with pytest.raises(core.AIError):
        core.extract_jd_skills(object(), "model", "A sufficiently detailed job description.")


def test_scoring_drops_invented_skills_and_derives_missing(monkeypatch):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {
        "score":82,"matched_skills":["Python","Kubernetes","SQL"]
    })
    row = core.validate_dataframe(sample_df()).iloc[0]
    out = core.score_candidate(object(), "model",
        {"must_have":["Python","SQL"],"nice_to_have":["Docker"]}, row)
    assert out["score"] == 82
    assert out["matched_skills"] == ["Python","SQL"]
    assert out["missing_skills"] == ["Docker"]


@pytest.mark.parametrize("score", [-1, 101, "not-a-number"])
def test_scoring_rejects_invalid_scores(monkeypatch, score):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {
        "score":score,"matched_skills":[]
    })
    row = core.validate_dataframe(sample_df()).iloc[0]
    with pytest.raises(core.AIError):
        core.score_candidate(object(), "model", {"must_have":["Python"],"nice_to_have":[]}, row)


def test_justification_requires_two_nonempty_lines(monkeypatch):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {
        "line1":"Relevant Python project evidence.","line2":"SQL experience is not listed."
    })
    row = core.validate_dataframe(sample_df()).iloc[0]
    result = core.justify_candidate(object(), "model", row, {
        "score":80,"matched_skills":["Python"],"missing_skills":["SQL"]
    })
    assert len(result.splitlines()) == 2


def test_justification_rejects_missing_line(monkeypatch):
    monkeypatch.setattr(core, "_call_json", lambda *a, **k: {"line1":"Only one line"})
    row = core.validate_dataframe(sample_df()).iloc[0]
    with pytest.raises(core.AIError):
        core.justify_candidate(object(), "model", row, {
            "score":50,"matched_skills":[],"missing_skills":["Python"]
        })


def test_identical_profile_groups_detect_same_profiles():
    df = pd.DataFrame([
        {"candidate_id":"X","experience_years":2,"skills":"Python; SQL",
         "projects":"same project","certifications":"same cert","score":70},
        {"candidate_id":"Y","experience_years":2,"skills":"SQL; Python",
         "projects":"same project","certifications":"same cert","score":70},
    ])
    groups = core.find_identical_profile_groups(df)
    assert len(groups) == 1
    assert groups[0]["consistent"] is True


def test_identical_profile_groups_flag_score_mismatch():
    df = pd.DataFrame([
        {"candidate_id":"X","experience_years":2,"skills":"Python",
         "projects":"same","certifications":"same","score":70},
        {"candidate_id":"Y","experience_years":2,"skills":"Python",
         "projects":"same","certifications":"same","score":60},
    ])
    assert core.find_identical_profile_groups(df)[0]["consistent"] is False


def test_profile_prompt_payload_excludes_candidate_id_and_degree():
    row = core.validate_dataframe(sample_df()).iloc[0]
    payload = core.build_profile(row)
    assert "A1" not in payload
    assert "B.Tech" not in payload
    assert "Python" in payload and "2 years" in payload


def test_local_score_candidate_uses_only_listed_skills_and_local_rubric():
    row = core.validate_dataframe(sample_df()).iloc[0]
    out = core.local_score_candidate(
        {"must_have":["Python","SQL"],"nice_to_have":["Docker"]}, row
    )
    assert out["matched_skills"] == ["Python","SQL"]
    assert out["missing_skills"] == ["Docker"]
    assert isinstance(out["score"], int)
    assert 0 <= out["score"] <= 100


def test_local_score_candidate_is_deterministic():
    row = core.validate_dataframe(sample_df()).iloc[0]
    skills = {"must_have":["Python","SQL"],"nice_to_have":["Docker"]}
    assert core.local_score_candidate(skills, row) == core.local_score_candidate(skills, row)
