import os
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
st.set_page_config(page_title="AI Course Recommender", page_icon="📚", layout="wide")

REQUIRED = ["course_id", "title", "provider", "level", "hours", "skills_taught", "prerequisite_id"]
LEVELS = ["Beginner", "Intermediate", "Advanced"]

def get_secret(name, default=None):
    try:
        value = st.secrets.get(name, default)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name, default)

def clean_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)

def call_groq(prompt):
    api_key = get_secret("env.GROQ_API_KEY", "your_api_key_here")
    model = get_secret("GROQ_MODEL", "openai/gpt-oss-120b")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Add it to .env or Streamlit Secrets.")
    if not model:
        raise ValueError("Missing GROQ_MODEL. Set a currently supported Groq model name.")
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a careful course-planning assistant. Return valid JSON only. Never invent course IDs."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )
    return clean_json(response.choices[0].message.content)

def validate_catalogue(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    if df.empty:
        raise ValueError("The CSV has no course rows.")
    df = df[REQUIRED].copy()
    for c in ["course_id", "title", "provider", "level", "skills_taught", "prerequisite_id"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    if (df["course_id"] == "").any() or df["course_id"].duplicated().any():
        raise ValueError("Course IDs must be non-empty and unique.")
    if df["hours"].isna().any() or (df["hours"] <= 0).any():
        raise ValueError("Every course must have a positive numeric hours value.")
    if not set(df["level"]).issubset(set(LEVELS)):
        raise ValueError("Level must be Beginner, Intermediate, or Advanced.")
    ids = set(df["course_id"])
    unknown = sorted({p for p in df["prerequisite_id"] if p and p not in ids})
    if unknown:
        raise ValueError("Unknown prerequisite course IDs: " + ", ".join(unknown))
    if has_cycle(df):
        raise ValueError("Circular prerequisite detected. Fix the CSV before continuing.")
    return df

def has_cycle(df):
    graph = dict(zip(df["course_id"], df["prerequisite_id"]))
    done, active = set(), set()
    def visit(cid):
        if cid in active:
            return True
        if cid in done:
            return False
        active.add(cid)
        prereq = graph.get(cid, "")
        if prereq and visit(prereq):
            return True
        active.remove(cid)
        done.add(cid)
        return False
    return any(visit(cid) for cid in graph if cid not in done)

def add_prerequisite_ancestors(df, candidate_ids):
    lookup = df.set_index("course_id")["prerequisite_id"].to_dict()
    result = set(candidate_ids)
    for cid in list(candidate_ids):
        p = lookup.get(cid, "")
        while p and p not in result:
            result.add(p)
            p = lookup.get(p, "")
    return result

def parse_skills(value):
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [x.strip() for x in str(value or "").split(";") if x.strip()]

def filter_catalogue(df, level, skills):
    max_level = LEVELS.index(level)
    eligible = df[df["level"].map(lambda x: LEVELS.index(x) <= max_level)].copy()
    if not skills:
        return eligible
    # Broad keyword matching; include all prerequisites of matching courses.
    pattern = "|".join(re.escape(s) for s in skills)
    matched = eligible[
        eligible["skills_taught"].str.contains(pattern, case=False, regex=True, na=False)
        | eligible["title"].str.contains(pattern, case=False, regex=True, na=False)
    ]
    ids = add_prerequisite_ancestors(df, set(matched["course_id"]))
    # Keep prerequisites even if their level is above the learner's selected level;
    # the catalogue's prerequisite chain takes precedence.
    return df[df["course_id"].isin(ids)].copy()

def validate_path(ids, df, available_hours):
    if not isinstance(ids, list) or not ids:
        return False, "The AI returned an empty course list."
    if len(ids) != len(set(ids)):
        return False, "The AI returned duplicate course IDs."
    lookup = df.set_index("course_id")
    if any(cid not in lookup.index for cid in ids):
        return False, "The AI returned a course ID not present in the catalogue."
    seen = set()
    for cid in ids:
        prereq = lookup.loc[cid, "prerequisite_id"]
        if prereq and prereq not in seen:
            return False, f"{cid} appears before its prerequisite {prereq}, or the prerequisite is missing."
        seen.add(cid)
    total = float(lookup.loc[ids, "hours"].sum())
    if total > available_hours:
        return False, f"Recommended courses need {total:g} hours, but only {available_hours:g} hours are available."
    return True, lookup.loc[ids].reset_index()

def make_schedule(courses, weekly_hours):
    schedule, week, remaining = [], 1, float(weekly_hours)
    for _, course in courses.iterrows():
        left = float(course["hours"])
        while left > 0:
            if remaining <= 0:
                week += 1
                remaining = float(weekly_hours)
            allocated = min(left, remaining)
            schedule.append({"Week": week, "Course": course["title"], "Hours": allocated})
            left -= allocated
            remaining -= allocated
    return pd.DataFrame(schedule)

def extract_learner(goal, level, weekly_hours, months):
    prompt = f"""Extract the learning request. Use the supplied level and time values exactly.
Goal: {goal}
Current level: {level}
Weekly hours: {weekly_hours}
Duration months: {months}
Return JSON only with keys: goal (string), current_level (string), weekly_hours (number),
duration_months (number), required_skills (array of concise strings).
Infer relevant skills from the goal, but do not invent learner details."""
    data = call_groq(prompt)
    if not isinstance(data, dict):
        raise ValueError("Learner extraction did not return a JSON object.")
    data.update({"goal": goal, "current_level": level,
                 "weekly_hours": int(weekly_hours), "duration_months": int(months)})
    data["required_skills"] = parse_skills(data.get("required_skills", []))
    return data

def recommend(learner, catalogue, available_hours, previous_error=""):
    records = catalogue[REQUIRED].to_dict(orient="records")
    prompt = f"""Create a course path for this learner.
Learner: {json.dumps(learner)}
Available total hours: {available_hours}
Available catalogue rows: {json.dumps(records)}
Rules:
- Use only course_id values in the supplied catalogue.
- Include prerequisites for every selected course.
- Put every prerequisite before the course that depends on it.
- Do not repeat IDs.
- Total course hours must not exceed available total hours.
- Choose a coherent path relevant to the goal.
Previous validation feedback: {previous_error}
Return JSON only: {{"course_ids":["ID1","ID2"]}}"""
    data = call_groq(prompt)
    if not isinstance(data, dict):
        raise ValueError("Recommendation response was not a JSON object.")
    return data.get("course_ids", [])

def explain(learner, courses):
    records = courses[["course_id", "title", "skills_taught"]].to_dict(orient="records")
    prompt = f"""Explain why each listed course supports this goal: {learner['goal']}
Courses: {json.dumps(records)}
Return JSON only as {{"explanations":{{"course_id":"one concise reason"}}}}.
Only explain the supplied courses. Do not claim a job or certificate is guaranteed."""
    data = call_groq(prompt)
    explanations = data.get("explanations", {}) if isinstance(data, dict) else {}
    allowed = set(courses["course_id"])
    return {k: str(v) for k, v in explanations.items() if k in allowed}

st.title("Online Course Recommender")
st.write("Enter your learning goal and get a course plan.")

uploaded = st.file_uploader("Upload course catalogue (CSV)", type=["csv"])
try:
    if uploaded:
        raw = pd.read_csv(uploaded)
    else:
        raw = pd.read_csv(Path(__file__).with_name("course_catalogue.csv"))
    df = validate_catalogue(raw)
    st.write("Courses in catalogue:", len(df))
    with st.expander("View courses"):
        st.dataframe(df)
except Exception as exc:
    st.error(str(exc))
    st.stop()

goal = st.text_input("What do you want to learn?")
level = st.selectbox("Your current level", LEVELS)
months = st.number_input("How many months do you have?", min_value=1, max_value=24, value=3)
weekly_hours = st.number_input("Study hours per week", min_value=1, max_value=80, value=10)

if st.button("Recommend courses"):
    if not goal.strip():
        st.warning("Enter a learning goal first.")
    else:
        available_hours = int(weekly_hours) * int(months) * 4
        try:
            with st.spinner("Getting recommendations..."):
                learner = extract_learner(goal.strip(), level, weekly_hours, months)
                filtered = filter_catalogue(df, level, learner["required_skills"])
                if filtered.empty:
                    st.error("No matching courses. Try another goal.")
                    st.stop()
                error, courses = "", None
                for _ in range(2):
                    ids = recommend(learner, filtered, available_hours, error)
                    valid, result = validate_path(ids, df, available_hours)
                    if valid:
                        courses = result
                        break
                    error = result
                if courses is None:
                    st.error("Could not make a valid course plan: " + error)
                    st.stop()
                explanations = explain(learner, courses)

            st.subheader("Your course plan")
            for i, course in courses.iterrows():
                st.write(f"{i + 1}. **{course['title']}**")
                st.write(f"{course['provider']} | {course['level']} | {course['hours']:g} hours")
                st.write(explanations.get(course["course_id"], "This course matches your goal."))
            total = float(courses["hours"].sum())
            st.write("Total course hours:", total)
            st.write("Available hours:", available_hours)
            st.subheader("Weekly schedule")
            schedule = make_schedule(courses, weekly_hours)
            st.dataframe(schedule)
            st.caption("This is only a suggested learning plan.")
        except Exception as exc:
            st.error("Something went wrong: " + str(exc))
