import os
import sqlite3
import json
from datetime import datetime, timezone
from contextlib import contextmanager

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
import joblib
import numpy as np
import secrets

# ─────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────
bundle = joblib.load("pcos_model.joblib")
model = bundle["model"]
FEATURES = bundle["features"]
THRESHOLD = bundle["threshold"]

DB_PATH = "responses.db"

app = FastAPI(
    title="PCOSense Sanjivani",
    description="An AI-Powered Digital Screening Framework for Early PCOS Risk Detection in Adolescents",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────
# Database — Postgres (permanent) when DATABASE_URL is set,
# otherwise falls back to a local SQLite file for quick local testing.
#
# Render's free-tier disk does NOT persist SQLite across restarts —
# that's why responses were disappearing. Set DATABASE_URL to a free
# Supabase Postgres connection string (see README) to store responses
# permanently. Everything below auto-detects which one to use.
# ─────────────────────────────────────────────────────────────────

DATABASE_URL = os.environ.get("DATABASE_URL")
USE_POSTGRES = bool(DATABASE_URL)

if USE_POSTGRES:
    import psycopg2
    import psycopg2.extras


@contextmanager
def get_db():
    if USE_POSTGRES:
        conn = psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    else:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_db() as conn:
        cur = conn.cursor() if USE_POSTGRES else conn
        id_col = "id SERIAL PRIMARY KEY" if USE_POSTGRES else "id INTEGER PRIMARY KEY AUTOINCREMENT"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS responses (
                {id_col},
                timestamp TEXT NOT NULL,
                name TEXT,
                language TEXT,
                age INTEGER,
                years_since_menarche INTEGER,
                bmi REAL,
                acne INTEGER,
                irregular_periods INTEGER,
                facial_hair_growth INTEGER,
                weight_gain INTEGER,
                bloating INTEGER,
                hair_thinning INTEGER,
                fatigue INTEGER,
                family_history INTEGER,
                blood_glucose_flag INTEGER,
                consent_given INTEGER,
                screening_code TEXT,
                probability REAL,
                band TEXT
            )
        """)

init_db()

# ─────────────────────────────────────────────────────────────────
# Static copy (English + Marathi) — used by /disclaimer and /pcos-info
# The frontend also keeps its own copies for the question flow;
# these two endpoints are the "server-confirmed" source of truth.
# ─────────────────────────────────────────────────────────────────

TEXT = {
    "en": {
        "disclaimer": (
            "This tool looks at common symptoms to help you understand your body "
            "better — it does not diagnose PCOS or any medical condition. Many of "
            "these symptoms (like irregular periods) are completely normal for "
            "teenagers, especially in the first couple of years after your first "
            "period. Only a doctor can tell you what's really going on, using "
            "proper tests."
        ),
        "pcos_info": (
            "PCOS (Polycystic Ovary Syndrome) is a common hormonal condition. It "
            "can cause irregular periods, acne, extra hair growth, and weight "
            "changes. It affects many teenagers and adults, and it's very "
            "manageable once identified — a doctor can confirm it with simple "
            "tests. Having some of these symptoms doesn't mean you have PCOS; "
            "lots of things can cause them."
        ),
        "low_indicators": (
            "Your responses don't show many common signs linked to PCOS right "
            "now. If anything changes or you're worried, it's always okay to "
            "talk to a doctor or trusted adult."
        ),
        "some_indicators": (
            "A few of your responses overlap with symptoms sometimes seen in "
            "PCOS. This is common and doesn't mean you have it — many things can "
            "cause these symptoms. It would be a good idea to mention this to a "
            "parent/guardian and a doctor, just so they can check properly."
        ),
    },
    "mr": {
        "disclaimer": (
            "हे साधन तुमच्या शरीराबद्दल अधिक समजून घेण्यासाठी सामान्य लक्षणांकडे पाहते — "
            "हे PCOS किंवा कोणत्याही वैद्यकीय स्थितीचे निदान करत नाही. यातील अनेक लक्षणे "
            "(जसे की अनियमित मासिक पाळी) किशोरवयीन मुलींसाठी पूर्णपणे सामान्य असू शकतात, "
            "विशेषतः पहिल्या मासिक पाळीनंतरच्या पहिल्या एक-दोन वर्षांत. योग्य तपासण्या करून "
            "फक्त डॉक्टरच खरी परिस्थिती सांगू शकतात."
        ),
        "pcos_info": (
            "PCOS (पॉलिसिस्टिक ओव्हरी सिंड्रोम) ही एक सामान्य हार्मोनल स्थिती आहे. यामुळे "
            "अनियमित मासिक पाळी, मुरुम, जास्त केस वाढणे आणि वजनातील बदल होऊ शकतात. ही "
            "स्थिती अनेक किशोरवयीन मुली आणि प्रौढांमध्ये आढळते आणि ओळखल्यानंतर ती सहज "
            "व्यवस्थापित करता येते — डॉक्टर साध्या तपासण्यांद्वारे याची खात्री करू शकतात. "
            "यातील काही लक्षणे असणे म्हणजे PCOS असणे असे नाही; इतर अनेक कारणांमुळेही ही "
            "लक्षणे दिसू शकतात."
        ),
        "low_indicators": (
            "तुमच्या उत्तरांमध्ये सध्या PCOS शी संबंधित फारशी सामान्य लक्षणे दिसत नाहीत. "
            "काही बदलल्यास किंवा काळजी वाटल्यास डॉक्टर किंवा विश्वासू मोठ्या व्यक्तीशी "
            "बोलणे केव्हाही योग्य आहे."
        ),
        "some_indicators": (
            "तुमच्या काही उत्तरांमध्ये PCOS मध्ये कधीकधी दिसणाऱ्या लक्षणांशी साम्य आहे. "
            "हे सामान्य आहे आणि याचा अर्थ तुम्हाला PCOS आहे असे नाही — या लक्षणांची अनेक "
            "कारणे असू शकतात. हे पालक/पालक आणि डॉक्टरांना सांगणे चांगली कल्पना ठरेल, "
            "जेणेकरून ते व्यवस्थित तपासणी करू शकतील."
        ),
    },
}


@app.get("/disclaimer")
def get_disclaimer(lang: str = "en"):
    lang = lang if lang in TEXT else "en"
    return {"disclaimer": TEXT[lang]["disclaimer"]}


@app.get("/pcos-info")
def get_pcos_info(lang: str = "en"):
    lang = lang if lang in TEXT else "en"
    return {"info": TEXT[lang]["pcos_info"]}


# ─────────────────────────────────────────────────────────────────
# /screen — scoring endpoint (now with 2 extra questions + storage)
# ─────────────────────────────────────────────────────────────────

class ScreeningInput(BaseModel):
    name: str = "Friend"
    language: str = "en"
    age: int
    years_since_menarche: int
    bmi: float
    acne: bool
    irregular_periods: bool
    facial_hair_growth: bool
    weight_gain: bool
    bloating: bool
    hair_thinning: bool
    fatigue: bool
    family_history: bool = False
    blood_glucose_flag: bool = False
    consent: bool = True
    screening_code: str | None = None


def explain(data: ScreeningInput, irregular_counts: bool) -> str:
    reasons = []
    if irregular_counts:
        reasons.append("irregular periods")
    if data.facial_hair_growth:
        reasons.append("increased facial hair")
    if data.hair_thinning:
        reasons.append("hair thinning")
    if data.weight_gain:
        reasons.append("weight changes")
    if data.acne:
        reasons.append("acne")
    if data.bloating:
        reasons.append("bloating")
    if data.fatigue:
        reasons.append("fatigue")
    if data.family_history:
        reasons.append("family history of PCOS")
    if data.blood_glucose_flag:
        reasons.append("blood sugar concerns mentioned by a doctor")
    return ", ".join(reasons) if reasons else "no strongly weighted symptoms"


@app.post("/screen")
def screen(data: ScreeningInput):
    irregular_counts = data.irregular_periods and data.years_since_menarche >= 2

    X = np.array([[
        data.age,
        data.years_since_menarche,
        data.bmi,
        int(data.acne),
        int(irregular_counts),
        int(data.facial_hair_growth),
        int(data.weight_gain),
        int(data.bloating),
        int(data.hair_thinning),
        int(data.fatigue),
    ]])

    prob = float(model.predict_proba(X)[0][1])

    # ── Documented heuristic layer ──────────────────────────────
    # family_history and blood_glucose_flag are NOT in the original
    # training data (no labeled rows exist for them), so they are
    # not part of the trained model itself. Instead we apply a small,
    # clinically-justified adjustment on top of the model's own
    # probability: both family history of PCOS and clinician-flagged
    # blood sugar concerns are well-established real-world risk
    # correlates. This is a transparent rule, not a learned weight —
    # say so explicitly if asked in a defense/viva.
    if data.family_history:
        prob = min(prob + 0.05, 0.97)
    if data.blood_glucose_flag:
        prob = min(prob + 0.05, 0.97)

    lang = data.language if data.language in TEXT else "en"
    band = "some_indicators" if prob >= THRESHOLD else "low_indicators"
    message = TEXT[lang][band]

    # personalize with name
    if data.name and data.name.strip() and data.name.strip().lower() != "friend":
        message = f"{data.name.strip()}, " + message[0].lower() + message[1:]

    # ── Tracking code: reuse if the user supplied one, else generate ──
    import random, string
    code = (data.screening_code or "").strip().upper()
    if not code:
        code = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))

    # ── Store in DB (never expose raw probability to the client) ──
    ph = "%s" if USE_POSTGRES else "?"
    insert_sql = f"""
        INSERT INTO responses (
            timestamp, name, language, age, years_since_menarche, bmi,
            acne, irregular_periods, facial_hair_growth, weight_gain,
            bloating, hair_thinning, fatigue, family_history,
            blood_glucose_flag, consent_given, screening_code, probability, band
        ) VALUES ({",".join([ph] * 19)})
    """
    insert_values = (
        datetime.now(timezone.utc).isoformat(),
        data.name.strip() if data.name else "",
        lang, data.age, data.years_since_menarche, data.bmi,
        int(data.acne), int(data.irregular_periods), int(data.facial_hair_growth),
        int(data.weight_gain), int(data.bloating), int(data.hair_thinning),
        int(data.fatigue), int(data.family_history), int(data.blood_glucose_flag),
        int(data.consent), code, round(prob, 4), band,
    )
    with get_db() as conn:
        if USE_POSTGRES:
            cur = conn.cursor()
            cur.execute(insert_sql, insert_values)
        else:
            conn.execute(insert_sql, insert_values)

    return {
        "band": band,
        "message": message,
        "why": explain(data, irregular_counts),
        "screening_code": code,
    }


# ─────────────────────────────────────────────────────────────────
# /trend — lets a returning user see their past screenings
# ─────────────────────────────────────────────────────────────────

@app.get("/trend/{code}")
def get_trend(code: str):
    code = code.strip().upper()
    ph = "%s" if USE_POSTGRES else "?"
    query = (f"SELECT timestamp, band, name, acne, irregular_periods, facial_hair_growth, weight_gain, "
             f"bloating, hair_thinning, fatigue, family_history, blood_glucose_flag "
             f"FROM responses WHERE screening_code = {ph} ORDER BY timestamp ASC")
    with get_db() as conn:
        if USE_POSTGRES:
            cur = conn.cursor()
            cur.execute(query, (code,))
            rows = cur.fetchall()
        else:
            rows = conn.execute(query, (code,)).fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail="No screenings found for this code.")

    history = [{"date": r["timestamp"][:10], "band": r["band"]} for r in rows]
    keys = ["acne", "irregular_periods", "facial_hair_growth", "weight_gain", "bloating",
            "hair_thinning", "fatigue", "family_history", "blood_glucose_flag"]
    last = rows[-1]
    last_answers = {k: (None if last[k] is None else bool(last[k])) for k in keys}
    return {"name": last["name"], "count": len(history), "history": history, "last_answers": last_answers}


# ─────────────────────────────────────────────────────────────────
# /admin — password-protected view of stored responses

# ─────────────────────────────────────────────────────────────────

security = HTTPBasic()
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("ADMIN_PASS", "changeme")


def check_admin(credentials: HTTPBasicCredentials = Depends(security)):
    correct_user = secrets.compare_digest(credentials.username, ADMIN_USER)
    correct_pass = secrets.compare_digest(credentials.password, ADMIN_PASS)
    if not (correct_user and correct_pass):
        raise HTTPException(status_code=401, detail="Invalid credentials", headers={"WWW-Authenticate": "Basic"})
    return True


@app.get("/admin", response_class=HTMLResponse)
def admin_view(_: bool = Depends(check_admin)):
    with get_db() as conn:
        if USE_POSTGRES:
            cur = conn.cursor()
            cur.execute("SELECT * FROM responses ORDER BY id DESC")
            rows = cur.fetchall()
        else:
            rows = conn.execute("SELECT * FROM responses ORDER BY id DESC").fetchall()

    table_rows = ""
    for r in rows:
        table_rows += f"""
        <tr>
            <td>{r['id']}</td>
            <td>{r['timestamp'][:19].replace('T',' ')}</td>
            <td>{r['name']}</td>
            <td>{r['language']}</td>
            <td>{r['age']}</td>
            <td>{r['years_since_menarche']}</td>
            <td>{r['bmi']}</td>
            <td>{'Y' if r['acne'] else '-'}</td>
            <td>{'Y' if r['irregular_periods'] else '-'}</td>
            <td>{'Y' if r['facial_hair_growth'] else '-'}</td>
            <td>{'Y' if r['weight_gain'] else '-'}</td>
            <td>{'Y' if r['bloating'] else '-'}</td>
            <td>{'Y' if r['hair_thinning'] else '-'}</td>
            <td>{'Y' if r['fatigue'] else '-'}</td>
            <td>{'Y' if r['family_history'] else '-'}</td>
            <td>{'Y' if r['blood_glucose_flag'] else '-'}</td>
            <td>{'✓' if r['consent_given'] else '✗'}</td>
            <td>{r['screening_code'] if r['screening_code'] else '-'}</td>
            <td>{r['probability']}</td>
            <td><strong>{r['band']}</strong></td>
        </tr>"""

    html = f"""
    <html>
    <head>
        <title>PCOS Screener — Admin</title>
        <style>
            body {{ font-family: -apple-system, sans-serif; background:#f5f3ff; margin:0; padding:24px; }}
            h1 {{ color:#4C1D95; }}
            table {{ border-collapse: collapse; width:100%; background:white; border-radius:8px; overflow:hidden; box-shadow:0 2px 10px rgba(0,0,0,.06); }}
            th, td {{ padding:8px 10px; text-align:left; font-size:12.5px; border-bottom:1px solid #eee; }}
            th {{ background:#6D28D9; color:white; position:sticky; top:0; }}
            tr:hover {{ background:#f8f7ff; }}
            .count {{ color:#6b6480; margin-bottom:12px; }}
        </style>
    </head>
    <body>
        <h1>PCOS Screener — Response Log</h1>
        <p><a href="/admin/analytics">📊 Open analytics dashboard</a></p>
        <p class="count">{len(rows)} responses stored</p>
        <table>
            <tr>
                <th>ID</th><th>Timestamp (UTC)</th><th>Name</th><th>Lang</th><th>Age</th>
                <th>Yrs since menarche</th><th>BMI</th><th>Acne</th><th>Irregular periods</th>
                <th>Facial hair</th><th>Weight gain</th><th>Bloating</th><th>Hair thinning</th>
                <th>Fatigue</th><th>Family history</th><th>Blood glucose flag</th><th>Consent</th><th>Code</th>
                <th>Probability</th><th>Band</th>
            </tr>
            {table_rows}
        </table>
    </body>
    </html>
    """
    return HTMLResponse(content=html)


# ─────────────────────────────────────────────────────────────────
# /admin/analytics — aggregate-only dashboard (no names, no codes)
# ─────────────────────────────────────────────────────────────────

SYMPTOM_LABELS = [
    ("acne", "Acne"), ("irregular_periods", "Irregular periods"), ("facial_hair_growth", "Facial hair"),
    ("weight_gain", "Weight gain"), ("bloating", "Bloating"), ("hair_thinning", "Hair thinning"),
    ("fatigue", "Fatigue"), ("family_history", "Family history"), ("blood_glucose_flag", "Blood sugar concern"),
]


def _bar_rows(items, total, color="#6D28D9"):
    html = ""
    for label, count in items:
        pct = (count / total * 100) if total else 0
        html += (f'<div class="row"><span class="lbl">{label}</span>'
                 f'<div class="track"><div class="fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
                 f'<span class="val">{count} <small>({pct:.0f}%)</small></span></div>')
    return html or '<p class="muted">No data yet.</p>'


@app.get("/admin/analytics", response_class=HTMLResponse)
def admin_analytics(_: bool = Depends(check_admin)):
    from collections import Counter
    from datetime import timedelta
    with get_db() as conn:
        if USE_POSTGRES:
            cur = conn.cursor()
            cur.execute("SELECT * FROM responses")
            rows = cur.fetchall()
        else:
            rows = conn.execute("SELECT * FROM responses").fetchall()

    total = len(rows)
    codes = Counter(r["screening_code"] for r in rows if r["screening_code"])
    unique_people = len(codes)
    returning = sum(1 for c in codes.values() if c > 1)
    some = sum(1 for r in rows if r["band"] == "some_indicators")
    low = total - some
    lang = Counter(r["language"] for r in rows)

    symptoms = [(label, sum(1 for r in rows if r[key])) for key, label in SYMPTOM_LABELS]
    symptoms.sort(key=lambda x: -x[1])

    buckets = [("10–12", 10, 12), ("13–14", 13, 14), ("15–16", 15, 16), ("17–18", 17, 18), ("19+", 19, 200)]
    ages = [(lbl, sum(1 for r in rows if r["age"] is not None and lo <= r["age"] <= hi)) for lbl, lo, hi in buckets]

    today = datetime.now(timezone.utc).date()
    per_day = Counter((r["timestamp"] or "")[:10] for r in rows)
    days = [today - timedelta(days=i) for i in range(13, -1, -1)]
    daily = [(d.strftime("%d %b"), per_day.get(d.isoformat(), 0)) for d in days]
    max_daily = max([c for _, c in daily] + [1])
    spark = "".join(
        f'<div class="col"><div class="colbar" style="height:{c / max_daily * 100:.0f}%"></div>'
        f'<span class="cnt">{c}</span><span class="day">{d[:2]}</span></div>' for d, c in daily)

    def stat(num, label):
        return f'<div class="stat"><div class="num">{num}</div><div class="slabel">{label}</div></div>'

    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PCOSense — Analytics</title>
<style>
 body{{font-family:-apple-system,Segoe UI,sans-serif;background:#f5f3ff;margin:0;padding:24px;color:#2b2850}}
 h1{{color:#4C1D95;margin:0 0 4px}} .sub{{color:#6b6480;margin:0 0 20px}}
 a{{color:#6D28D9;font-weight:600}}
 .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:18px}}
 .stat{{background:#fff;border-radius:14px;padding:16px;box-shadow:0 2px 10px rgba(0,0,0,.06)}}
 .num{{font-size:32px;font-weight:700;color:#6D28D9}} .slabel{{color:#6b6480;font-size:13px}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
 .card{{background:#fff;border-radius:14px;padding:18px;box-shadow:0 2px 10px rgba(0,0,0,.06)}}
 .card h2{{font-size:16px;margin:0 0 12px;color:#4C1D95}}
 .row{{display:flex;align-items:center;gap:10px;margin:8px 0;font-size:13px}}
 .lbl{{width:130px;flex:none}} .track{{flex:1;background:#eee8ff;border-radius:8px;height:12px;overflow:hidden}}
 .fill{{height:100%;border-radius:8px}} .val{{width:80px;text-align:right;flex:none}} small{{color:#6b6480}}
 .spark{{display:flex;align-items:flex-end;gap:6px;height:150px}}
 .col{{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%}}
 .colbar{{width:100%;background:#E0489B;border-radius:6px 6px 0 0;min-height:2px}}
 .cnt{{font-size:11px;margin-top:3px}} .day{{font-size:10px;color:#6b6480}}
 .muted{{color:#6b6480}} .note{{margin-top:18px;font-size:12px;color:#6b6480}}
</style></head><body>
<h1>PCOSense Sanjivani — Analytics</h1>
<p class="sub">Aggregate numbers only. No names or tracking codes are shown here. · <a href="/admin">Full response log</a></p>
<div class="stats">
 {stat(total, "Screenings")}{stat(unique_people, "Tracked people")}{stat(returning, "Returning users")}
 {stat(f"{(some / total * 100) if total else 0:.0f}%", "Some indicators")}
</div>
<div class="grid">
 <div class="card"><h2>Result bands</h2>{_bar_rows([("Low indicators", low), ("Some indicators", some)], total)}</div>
 <div class="card"><h2>Language</h2>{_bar_rows([("English", lang.get("en", 0)), ("Marathi", lang.get("mr", 0))], total, "#E0489B")}</div>
 <div class="card"><h2>Age groups</h2>{_bar_rows(ages, total)}</div>
 <div class="card"><h2>Most reported symptoms</h2>{_bar_rows(symptoms, total, "#2E9E6B")}</div>
 <div class="card" style="grid-column:1/-1"><h2>Screenings per day (last 14 days)</h2><div class="spark">{spark}</div></div>
</div>
<p class="note">Awareness tool data, self-reported. Not a medical statistic.</p>
</body></html>"""
    return HTMLResponse(content=html)
