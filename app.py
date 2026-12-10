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

    "hi": {
        "disclaimer": (
            "यह टूल आपके शरीर को बेहतर समझने के लिए आम लक्षणों पर नज़र डालता है — "
            "यह PCOS या किसी भी चिकित्सा स्थिति का निदान नहीं करता। इनमें से कई लक्षण "
            "(जैसे अनियमित पीरियड्स) किशोरियों के लिए बिल्कुल सामान्य हो सकते हैं, "
            "खासकर पहले पीरियड के बाद के पहले एक-दो सालों में। सही जाँच करके "
            "केवल डॉक्टर ही असली स्थिति बता सकते हैं।"
        ),
        "pcos_info": (
            "PCOS (पॉलिसिस्टिक ओवरी सिंड्रोम) एक आम हार्मोनल स्थिति है। इससे अनियमित "
            "पीरियड्स, मुहांसे, ज़्यादा बाल उगना और वज़न में बदलाव हो सकते हैं। यह कई "
            "किशोरियों और वयस्क महिलाओं में पाई जाती है और पहचान होने के बाद इसे आसानी से "
            "संभाला जा सकता है — डॉक्टर सरल जाँचों से इसकी पुष्टि कर सकते हैं। इनमें से कुछ "
            "लक्षण होने का मतलब PCOS होना नहीं है; और भी कई कारणों से ये लक्षण हो सकते हैं।"
        ),
        "low_indicators": (
            "आपके जवाबों में फ़िलहाल PCOS से जुड़े ज़्यादा आम लक्षण नहीं दिखते। अगर कुछ "
            "बदले या चिंता हो, तो डॉक्टर या किसी भरोसेमंद बड़े से बात करना हमेशा ठीक है।"
        ),
        "some_indicators": (
            "आपके कुछ जवाब उन लक्षणों से मिलते हैं जो कभी-कभी PCOS में देखे जाते हैं। यह "
            "आम बात है और इसका मतलब यह नहीं कि आपको PCOS है — इन लक्षणों के कई कारण हो सकते "
            "हैं। इसे माता-पिता/अभिभावक और डॉक्टर को बताना अच्छा रहेगा, ताकि वे ठीक से जाँच "
            "कर सकें।"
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


REASONS = {
    "en": {"irregular": "irregular periods", "facial": "increased facial hair", "hair": "hair thinning",
           "weight": "weight changes", "acne": "acne", "bloat": "bloating", "fatigue": "fatigue",
           "family": "family history of PCOS", "glucose": "blood sugar concerns mentioned by a doctor",
           "none": "no strongly weighted symptoms"},
    "mr": {"irregular": "अनियमित मासिक पाळी", "facial": "चेहऱ्यावर जास्त केस", "hair": "केस पातळ होणे",
           "weight": "वजनातील बदल", "acne": "मुरुमे", "bloat": "पोट फुगणे", "fatigue": "थकवा",
           "family": "कुटुंबात PCOS", "glucose": "डॉक्टरांनी सांगितलेली रक्तातील साखरेची चिंता",
           "none": "विशेष प्रभावी लक्षणे नाहीत"},
    "hi": {"irregular": "अनियमित पीरियड्स", "facial": "चेहरे पर ज़्यादा बाल", "hair": "बाल पतले होना",
           "weight": "वज़न में बदलाव", "acne": "मुहांसे", "bloat": "पेट फूलना", "fatigue": "थकान",
           "family": "परिवार में PCOS", "glucose": "डॉक्टर द्वारा बताई गई ब्लड शुगर की चिंता",
           "none": "कोई खास प्रभावी लक्षण नहीं"},
}


def explain(data: ScreeningInput, irregular_counts: bool, lang: str = "en") -> str:
    R = REASONS.get(lang, REASONS["en"])
    reasons = []
    if irregular_counts: reasons.append(R["irregular"])
    if data.facial_hair_growth: reasons.append(R["facial"])
    if data.hair_thinning: reasons.append(R["hair"])
    if data.weight_gain: reasons.append(R["weight"])
    if data.acne: reasons.append(R["acne"])
    if data.bloating: reasons.append(R["bloat"])
    if data.fatigue: reasons.append(R["fatigue"])
    if data.family_history: reasons.append(R["family"])
    if data.blood_glucose_flag: reasons.append(R["glucose"])
    return ", ".join(reasons) if reasons else R["none"]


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
        "why": explain(data, irregular_counts, lang),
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
PALETTE = ["#7C3AED", "#EC4899", "#10B981", "#F59E0B", "#3B82F6"]


def _pct(n, d):
    return (n / d * 100) if d else 0.0


def _bars(items, total, color):
    html = ""
    for label, count in items:
        pct = _pct(count, total)
        html += (f'<div class="row"><span class="lbl">{label}</span>'
                 f'<div class="track"><div class="fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
                 f'<span class="val">{count}<small> · {pct:.0f}%</small></span></div>')
    return html or '<p class="muted">No data yet.</p>'


def _donut(items, total, colors):
    if not total:
        return '<p class="muted">No data yet.</p>'
    stops, acc = [], 0.0
    for (_, c), col in zip(items, colors):
        share = _pct(c, total)
        stops.append(f"{col} {acc:.2f}% {acc + share:.2f}%")
        acc += share
    legend = "".join(
        f'<div class="lg"><i style="background:{col}"></i>{lbl}<b>{c}</b><small>{_pct(c, total):.0f}%</small></div>'
        for (lbl, c), col in zip(items, colors))
    return (f'<div class="donutwrap"><div class="donut" style="background:conic-gradient({", ".join(stops)})">'
            f'<div class="hole"><b>{total}</b><small>total</small></div></div><div class="legend">{legend}</div></div>')


def _columns(items, total, color):
    mx = max([c for _, c in items] + [1])
    cols = "".join(
        f'<div class="col"><span class="cv">{c}</span><div class="cb" style="height:{c / mx * 100:.0f}%;background:{color}"></div>'
        f'<span class="cl">{lbl}</span></div>' for lbl, c in items)
    return f'<div class="cols">{cols}</div>'


@app.get("/admin/analytics", response_class=HTMLResponse)
def admin_analytics(_: bool = Depends(check_admin)):
    from collections import Counter, defaultdict
    with get_db() as conn:
        if USE_POSTGRES:
            cur = conn.cursor()
            cur.execute("SELECT * FROM responses")
            rows = cur.fetchall()
        else:
            rows = conn.execute("SELECT * FROM responses").fetchall()
    rows = sorted(rows, key=lambda r: r["timestamp"] or "")

    total = len(rows)
    some_rows = [r for r in rows if r["band"] == "some_indicators"]
    some, low = len(some_rows), total - len(some_rows)
    consented = sum(1 for r in rows if r["consent_given"])

    # people (by tracking code) and returning-user progress
    by_code = defaultdict(list)
    for r in rows:
        if r["screening_code"]:
            by_code[r["screening_code"]].append(r)
    people = len(by_code)
    returning = [v for v in by_code.values() if len(v) > 1]
    better = same = more = 0
    for v in returning:
        first, last = v[0]["band"], v[-1]["band"]
        if first == last: same += 1
        elif first == "some_indicators": better += 1
        else: more += 1

    ages = [r["age"] for r in rows if r["age"] is not None]
    bmis = [r["bmi"] for r in rows if r["bmi"] is not None]
    avg_age = sum(ages) / len(ages) if ages else 0
    avg_bmi = sum(bmis) / len(bmis) if bmis else 0

    lang = Counter(r["language"] for r in rows)
    lang_items = [("English", lang.get("en", 0)), ("मराठी", lang.get("mr", 0)), ("हिन्दी", lang.get("hi", 0))]

    buckets = [("10–12", 10, 12), ("13–14", 13, 14), ("15–16", 15, 16), ("17–18", 17, 18), ("19+", 19, 200)]
    age_items = [(l, sum(1 for a in ages if lo <= a <= hi)) for l, lo, hi in buckets]

    ys = [r["years_since_menarche"] for r in rows if r["years_since_menarche"] is not None]
    ys_items = [("Under 2 yrs", sum(1 for y in ys if y < 2)), ("2–4 yrs", sum(1 for y in ys if 2 <= y <= 4)),
                ("5+ yrs", sum(1 for y in ys if y >= 5))]

    def n_sym(r):
        return sum(1 for k, _ in SYMPTOM_LABELS if r[k])
    counts = Counter(min(n_sym(r), 5) for r in rows)
    sym_count_items = [("0", counts[0]), ("1–2", counts[1] + counts[2]), ("3–4", counts[3] + counts[4]), ("5+", counts[5])]

    # symptom prevalence overall vs among "some indicators"
    prev = []
    for key, label in SYMPTOM_LABELS:
        a = sum(1 for r in rows if r[key])
        b = sum(1 for r in some_rows if r[key])
        prev.append((label, a, b))
    prev.sort(key=lambda x: -x[1])
    prev_html = ""
    for label, a, b in prev:
        pa, pb = _pct(a, total), _pct(b, some)
        prev_html += (f'<div class="row2"><span class="lbl">{label}</span><div class="pair">'
                      f'<div class="track"><div class="fill" style="width:{pa:.1f}%;background:#7C3AED"></div></div>'
                      f'<div class="track"><div class="fill" style="width:{pb:.1f}%;background:#EC4899"></div></div></div>'
                      f'<span class="val">{pa:.0f}%<small> / {pb:.0f}%</small></span></div>')
    prev_html = prev_html or '<p class="muted">No data yet.</p>'

    # auto insights
    insights = []
    if total:
        top = prev[0]
        insights.append(f"<b>{top[0]}</b> is the most reported symptom ({_pct(top[1], total):.0f}% of screenings).")
        insights.append(f"<b>{_pct(some, total):.0f}%</b> of screenings showed <i>some indicators</i>; the rest showed low indicators.")
        if some:
            diff = max(prev, key=lambda x: _pct(x[2], some) - _pct(x[1], total))
            insights.append(f"Among flagged screenings, <b>{diff[0]}</b> stands out most compared with everyone else.")
        if people:
            insights.append(f"<b>{len(returning)}</b> of {people} tracked people came back for another screening ({_pct(len(returning), people):.0f}%).")
        top_lang = max(lang_items, key=lambda x: x[1])
        if top_lang[1]:
            insights.append(f"Most popular language: <b>{top_lang[0]}</b> ({_pct(top_lang[1], total):.0f}%).")
    insights_html = "".join(f"<li>{t}</li>" for t in insights) or "<li>No screenings yet — insights will appear here.</li>"

    def stat(icon, num, label, sub=""):
        return (f'<div class="stat"><div class="ic">{icon}</div><div><div class="num">{num}</div>'
                f'<div class="slabel">{label}</div><div class="ssub">{sub}</div></div></div>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PCOSense — Analytics</title>
<style>
 *{{box-sizing:border-box}}
 body{{font-family:-apple-system,Segoe UI,Roboto,"Noto Sans Devanagari",sans-serif;background:linear-gradient(160deg,#fdf2f8,#eef2ff);margin:0;color:#2b2850;min-height:100vh}}
 .hero{{background:linear-gradient(120deg,#7C3AED,#a78bfa 55%,#EC4899);color:#fff;padding:26px 24px 70px}}
 .hero h1{{margin:0;font-size:26px}} .hero p{{margin:6px 0 0;opacity:.92;font-size:14px}}
 .hero a{{color:#fff;font-weight:600}}
 .wrap{{max-width:1100px;margin:-48px auto 40px;padding:0 18px}}
 .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-bottom:16px}}
 .stat{{background:#fff;border-radius:18px;padding:16px;display:flex;gap:14px;align-items:center;box-shadow:0 6px 20px rgba(109,40,217,.10)}}
 .ic{{width:46px;height:46px;border-radius:14px;background:#f3eeff;display:grid;place-items:center;font-size:22px;flex:none}}
 .num{{font-size:28px;font-weight:700;color:#6D28D9;line-height:1}} .slabel{{font-size:13px;font-weight:600;margin-top:4px}}
 .ssub{{font-size:11.5px;color:#6b6480}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}}
 .card{{background:#fff;border-radius:18px;padding:20px;box-shadow:0 6px 20px rgba(109,40,217,.08)}}
 .card h2{{font-size:15px;margin:0 0 4px;color:#4C1D95}} .card .hint{{font-size:12px;color:#6b6480;margin:0 0 14px}}
 .wide{{grid-column:1/-1}}
 .insights{{background:linear-gradient(135deg,#6D28D9,#a855f7);color:#fff}}
 .insights h2{{color:#fff}} .insights ul{{margin:8px 0 0;padding-left:18px;line-height:1.8;font-size:14px}}
 .row,.row2{{display:flex;align-items:center;gap:10px;margin:9px 0;font-size:13px}}
 .lbl{{width:128px;flex:none}} .val{{width:92px;text-align:right;flex:none;font-weight:600}} small{{color:#6b6480;font-weight:400}}
 .track{{flex:1;background:#eee8ff;border-radius:8px;height:10px;overflow:hidden}} .fill{{height:100%;border-radius:8px}}
 .pair{{flex:1;display:flex;flex-direction:column;gap:4px}}
 .pair .track{{flex:none;width:100%;height:9px}}
 .donutwrap{{display:flex;align-items:center;gap:22px;flex-wrap:wrap}}
 .donut{{width:150px;height:150px;border-radius:50%;display:grid;place-items:center;flex:none}}
 .hole{{width:94px;height:94px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center}}
 .hole b{{font-size:24px;color:#4C1D95}} .hole small{{font-size:11px}}
 .legend{{display:flex;flex-direction:column;gap:8px;font-size:13px}} .lg{{display:flex;align-items:center;gap:8px}}
 .lg i{{width:12px;height:12px;border-radius:4px;display:inline-block}} .lg b{{margin-left:6px}}
 .cols{{display:flex;align-items:flex-end;gap:10px;height:170px}}
 .col{{flex:1;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center}}
 .cb{{width:100%;border-radius:8px 8px 0 0;min-height:3px}} .cv{{font-size:12px;font-weight:600;margin-bottom:3px}} .cl{{font-size:11px;color:#6b6480;margin-top:6px;text-align:center}}
 .key{{display:flex;gap:16px;font-size:12px;color:#6b6480;margin-bottom:6px}} .key i{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px}}
 .prog{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center}}
 .prog div{{border-radius:14px;padding:14px 6px}} .prog b{{display:block;font-size:26px}} .prog span{{font-size:12px}}
 .muted{{color:#6b6480}} .note{{margin-top:18px;font-size:12px;color:#6b6480;text-align:center}}
</style></head><body>
<div class="hero"><h1>PCOSense Sanjivani — Analytics</h1>
<p>Aggregate numbers only. No names or tracking codes appear here. · <a href="/admin">Full response log</a></p></div>
<div class="wrap">
<div class="stats">
 {stat("🧾", total, "Screenings", f"{consented} with consent")}
 {stat("👥", people, "Tracked people", f"{len(returning)} returning")}
 {stat("🔍", f"{_pct(some, total):.0f}%", "Some indicators", f"{low} low · {some} some")}
 {stat("🎂", f"{avg_age:.1f}", "Average age", f"avg BMI {avg_bmi:.1f}")}
</div>
<div class="grid">
 <div class="card insights wide"><h2>✨ Key insights</h2><ul>{insights_html}</ul></div>
 <div class="card"><h2>Result bands</h2><p class="hint">How screenings ended up</p>{_donut([("Low indicators", low), ("Some indicators", some)], total, ["#10B981", "#EC4899"])}</div>
 <div class="card"><h2>Language</h2><p class="hint">Which language users choose</p>{_donut(lang_items, total, PALETTE[:3])}</div>
 <div class="card"><h2>Age groups</h2><p class="hint">Number of screenings</p>{_columns(age_items, total, "#7C3AED")}</div>
 <div class="card"><h2>Years since first period</h2><p class="hint">Under 2 yrs: irregular periods are not counted</p>{_columns(ys_items, total, "#EC4899")}</div>
 <div class="card wide"><h2>Symptom prevalence</h2><p class="hint">Share of all screenings vs share among screenings with “some indicators”</p>
   <div class="key"><span><i style="background:#7C3AED"></i>All screenings</span><span><i style="background:#EC4899"></i>Flagged “some indicators”</span></div>{prev_html}</div>
 <div class="card"><h2>Symptoms per screening</h2><p class="hint">How many of the 9 symptom answers were “yes”</p>{_columns(sym_count_items, total, "#10B981")}</div>
 <div class="card"><h2>Returning users</h2><p class="hint">First vs latest screening of people who came back</p>
   <div class="prog"><div style="background:#ecfdf5;color:#047857"><b>{better}</b><span>Calmer</span></div>
   <div style="background:#f3eeff;color:#6D28D9"><b>{same}</b><span>Same</span></div>
   <div style="background:#fdf2f8;color:#be185d"><b>{more}</b><span>More indicators</span></div></div></div>
</div>
<p class="note">Self-reported awareness data. Not a medical statistic.</p>
</div></body></html>"""
    return HTMLResponse(content=html)
