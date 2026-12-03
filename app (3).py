import io
import re
import time
import random
import html as html_lib
from contextlib import contextmanager

import streamlit as st
import pandas as pd
import folium
from folium.plugins import MarkerCluster
import streamlit.components.v1 as components

st.set_page_config(page_title="Medical Doctor Finder", page_icon="🏥", layout="wide")

# ── Dark theme CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background: linear-gradient(160deg, #0b1220 0%, #0f2027 45%, #10221f 100%); background-attachment: fixed; }
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp .stMarkdown, .stApp .stCaption, .stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] { color: #e6edf3; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0a3d3a 0%, #08211f 100%); }
section[data-testid="stSidebar"] * { color: #ecfeff !important; }
section[data-testid="stSidebar"] input { color: #f0fdfa !important; background-color: #0f2e2b !important; border: 1px solid #14b8a6 !important; }
.stApp input, .stApp textarea { background-color: #14202b !important; color: #f1f5f9 !important; border: 1px solid #2b3b4b !important; }
.hero-banner { background: linear-gradient(120deg, #0e7490 0%, #0f766e 100%); padding: 28px 32px; border-radius: 18px; color: white; margin-bottom: 22px; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }
.hero-banner h1 { margin: 0 0 6px 0; font-size: 2rem; color: white; }
.hero-banner p { margin: 0; opacity: 0.95; font-size: 1rem; color: white; }
.section-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.10); border-radius: 16px; padding: 22px 24px; margin-bottom: 20px; box-shadow: 0 4px 18px rgba(0,0,0,0.35); }
.section-card h3, .section-card h2 { margin-top: 0; color: #e6edf3; }
.stButton>button, .stFormSubmitButton>button { border-radius: 10px; background: linear-gradient(120deg, #0e7490, #0f766e); color: white; border: none; font-weight: 600; padding: 0.55em 1.4em; transition: transform 0.15s ease; }
.stButton>button:hover, .stFormSubmitButton>button:hover { transform: translateY(-1px); box-shadow: 0 6px 16px rgba(14,165,233,0.35); }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1.02rem; color: #e6edf3; }
.compare-table-wrap { overflow-x: auto; border-radius: 12px; border: 1px solid #1f3b3a; }
.booking-step { background: rgba(255,255,255,0.05); border-left: 4px solid #14b8a6; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px; color: #dbe4ea; box-shadow: 0 2px 8px rgba(0,0,0,0.25); }
.stAlert p { color: inherit; }
</style>
<div class="hero-banner">
  <h1>🏥 Medical Appointment & Doctor Finder Assistant</h1>
  <p>Symptom → Specialist → Search → Compare → Recommend → Book. Educational project, not medical advice.</p>
</div>
""", unsafe_allow_html=True)


@contextmanager
def card():
    """Wraps a block of Streamlit widgets in a styled '.section-card' div."""
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    yield
    st.markdown('</div>', unsafe_allow_html=True)


# ── Sidebar — API keys ───────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 API Keys")
    gemini_key = st.text_input("Gemini API Key", type="password", help="Get one free at https://aistudio.google.com/apikey").strip()
    tavily_key = st.text_input("Tavily API Key", type="password", help="Get one free at https://tavily.com").strip()
    st.caption("Keys are only kept in this browser session and are never saved to disk.")
    st.divider()
    st.caption("⚠️ Educational project only — not a substitute for professional medical advice.")

keys_ready = bool(gemini_key) and bool(tavily_key)
if not keys_ready:
    st.info("👈 Enter your Gemini and Tavily API keys in the sidebar to get started.")
if tavily_key and not tavily_key.startswith("tvly-"):
    st.warning("⚠️ That doesn't look like a Tavily key. It should start with 'tvly-'.")


# ── Gemini model config ──────────────────────────────────────────────────
# FIX: change this if AI Studio → Usage / Rate limits shows no quota for it.
GEMINI_MODEL = "gemini-3.5-flash-lite"
# Pause between back-to-back LLM calls so per-minute request limits aren't hit.
LLM_CALL_GAP_SECONDS = 4


# ── Lazy resources (need API keys / are heavy) ──────────────────────────
@st.cache_resource(show_spinner=False)
def get_llm(gemini_key):
    from langchain_google_genai import ChatGoogleGenerativeAI
    # FIX: no leading underscore, so the cache is keyed on the key itself.
    # FIX: max_retries enables automatic backoff on 429 (per-minute limits).
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=gemini_key,
        max_retries=6,
        timeout=90,
    )


@st.cache_resource(show_spinner=False)
def get_tavily_client(tavily_key):
    # FIX: no leading underscore, so a new key creates a new client
    # instead of reusing a cached client built with a wrong key.
    from tavily import TavilyClient
    return TavilyClient(api_key=tavily_key)


@st.cache_resource(show_spinner=False)
def get_geolocator():
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
    geolocator = Nominatim(user_agent="medical_ai_streamlit")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1, max_retries=1, error_wait_seconds=1.0, swallow_exceptions=True)
    return geolocator, geocode


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def is_rate_limit_error(exc):
    """True if the exception (or its cause) looks like a Gemini 429 / quota error."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = f"{type(exc).__name__} {exc}".lower()
        if any(k in text for k in ("429", "ratelimit", "rate limit", "quota", "resource_exhausted", "resource exhausted")):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def show_llm_error(exc):
    """Friendly message instead of crashing the whole app."""
    if is_rate_limit_error(exc):
        st.error(
            "⚠️ Gemini rate limit / quota reached. Wait about a minute and try again. "
            "If it keeps happening, your daily quota may be used up — check Google AI Studio "
            "(Usage / Rate limits), switch the model in `GEMINI_MODEL`, or enable billing."
        )
    else:
        st.error(f"⚠️ The AI step failed: {type(exc).__name__}")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")


# ── Agent 1/2 — Query & Symptom agents ──────────────────────────────────
def query_agent(symptom, city, budget):
    return {"symptom": symptom.lower().strip(), "city": city.title().strip(), "budget": budget}


SPECIALISTS = {
    "fever": "General Physician", "cold": "General Physician", "cough": "General Physician", "flu": "General Physician",
    "headache": "Neurologist", "migraine": "Neurologist",
    "skin allergy": "Dermatologist", "rash": "Dermatologist", "acne": "Dermatologist", "eczema": "Dermatologist",
    "chest pain": "Cardiologist", "heart pain": "Cardiologist",
    "eye pain": "Ophthalmologist", "blurred vision": "Ophthalmologist",
    "tooth pain": "Dentist", "gum pain": "Dentist",
    "stomach pain": "Gastroenterologist", "acidity": "Gastroenterologist",
    "back pain": "Orthopedic", "joint pain": "Orthopedic", "knee pain": "Orthopedic",
}


def symptom_agent(symptom):
    return SPECIALISTS.get(symptom.lower().strip(), "General Physician")


# Fallback coordinates for common Indian cities, used only when live geocoding fails.
CITY_FALLBACK_COORDS = {
    "delhi": (28.6139, 77.2090), "new delhi": (28.6139, 77.2090), "mumbai": (19.0760, 72.8777),
    "bangalore": (12.9716, 77.5946), "bengaluru": (12.9716, 77.5946), "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639), "hyderabad": (17.3850, 78.4867), "pune": (18.5204, 73.8567),
    "ahmedabad": (23.0225, 72.5714), "jaipur": (26.9124, 75.7873), "lucknow": (26.8467, 80.9462),
    "surat": (21.1702, 72.8311), "kanpur": (26.4499, 80.3319), "nagpur": (21.1458, 79.0882),
    "indore": (22.7196, 75.8577), "bhopal": (23.2599, 77.4126), "patna": (25.5941, 85.1376),
    "chandigarh": (30.7333, 76.7794), "gurugram": (28.4595, 77.0266), "gurgaon": (28.4595, 77.0266),
    "noida": (28.5355, 77.3910),
}


# ── Agent 3 — Search / Places Agent (Tavily) ────────────────────────────
MEDICAL_KEYWORDS = (
    "doctor", "hospital", "clinic", "physician", "specialist", "medical",
    "healthcare", "health care", "appointment", "consult", "surgeon", "treatment", "diagnos",
)
IRRELEVANT_DOMAINS = ("dictionary.com", "merriam-webster.com", "cambridge.org", "bestbuy.com", "wikipedia.org", "thesaurus.com")


def _tavily_search_with_retry(tavily_client, query, max_results=10, search_depth="advanced", attempts=3):
    """Cloud containers sometimes serve the app's very first outbound request
    before their network stack (DNS/TLS) has fully warmed up, which raises a
    transient requests.exceptions.ConnectionError. Retrying a couple of times
    with a short backoff clears this without the user ever seeing an error."""
    from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout

    last_error = None
    for attempt in range(attempts):
        try:
            return tavily_client.search(query=query, max_results=max_results, search_depth=search_depth)
        except (RequestsConnectionError, Timeout) as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(1.5 * (attempt + 1))  # 1.5s, 3s, ... simple backoff
    raise last_error


def places_agent(specialist, city, tavily_client, geolocator_tuple):
    """Search hospitals/doctors via Tavily. Geocoding is only used to center the
    map — if it fails, search results are still returned so the user isn't blocked."""
    geolocator, geocode = geolocator_tuple
    try:
        location = geocode(city)
    except Exception:
        location = None
    coords = (location.latitude, location.longitude) if location else CITY_FALLBACK_COORDS.get(city.lower().strip())

    query = f'"{specialist}" doctor hospital clinic appointment {city} India'
    response = _tavily_search_with_retry(tavily_client, query)

    def is_relevant(item):
        title = (item.get("title") or "").lower()
        content = (item.get("content") or "").lower()
        url = (item.get("url") or "").lower()
        if any(bad in url for bad in IRRELEVANT_DOMAINS):
            return False
        return any(kw in title or kw in content for kw in MEDICAL_KEYWORDS)

    raw_results = response.get("results", [])
    final_items = ([i for i in raw_results if is_relevant(i)] or raw_results)[:5]
    results = [
        {"Name": i.get("title", "N/A"), "Rating": "N/A", "Address": city, "URL": i.get("url", ""), "Content": i.get("content", "")}
        for i in final_items
    ]
    return results, coords


def geocode_hospitals(results, city, city_coords, geolocator_tuple):
    """Geocode each result; fall back to a small jittered offset around the
    city center so every result still shows on the map in roughly the right area."""
    geolocator, geocode = geolocator_tuple
    city_lat, city_lon = city_coords
    located = []
    for item in results:
        lat = lon = None
        precise = False
        name = item.get("Name", "")
        for q in (f"{name}, {city}", f"{name.split(':')[0].split(' - ')[0]}, {city}"):
            try:
                loc = geocode(q)
            except Exception:
                loc = None
            if loc:
                lat, lon, precise = loc.latitude, loc.longitude, True
                break
        if lat is None:
            lat = city_lat + random.uniform(-0.02, 0.02)
            lon = city_lon + random.uniform(-0.02, 0.02)
        located.append({**item, "lat": lat, "lon": lon, "precise_location": precise})
    return located


# ── FIX: compact table sent to the LLM (keeps token usage low) ──────────
def slim_table_markdown(df, snippet_chars=250):
    """The full 'Content' column is long scraped web text and burns the
    tokens-per-minute quota. Send only the key columns + a short snippet."""
    slim = df[["Name", "Rating", "Address", "URL"]].copy()
    if "Content" in df.columns:
        slim["Snippet"] = (
            df["Content"].fillna("").astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str[:snippet_chars]
        )
    return slim.to_markdown(index=False)


# ── Agents 5/6 — Comparison / Recommendation chains ─────────────────────
def build_chains(llm):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    comparison_prompt = ChatPromptTemplate.from_template("""
You are comparing hospitals/doctors for a patient, using only the data below.

{hospitals_table}

Return ONLY a single self-contained HTML <table> — no markdown, no ```html code
fences, no commentary before or after it. Structure it as:

<table>
<thead><tr><th>Hospital / Doctor</th><th>Rating</th><th>Estimated Cost</th><th>Advantages</th><th>Disadvantages</th><th>Verdict</th><th>Appointment</th></tr></thead>
<tbody>
... one <tr> per hospital/doctor ...
</tbody>
</table>

In the "Verdict" cell of the single best overall option, prepend "⭐ Best Choice — ".
For the "Appointment" cell, output exactly this HTML using that row's URL value
from the data above (do not invent or modify the URL, and leave the cell blank
if no URL is given for that row): <a href="URL_HERE" target="_blank"
rel="noopener noreferrer">Book Appointment</a>
Keep every cell's text concise (1-2 short sentences max). Only use the provided
information; do not invent hospitals, ratings, or costs that aren't given.
""")
    comparison_chain = comparison_prompt | llm | RunnableLambda(lambda msg: extract_text(msg.content))

    recommendation_prompt = ChatPromptTemplate.from_template("""
Below is an HTML comparison table of hospitals/doctors for a patient.

{comparison_table_html}

Patient's budget: ₹{budget}
Specialist needed: {specialist}

Write a short final recommendation (3-5 sentences, plain text, no HTML, no
markdown table) naming the single best hospital/doctor from the table above,
explaining why in terms of its advantages/disadvantages and affordability
versus the stated budget. End with one line stating this is not professional
medical advice.
""")
    recommendation_chain = recommendation_prompt | llm | RunnableLambda(lambda msg: extract_text(msg.content))
    return comparison_chain, recommendation_chain


def comparison_agent(df, comparison_chain):
    # FIX: slim table instead of df.to_markdown() on the full dataframe
    return comparison_chain.invoke({"hospitals_table": slim_table_markdown(df)})


def recommendation_agent(comparison_html, budget, specialist, recommendation_chain):
    return recommendation_chain.invoke({"comparison_table_html": comparison_html, "budget": budget, "specialist": specialist})


# ── Agent 6b — Tool-using autonomous agent ──────────────────────────────
@st.cache_resource(show_spinner=False)
def build_tool_agent(gemini_key, tavily_key):
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    llm = get_llm(gemini_key)
    tavily_client = get_tavily_client(tavily_key)
    geolocator_tuple = get_geolocator()
    comparison_chain, _ = build_chains(llm)

    @tool
    def search_hospitals_tool(specialist: str, city: str) -> str:
        """Search the web for hospitals and doctors of a given specialist in a given city.
        Returns a markdown table of results."""
        results, _ = places_agent(specialist, city, tavily_client, geolocator_tuple)
        # FIX: slim table so the agent's context stays small
        return slim_table_markdown(pd.DataFrame(results)) if results else "No results found."

    @tool
    def compare_hospitals_tool(hospitals_markdown_table: str) -> str:
        """Compare hospitals/doctors given a markdown table of search results.
        Returns a comparison summary with a recommended best option."""
        return comparison_chain.invoke({"hospitals_table": hospitals_markdown_table})

    return create_agent(
        model=llm,
        tools=[search_hospitals_tool, compare_hospitals_tool],
        system_prompt=(
            "You are a medical appointment assistant. When asked to find and compare "
            "hospitals or doctors, first use search_hospitals_tool, then use "
            "compare_hospitals_tool on those results. Always end with a clear recommendation "
            "and a disclaimer that you are not a substitute for professional medical advice."
        ),
    )


# ── Agent 7 — Booking Guide ──────────────────────────────────────────────
def booking_agent(specialist, city):
    return [
        f"🏥 Visit a hospital or clinic that has a {specialist} in {city}.",
        "📞 Call the hospital to confirm the doctor's availability.",
        "📅 Book an appointment through the hospital website or by phone.",
        "🪪 Carry a valid ID proof.",
        "📄 Carry previous prescriptions, reports, or test results (if any).",
        "💳 Carry your payment method or health insurance card (if applicable).",
        "⏰ Reach the hospital 15–20 minutes before your appointment.",
        "👨‍⚕️ Follow the doctor's instructions after the consultation.",
    ]


# ── Agent 9 — Map Agent ───────────────────────────────────────────────────
def map_agent(city, coords, hospitals=None):
    lat, lon = coords
    m = folium.Map(location=[lat, lon], zoom_start=13, tiles="OpenStreetMap")
    folium.Marker([lat, lon], popup=f"📍 {city} (search center)", tooltip=city, icon=folium.Icon(color="blue", icon="info-sign")).add_to(m)

    if hospitals:
        cluster = MarkerCluster(name="Hospitals & Clinics").add_to(m)
        for h in hospitals:
            h_lat, h_lon = h.get("lat"), h.get("lon")
            if h_lat is None or h_lon is None:
                continue
            name, url = h.get("Name", "Hospital / Clinic"), h.get("URL", "")
            popup_html = f"<b>🏥 {name}</b><br>{'Location' if h.get('precise_location') else 'Approximate area'}"
            if url:
                popup_html += f"<br><a href='{url}' target='_blank'>More info</a>"
            folium.Marker([h_lat, h_lon], popup=folium.Popup(popup_html, max_width=280), tooltip=name,
                          icon=folium.Icon(color="red", icon="plus", prefix="fa")).add_to(cluster)
    return m


# ── AI comparison table renderer ─────────────────────────────────────────
# The LLM returns a single HTML <table>. It's rendered inside an iframe via
# components.html() instead of st.markdown(unsafe_allow_html=True), since the
# latter routes the string through Streamlit's Markdown parser first and can
# mis-render raw/indented HTML.
def render_ai_comparison_table(comparison_html):
    table_html = re.sub(r"^```(?:html)?\s*|\s*```$", "", comparison_html.strip(), flags=re.IGNORECASE)
    table_html = re.sub(r"<script.*?>.*?</script>", "", table_html, flags=re.IGNORECASE | re.DOTALL)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 0; font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif; background: transparent; }}
.compare-table-wrap {{ overflow-x: auto; border-radius: 12px; border: 1px solid #1f3b3a; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.92rem; background: #101a24; }}
table th {{ background: linear-gradient(120deg, #0e7490, #0f766e); color: white; text-align: left; padding: 10px 12px; }}
table td {{ padding: 10px 12px; border-bottom: 1px solid #1f2c38; vertical-align: top; color: #dbe4ea; }}
table tr:nth-child(even) td {{ background: #16212c; }}
table tr:hover td {{ background: #1a2f2c; }}
table a {{ color: #5eead4; text-decoration: none; font-weight: 600; }}
</style></head><body><div class="compare-table-wrap">{table_html}</div></body></html>"""


def html_table_to_plain_text(html_str):
    """Flatten the AI's HTML comparison table into readable plain text for the PDF report."""
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html_str, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"</tr\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</t[dh]\s*>", "  |  ", text, flags=re.IGNORECASE)
    # Keep the appointment URL visible in the plain-text report instead of losing it when tags are stripped.
    text = re.sub(r'<a\s+[^>]*href="([^"]*)"[^>]*>(.*?)</a>', r"\2 (\1)", text, flags=re.IGNORECASE | re.DOTALL)
    text = html_lib.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


# ── Agent 10 — PDF Export ─────────────────────────────────────────────────
def export_pdf(text):
    from reportlab.platypus import SimpleDocTemplate, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet

    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(buffer)
    story = [Paragraph("<b>Healthcare Report</b>", styles["Heading1"])]
    for line in text.split("\n"):
        safe_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(safe_line, styles["BodyText"]))
    doc.build(story)
    buffer.seek(0)
    return buffer


# ══════════════════════════════════════════════════════════════════════════
# Main UI — Tabs
# ══════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs(["🔎 Find & Compare", "🤖 Ask the Agent Directly"])

# ---- Tab 1: guided step-by-step pipeline -------------------------------
with tab1:
    with card():
        with st.form("search_form"):
            col1, col2 = st.columns(2)
            symptom = col1.text_input("🤒 Symptom", placeholder="e.g. chest pain, headache, fever")
            city = col2.text_input("📍 City", placeholder="e.g. Delhi")
            budget = st.text_input("💰 Budget (optional, ₹)", placeholder="e.g. 1000")
            submitted = st.form_submit_button("Find Doctors", type="primary", disabled=not keys_ready)

    # Results are cached in session_state so they survive reruns triggered by
    # other widgets, and the (slow, paid) LLM/search calls only run on a new search.
    if submitted:
        if not symptom or not city:
            st.warning("Please enter at least a symptom and a city.")
            st.session_state.pop("tab1_results", None)
        else:
            llm = get_llm(gemini_key)
            tavily_client = get_tavily_client(tavily_key)
            geolocator_tuple = get_geolocator()
            comparison_chain, recommendation_chain = build_chains(llm)

            query = query_agent(symptom, city, budget)
            specialist = symptom_agent(query["symptom"])

            with st.spinner("Searching nearby hospitals and doctors..."):
                try:
                    results, coords = places_agent(specialist, query["city"], tavily_client, geolocator_tuple)
                except Exception as exc:
                    st.error(f"⚠️ Couldn't reach the search service — please try again in a moment. ({exc})")
                    st.session_state.pop("tab1_results", None)
                    results, coords = None, None

            if results is None:
                pass
            elif not results:
                st.error("❌ No hospitals found — check the city name and try again.")
                st.session_state.pop("tab1_results", None)
            else:
                df = pd.DataFrame(results)
                located_hospitals = None
                if coords:
                    with st.spinner("Locating hospitals on the map..."):
                        located_hospitals = geocode_hospitals(results, query["city"], coords, geolocator_tuple)

                # FIX: LLM calls are wrapped so a 429 shows a message instead of crashing the app.
                comparison = None
                recommendation = None
                try:
                    with st.spinner("Comparing hospitals..."):
                        comparison = comparison_agent(df, comparison_chain)
                except Exception as exc:
                    show_llm_error(exc)
                    st.session_state.pop("tab1_results", None)

                if comparison is not None:
                    # FIX: small gap between the two back-to-back LLM calls.
                    time.sleep(LLM_CALL_GAP_SECONDS)
                    try:
                        with st.spinner("Generating final recommendation..."):
                            recommendation = recommendation_agent(
                                comparison, budget or "Not specified", specialist, recommendation_chain
                            )
                    except Exception as exc:
                        show_llm_error(exc)
                        # Still keep the search + comparison so the user doesn't lose everything.
                        recommendation = (
                            "⚠️ The final recommendation couldn't be generated (AI rate limit). "
                            "Please check the comparison table above and try again in a minute.\n\n"
                            "This is not professional medical advice."
                        )

                    st.session_state.tab1_results = {
                        "df": df, "coords": coords, "located_hospitals": located_hospitals,
                        "specialist": specialist, "city": query["city"],
                        "comparison": comparison, "recommendation": recommendation,
                    }
    elif not keys_ready:
        st.caption("Fill in your API keys in the sidebar, then this form will unlock.")

    # Render whatever the last successful search produced
    data = st.session_state.get("tab1_results")
    if data:
        df = data["df"]
        st.success(f"✅ Recommended Specialist: **{data['specialist']}**")

        with card():
            st.subheader("🏥 Search Results")
            st.dataframe(df[["Name", "Rating", "Address", "URL"]], use_container_width=True)

        with card():
            st.subheader("🗺️ Hospital / Clinic Map")
            if data["coords"]:
                m = map_agent(data["city"], data["coords"], data["located_hospitals"])
                components.html(m._repr_html_(), height=450)
                st.caption(
                    "📍 Markers with a precise address are geocoded from the hospital name; "
                    "others are placed approximately within the searched city since an exact "
                    "street address wasn't available from the search results."
                )
            else:
                st.warning("Couldn't determine coordinates for this city, so the map can't be shown.")

        with card():
            st.subheader("🧠 AI Comparison Table")
            table_height = min(160 + 70 * len(df), 620)
            components.html(render_ai_comparison_table(data["comparison"]), height=table_height, scrolling=True)

        with card():
            st.subheader("⭐ Final Recommendation")
            st.markdown(data["recommendation"])

        with card():
            st.subheader("📅 Booking Guide")
            for step in booking_agent(data["specialist"], data["city"]):
                st.markdown(f'<div class="booking-step">{step}</div>', unsafe_allow_html=True)

        with card():
            st.subheader("📄 Export Report")
            report_text = html_table_to_plain_text(data["comparison"]) + "\n\nFinal Recommendation:\n" + data["recommendation"]
            pdf_buffer = export_pdf(report_text)
            st.download_button("Download Report as PDF", data=pdf_buffer, file_name="Healthcare_Report.pdf", mime="application/pdf")

# ---- Tab 2: free-form autonomous tool-using agent ----------------------
with tab2:
    with card():
        st.caption("The agent decides on its own when to search and when to compare — no fixed step order.")
        user_query = st.text_area("Ask the assistant", placeholder="e.g. Find and compare the best Cardiologist hospitals in Mumbai.")
        ask = st.button("Ask Agent", type="primary", disabled=not keys_ready)
        if ask:
            if not user_query.strip():
                st.warning("Type a question first.")
            else:
                # FIX: wrapped so a 429 shows a message instead of crashing the app.
                try:
                    with st.spinner("Agent is thinking, searching, and comparing..."):
                        agent = build_tool_agent(gemini_key, tavily_key)
                        response = agent.invoke({"messages": [{"role": "user", "content": user_query}]})
                    st.markdown(extract_text(response["messages"][-1].content))
                except Exception as exc:
                    show_llm_error(exc)
        elif not keys_ready:
            st.caption("Fill in your API keys in the sidebar, then this box will unlock.")

st.divider()
st.caption("⚠️ This project is for educational purposes only and does not constitute medical advice.")
