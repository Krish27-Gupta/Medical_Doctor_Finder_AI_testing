import os
import io
import re
import random
import html as html_lib

import streamlit as st
import pandas as pd
import folium
from folium.plugins import MarkerCluster
import streamlit.components.v1 as components

# ────────────────────────────────────────────────────────────────────────
# Page setup
# ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Medical Doctor Finder", page_icon="🏥", layout="wide")

# ────────────────────────────────────────────────────────────────────────
# Custom CSS — background + general UI polish
# ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* App background — darker theme */
.stApp {
    background: linear-gradient(160deg, #0b1220 0%, #0f2027 45%, #10221f 100%);
    background-attachment: fixed;
}

/* Make sure all default text is readable on the dark background */
.stApp, .stApp p, .stApp li, .stApp span, .stApp label,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp .stMarkdown, .stApp .stCaption, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] {
    color: #e6edf3;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a3d3a 0%, #08211f 100%);
}
section[data-testid="stSidebar"] * {
    color: #ecfeff !important;
}
section[data-testid="stSidebar"] input {
    color: #f0fdfa !important;
    background-color: #0f2e2b !important;
    border: 1px solid #14b8a6 !important;
}

/* Text inputs / text areas in the main body */
.stApp input, .stApp textarea {
    background-color: #14202b !important;
    color: #f1f5f9 !important;
    border: 1px solid #2b3b4b !important;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(120deg, #0e7490 0%, #0f766e 100%);
    padding: 28px 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 2rem;
    color: white;
}
.hero-banner p {
    margin: 0;
    opacity: 0.95;
    font-size: 1rem;
    color: white;
}

/* Section cards */
.section-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.35);
}
.section-card h3, .section-card h2 {
    margin-top: 0;
    color: #e6edf3;
}

/* Buttons */
.stButton>button, .stFormSubmitButton>button {
    border-radius: 10px;
    background: linear-gradient(120deg, #0e7490, #0f766e);
    color: white;
    border: none;
    font-weight: 600;
    padding: 0.55em 1.4em;
    transition: transform 0.15s ease;
}
.stButton>button:hover, .stFormSubmitButton>button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(14,165,233,0.35);
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    font-size: 1.02rem;
    color: #e6edf3;
}

/* Comparison HTML table */
.compare-table-wrap {
    overflow-x: auto;
    border-radius: 12px;
    border: 1px solid #1f3b3a;
}
table.compare-table {
    border-collapse: collapse;
    width: 100%;
    font-size: 0.93rem;
    background: #101a24;
}
table.compare-table th {
    background: linear-gradient(120deg, #0e7490, #0f766e);
    color: white;
    text-align: left;
    padding: 10px 12px;
    position: sticky;
    top: 0;
}
table.compare-table td {
    padding: 10px 12px;
    border-bottom: 1px solid #1f2c38;
    vertical-align: top;
    color: #dbe4ea;
}
table.compare-table tr:nth-child(even) td {
    background: #16212c;
}
table.compare-table tr:hover td {
    background: #1a2f2c;
}
table.compare-table a {
    color: #5eead4;
    text-decoration: none;
    font-weight: 600;
}

/* Booking steps */
.booking-step {
    background: rgba(255,255,255,0.05);
    border-left: 4px solid #14b8a6;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
    color: #dbe4ea;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
}

/* Alert boxes (success/warning/error/info) stay legible on dark bg */
.stAlert p {
    color: inherit;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
  <h1>🏥 Medical Appointment & Doctor Finder Assistant</h1>
  <p>Symptom → Specialist → Search → Compare → Recommend → Book. Educational project, not medical advice.</p>
</div>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────
# Sidebar — API keys
# ────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔑 API Keys")
    gemini_key = st.text_input("Gemini API Key", type="password", help="Get one free at https://aistudio.google.com/apikey")
    tavily_key = st.text_input("Tavily API Key", type="password", help="Get one free at https://tavily.com")
    st.caption("Keys are only kept in this browser session and are never saved to disk.")
    st.divider()
    st.caption("⚠️ Educational project only — not a substitute for professional medical advice.")

keys_ready = bool(gemini_key) and bool(tavily_key)
if not keys_ready:
    st.info("👈 Enter your Gemini and Tavily API keys in the sidebar to get started.")

# ────────────────────────────────────────────────────────────────────────
# Lazy imports of things that need the API keys / are heavy
# ────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_llm(_gemini_key):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=_gemini_key
    )


@st.cache_resource(show_spinner=False)
def get_tavily_client(_tavily_key):
    from tavily import TavilyClient
    return TavilyClient(api_key=_tavily_key)


@st.cache_resource(show_spinner=False)
def get_geolocator():
    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
    geolocator = Nominatim(user_agent="medical_ai_streamlit")
    # RateLimiter respects Nominatim's usage policy (max ~1 req/sec)
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1, max_retries=1, error_wait_seconds=1.0, swallow_exceptions=True)
    return geolocator, geocode


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# ────────────────────────────────────────────────────────────────────────
# Agent 1 — Query Agent
# ────────────────────────────────────────────────────────────────────────
def query_agent(symptom, city, budget):
    return {
        "symptom": symptom.lower().strip(),
        "city": city.title().strip(),
        "budget": budget,
    }


# ────────────────────────────────────────────────────────────────────────
# Agent 2 — Symptom Agent
# ────────────────────────────────────────────────────────────────────────
SPECIALISTS = {
    "fever": "General Physician", "cold": "General Physician",
    "cough": "General Physician", "flu": "General Physician",
    "headache": "Neurologist", "migraine": "Neurologist",
    "skin allergy": "Dermatologist", "rash": "Dermatologist",
    "acne": "Dermatologist", "eczema": "Dermatologist",
    "chest pain": "Cardiologist", "heart pain": "Cardiologist",
    "eye pain": "Ophthalmologist", "blurred vision": "Ophthalmologist",
    "tooth pain": "Dentist", "gum pain": "Dentist",
    "stomach pain": "Gastroenterologist", "acidity": "Gastroenterologist",
    "back pain": "Orthopedic", "joint pain": "Orthopedic", "knee pain": "Orthopedic",
}


def symptom_agent(symptom):
    return SPECIALISTS.get(symptom.lower().strip(), "General Physician")


# ────────────────────────────────────────────────────────────────────────
# Fallback coordinates for common Indian cities, used only when live
# geocoding (Nominatim) is unavailable/rate-limited/blocked, so the map
# still has something reasonable to center on.
# ────────────────────────────────────────────────────────────────────────
CITY_FALLBACK_COORDS = {
    "delhi": (28.6139, 77.2090), "new delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777), "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946), "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639), "hyderabad": (17.3850, 78.4867),
    "pune": (18.5204, 73.8567), "ahmedabad": (23.0225, 72.5714),
    "jaipur": (26.9124, 75.7873), "lucknow": (26.8467, 80.9462),
    "surat": (21.1702, 72.8311), "kanpur": (26.4499, 80.3319),
    "nagpur": (21.1458, 79.0882), "indore": (22.7196, 75.8577),
    "bhopal": (23.2599, 77.4126), "patna": (25.5941, 85.1376),
    "chandigarh": (30.7333, 76.7794), "gurugram": (28.4595, 77.0266),
    "gurgaon": (28.4595, 77.0266), "noida": (28.5355, 77.3910),
}


# ────────────────────────────────────────────────────────────────────────
# Agent 3 — Search / Places Agent (Tavily)
# ────────────────────────────────────────────────────────────────────────
def places_agent(specialist, city, tavily_client, geolocator_tuple):
    """Search hospitals/doctors via Tavily. Geocoding the city is used only
    to center the map — if it fails (network hiccup, Nominatim rate limit,
    etc.) the search results are still returned so the user isn't blocked."""
    geolocator, geocode = geolocator_tuple

    try:
        location = geocode(city)
    except Exception:
        location = None

    if location:
        coords = (location.latitude, location.longitude)
    else:
        coords = CITY_FALLBACK_COORDS.get(city.lower().strip())

    # Tavily's plain search matches loosely on generic words like "best",
    # which was pulling in irrelevant hits (dictionary definitions, "Best
    # Buy", "Best Buddies International", etc). Use a more specific,
    # quoted query, ask Tavily for its higher-quality "advanced" search
    # depth, over-fetch a bit, and then filter out anything that doesn't
    # actually look medical before trimming to the final list.
    query = f'"{specialist}" doctor hospital clinic appointment {city} India'
    response = tavily_client.search(query=query, max_results=10, search_depth="advanced")

    MEDICAL_KEYWORDS = (
        "doctor", "hospital", "clinic", "physician", "specialist",
        "medical", "healthcare", "health care", "appointment", "consult",
        "surgeon", "treatment", "diagnos",
    )
    IRRELEVANT_DOMAINS = (
        "dictionary.com", "merriam-webster.com", "cambridge.org",
        "bestbuy.com", "wikipedia.org", "thesaurus.com",
    )

    def is_relevant(item):
        title = (item.get("title") or "").lower()
        content = (item.get("content") or "").lower()
        url = (item.get("url") or "").lower()
        if any(bad in url for bad in IRRELEVANT_DOMAINS):
            return False
        return any(kw in title or kw in content for kw in MEDICAL_KEYWORDS)

    raw_results = response.get("results", [])
    filtered = [item for item in raw_results if is_relevant(item)]
    # If filtering was too aggressive (e.g. an unusual specialist name),
    # fall back to the unfiltered list rather than showing nothing.
    final_items = (filtered or raw_results)[:5]

    results = []
    for item in final_items:
        results.append({
            "Name": item.get("title", "N/A"),
            "Rating": "N/A",
            "Address": city,
            "URL": item.get("url", ""),
            "Content": item.get("content", ""),
        })
    return results, coords


def geocode_hospitals(results, city, city_coords, geolocator_tuple):
    """Try to find real coordinates for each hospital/clinic result.
    Falls back to a small jittered offset around the city center when a
    specific address can't be resolved, so every result still shows on
    the map in roughly the right area."""
    geolocator, geocode = geolocator_tuple
    city_lat, city_lon = city_coords
    located = []
    for item in results:
        lat, lon, precise = None, None, False
        name = item.get("Name", "")
        # Try a couple of query variants for better geocoding hit-rate
        for query in (f"{name}, {city}", f"{name.split(':')[0].split(' - ')[0]}, {city}"):
            try:
                loc = geocode(query)
            except Exception:
                loc = None
            if loc:
                lat, lon, precise = loc.latitude, loc.longitude, True
                break
        if lat is None:
            # Fallback: jitter around the city center so markers don't overlap
            lat = city_lat + random.uniform(-0.02, 0.02)
            lon = city_lon + random.uniform(-0.02, 0.02)
            precise = False
        located.append({**item, "lat": lat, "lon": lon, "precise_location": precise})
    return located


# ────────────────────────────────────────────────────────────────────────
# Agent 5 & 6 — Comparison / Recommendation chains (built once LLM is ready)
# ────────────────────────────────────────────────────────────────────────
def build_chains(llm):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    comparison_prompt = ChatPromptTemplate.from_template("""
Compare these hospitals and doctors.

{hospitals_table}

Return:
- Best Hospital
- Comparison Table
- Advantages
- Disadvantages
- Recommendation

Only use the provided information.
""")
    comparison_chain = comparison_prompt | llm | RunnableLambda(lambda msg: extract_text(msg.content))

    recommendation_prompt = ChatPromptTemplate.from_template("""
Healthcare Report

{report}

Budget: ₹{budget}

Specialist: {specialist}

Recommend the best hospital.

Mention affordability.

Add a disclaimer that this is not professional medical advice.
""")
    recommendation_chain = recommendation_prompt | llm | RunnableLambda(lambda msg: extract_text(msg.content))

    return comparison_chain, recommendation_chain


def comparison_agent(df, comparison_chain):
    return comparison_chain.invoke({"hospitals_table": df.to_markdown(index=False)})


def recommendation_agent(report, budget, specialist, recommendation_chain):
    return recommendation_chain.invoke({"report": report, "budget": budget, "specialist": specialist})


# ────────────────────────────────────────────────────────────────────────
# Agent 6b — Tool-using autonomous agent
# ────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_tool_agent(_gemini_key, _tavily_key):
    from langchain_core.tools import tool
    from langchain.agents import create_agent

    llm = get_llm(_gemini_key)
    tavily_client = get_tavily_client(_tavily_key)
    geolocator_tuple = get_geolocator()
    comparison_chain, _ = build_chains(llm)

    @tool
    def search_hospitals_tool(specialist: str, city: str) -> str:
        """Search the web for hospitals and doctors of a given specialist in a given city.
        Returns a markdown table of results."""
        results, _ = places_agent(specialist, city, tavily_client, geolocator_tuple)
        if not results:
            return "No results found."
        return pd.DataFrame(results).to_markdown(index=False)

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


# ────────────────────────────────────────────────────────────────────────
# Agent 7 — Booking Guide
# ────────────────────────────────────────────────────────────────────────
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


# ────────────────────────────────────────────────────────────────────────
# Agent 9 — Map Agent
# ────────────────────────────────────────────────────────────────────────
def map_agent(city, coords, hospitals=None):
    lat, lon = coords
    m = folium.Map(location=[lat, lon], zoom_start=13, tiles="OpenStreetMap")

    # City center marker
    folium.Marker(
        [lat, lon],
        popup=f"📍 {city} (search center)",
        tooltip=city,
        icon=folium.Icon(color="blue", icon="info-sign"),
    ).add_to(m)

    if hospitals:
        cluster = MarkerCluster(name="Hospitals & Clinics").add_to(m)
        for h in hospitals:
            h_lat, h_lon = h.get("lat"), h.get("lon")
            if h_lat is None or h_lon is None:
                continue
            name = h.get("Name", "Hospital / Clinic")
            url = h.get("URL", "")
            precise = h.get("precise_location", False)
            popup_html = f"<b>🏥 {name}</b><br>{'Approximate area' if not precise else 'Location'}"
            if url:
                popup_html += f"<br><a href='{url}' target='_blank'>More info</a>"
            folium.Marker(
                [h_lat, h_lon],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=name,
                icon=folium.Icon(color="red", icon="plus", prefix="fa"),
            ).add_to(cluster)

    return m


# ────────────────────────────────────────────────────────────────────────
# HTML comparison table builder
#
# NOTE: this used to be rendered with st.markdown(..., unsafe_allow_html=True).
# That routes the string through a Markdown parser first, and two things
# broke it intermittently: (1) any line with 4+ leading spaces gets treated
# as an indented Markdown *code block*, so the raw tags print as text
# instead of rendering; (2) raw, un-escaped scraped text from search results
# sometimes contains stray newlines/HTML-ish characters that split tags
# across "paragraphs" mid-table. Both explain the "sometimes it renders,
# sometimes I just see the tag text" behaviour.
#
# Fix: escape every dynamic value, collapse all whitespace/newlines inside
# the snippet text to single spaces, and render the whole thing as a single
# self-contained HTML document inside an iframe via components.html(), which
# never touches the Markdown parser at all.
# ────────────────────────────────────────────────────────────────────────
def _clean_text(value, max_len=None):
    text = re.sub(r"\s+", " ", str(value)).strip()
    if max_len and len(text) > max_len:
        text = text[:max_len].rstrip() + "…"
    return html_lib.escape(text)


def build_html_comparison_table(df):
    rows_html = []
    for _, row in df.iterrows():
        name = _clean_text(row.get("Name", "N/A"))
        rating = _clean_text(row.get("Rating", "N/A"))
        address = _clean_text(row.get("Address", "N/A"))
        url_raw = str(row.get("URL", "") or "").strip()
        snippet = _clean_text(row.get("Content", ""), max_len=160)

        if url_raw:
            url_safe = html_lib.escape(url_raw, quote=True)
            link_html = f'<a href="{url_safe}" target="_blank" rel="noopener noreferrer">Visit page ↗</a>'
        else:
            link_html = "—"

        rows_html.append(
            f"<tr><td>{name}</td><td>{rating}</td><td>{address}</td>"
            f"<td>{snippet}</td><td>{link_html}</td></tr>"
        )

    rows_joined = "".join(rows_html)

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 0; font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif; background: transparent; }}
.compare-table-wrap {{ overflow-x: auto; border-radius: 12px; border: 1px solid #1f3b3a; }}
table.compare-table {{ border-collapse: collapse; width: 100%; font-size: 0.92rem; background: #101a24; }}
table.compare-table th {{
    background: linear-gradient(120deg, #0e7490, #0f766e);
    color: white; text-align: left; padding: 10px 12px;
}}
table.compare-table td {{
    padding: 10px 12px; border-bottom: 1px solid #1f2c38;
    vertical-align: top; color: #dbe4ea;
}}
table.compare-table tr:nth-child(even) td {{ background: #16212c; }}
table.compare-table tr:hover td {{ background: #1a2f2c; }}
table.compare-table a {{ color: #5eead4; text-decoration: none; font-weight: 600; }}
</style></head>
<body>
<div class="compare-table-wrap">
<table class="compare-table">
<thead><tr><th>Hospital / Doctor</th><th>Rating</th><th>City</th><th>Summary</th><th>Link</th></tr></thead>
<tbody>{rows_joined}</tbody>
</table>
</div>
</body></html>"""
    return doc


# ────────────────────────────────────────────────────────────────────────
# Agent 10 — PDF Export
# ────────────────────────────────────────────────────────────────────────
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


# ────────────────────────────────────────────────────────────────────────
# Main UI — Tabs
# ────────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔎 Find & Compare", "🤖 Ask the Agent Directly"])

# ---- Tab 1: guided step-by-step pipeline -------------------------------
with tab1:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    with st.form("search_form"):
        col1, col2 = st.columns(2)
        with col1:
            symptom = st.text_input("🤒 Symptom", placeholder="e.g. chest pain, headache, fever")
        with col2:
            city = st.text_input("📍 City", placeholder="e.g. Delhi")
        budget = st.text_input("💰 Budget (optional, ₹)", placeholder="e.g. 1000")
        submitted = st.form_submit_button("Find Doctors", type="primary", disabled=not keys_ready)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Run the pipeline on submit and cache the results in session_state ──
    #
    # Streamlit reruns the whole script on every widget interaction. All of
    # the results below used to live inside `if submitted:`, which is only
    # True on the exact rerun triggered by clicking "Find Doctors" — so
    # submitting the *Medicine Reminder* form further down (a separate
    # widget) triggered its own rerun where `submitted` was False again,
    # wiping out the map, comparison table, and recommendation. Stashing the
    # computed results in st.session_state means they're re-rendered from
    # there on every rerun, regardless of which widget triggered it, and the
    # (slow, paid) LLM/search calls only run again on an actual new search.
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
                results, coords = places_agent(specialist, query["city"], tavily_client, geolocator_tuple)

            if not results:
                st.error("❌ No hospitals found — check the city name and try again.")
                st.session_state.pop("tab1_results", None)
            else:
                df = pd.DataFrame(results)

                located_hospitals = None
                if coords:
                    with st.spinner("Locating hospitals on the map..."):
                        located_hospitals = geocode_hospitals(results, query["city"], coords, geolocator_tuple)

                with st.spinner("Comparing hospitals..."):
                    comparison = comparison_agent(df, comparison_chain)

                with st.spinner("Generating recommendation..."):
                    recommendation = recommendation_agent(
                        comparison, budget or "Not specified", specialist, recommendation_chain
                    )

                st.session_state.tab1_results = {
                    "df": df,
                    "coords": coords,
                    "located_hospitals": located_hospitals,
                    "specialist": specialist,
                    "city": query["city"],
                    "comparison": comparison,
                    "recommendation": recommendation,
                }
    elif not keys_ready:
        st.caption("Fill in your API keys in the sidebar, then this form will unlock.")

    # ── Render whatever the last successful search produced ──
    data = st.session_state.get("tab1_results")
    if data:
        df = data["df"]

        st.success(f"✅ Recommended Specialist: **{data['specialist']}**")

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("🏥 Search Results")
        st.dataframe(df[["Name", "Rating", "Address", "URL"]], use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- Map: hospitals geocoded & plotted on a folium map ----
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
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
        st.markdown('</div>', unsafe_allow_html=True)

        # ---- Comparison table (HTML) ----
        # Rendered inside an iframe via components.html so it can
        # never be misinterpreted by Streamlit's Markdown parser
        # (see the note above build_html_comparison_table).
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("📊 Comparison Table")
        table_height = min(140 + 68 * len(df), 620)
        components.html(build_html_comparison_table(df), height=table_height, scrolling=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("🧠 AI Comparison Summary")
        st.markdown(data["comparison"])
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("⭐ Final Recommendation")
        st.markdown(data["recommendation"])
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("📅 Booking Guide")
        for step in booking_agent(data["specialist"], data["city"]):
            st.markdown(f'<div class="booking-step">{step}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("📄 Export Report")
        pdf_buffer = export_pdf(data["recommendation"])
        st.download_button(
            "Download Recommendation as PDF",
            data=pdf_buffer,
            file_name="Healthcare_Report.pdf",
            mime="application/pdf",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("💊 Medicine Reminder (optional)")
        with st.form("reminder_form"):
            med_name = st.text_input("Medicine Name")
            med_dosage = st.text_input("Dosage (e.g. 1 tablet)")
            med_freq = st.text_input("Frequency (e.g. Morning & Night)")
            reminder_submitted = st.form_submit_button("Set Reminder")
        if reminder_submitted:
            if med_name:
                st.info(
                    f"💊 **{med_name}** — {med_dosage or 'dosage not specified'}, "
                    f"{med_freq or 'timing not specified'}.\n\n"
                    "⚠️ Remember to take your medicine exactly as prescribed by your doctor."
                )
            else:
                st.warning("Enter a medicine name to set a reminder.")
        st.markdown('</div>', unsafe_allow_html=True)

# ---- Tab 2: free-form autonomous tool-using agent ----------------------
with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.caption("The agent decides on its own when to search and when to compare — no fixed step order.")
    user_query = st.text_area(
        "Ask the assistant",
        placeholder="e.g. Find and compare the best Cardiologist hospitals in Mumbai.",
    )
    ask = st.button("Ask Agent", type="primary", disabled=not keys_ready)
    if ask:
        if not user_query.strip():
            st.warning("Type a question first.")
        else:
            with st.spinner("Agent is thinking, searching, and comparing..."):
                agent = build_tool_agent(gemini_key, tavily_key)
                response = agent.invoke({"messages": [{"role": "user", "content": user_query}]})
                final_message = response["messages"][-1]
            st.markdown(extract_text(final_message.content))
    elif not keys_ready:
        st.caption("Fill in your API keys in the sidebar, then this box will unlock.")
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()
st.caption("⚠️ This project is for educational purposes only and does not constitute medical advice.")
