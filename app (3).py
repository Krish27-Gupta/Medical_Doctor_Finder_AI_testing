import os
import io

import streamlit as st
import pandas as pd
import folium
import streamlit.components.v1 as components

# ────────────────────────────────────────────────────────────────────────
# Page setup
# ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Medical Doctor Finder", page_icon="🏥", layout="centered")

# ────────────────────────────────────────────────────────────────────────
# Dark theme + interactive styling
# ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    :root {
        --bg-1: #0f1117;
        --bg-2: #161a23;
        --card: #1b1f2a;
        --border: #2a2f3d;
        --accent: #4fd1c5;
        --accent-2: #7c5cff;
        --text: #e8eaf0;
        --text-dim: #9aa1b2;
    }

    .stApp {
        background: radial-gradient(1200px 600px at 10% -10%, #1a1f2e 0%, var(--bg-1) 45%),
                    linear-gradient(180deg, var(--bg-1) 0%, var(--bg-2) 100%);
        color: var(--text);
    }

    /* Hero header */
    .hero {
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(79,209,197,0.15), rgba(124,92,255,0.12));
        border: 1px solid var(--border);
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }
    .hero h1 {
        margin: 0;
        font-size: 1.7rem;
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p {
        margin: 0.35rem 0 0 0;
        color: var(--text-dim);
        font-size: 0.95rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12141c 0%, #0d0f16 100%);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: var(--accent);
    }

    /* Inputs */
    .stTextInput input, .stTextArea textarea {
        background-color: var(--card) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(79,209,197,0.25) !important;
    }

    /* Buttons */
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
        color: #0f1117 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.2rem !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
        box-shadow: 0 4px 14px rgba(79,209,197,0.15);
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px) scale(1.01);
        filter: brightness(1.08);
        box-shadow: 0 8px 22px rgba(124,92,255,0.3);
    }
    .stButton > button:active, .stFormSubmitButton > button:active {
        transform: translateY(0) scale(0.99);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: var(--card);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: var(--text-dim);
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(79,209,197,0.18), rgba(124,92,255,0.18)) !important;
        color: var(--accent) !important;
        font-weight: 600;
    }

    /* Forms / containers as cards */
    div[data-testid="stForm"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        transition: box-shadow 0.2s ease;
    }
    div[data-testid="stForm"]:hover {
        box-shadow: 0 6px 24px rgba(0,0,0,0.35);
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        border-radius: 12px !important;
        border: 1px solid var(--border) !important;
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--border);
    }

    /* Custom step cards */
    .step-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.5rem;
        transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
    }
    .step-card:hover {
        transform: translateX(4px);
        border-left-color: var(--accent-2);
        background: #20242f;
    }

    .specialist-card {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        background: linear-gradient(135deg, rgba(79,209,197,0.14), rgba(124,92,255,0.10));
        border: 1px solid var(--accent);
        border-radius: 12px;
        padding: 0.8rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        animation: fadeIn 0.4s ease;
    }
    .specialist-card .label {
        color: var(--text-dim);
        font-size: 0.85rem;
    }
    .specialist-card .value {
        color: var(--accent);
        font-size: 1.2rem;
        font-weight: 700;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Divider */
    hr {
        border-color: var(--border) !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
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
    return Nominatim(user_agent="medical_ai_streamlit")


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
# Agent 3 — Search / Places Agent (Tavily)
# ────────────────────────────────────────────────────────────────────────
def places_agent(specialist, city, tavily_client, geolocator):
    location = geolocator.geocode(city)
    if not location:
        return [], None

    query = f"Best {specialist} hospitals and doctors in {city}"
    response = tavily_client.search(query=query, max_results=5)

    results = []
    for item in response.get("results", []):
        results.append({
            "Name": item.get("title", "N/A"),
            "Rating": "N/A",
            "Address": city,
            "URL": item.get("url", ""),
            "Content": item.get("content", ""),
        })
    return results, (location.latitude, location.longitude)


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
    geolocator = get_geolocator()
    comparison_chain, _ = build_chains(llm)

    @tool
    def search_hospitals_tool(specialist: str, city: str) -> str:
        """Search the web for hospitals and doctors of a given specialist in a given city.
        Returns a markdown table of results."""
        results, _ = places_agent(specialist, city, tavily_client, geolocator)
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
def map_agent(city, coords):
    lat, lon = coords
    m = folium.Map(location=[lat, lon], zoom_start=12)
    folium.Marker(
        [lat, lon],
        popup=f"📍 {city}",
        tooltip=city,
        icon=folium.Icon(color="red", icon="plus"),
    ).add_to(m)
    return m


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
    with st.form("search_form"):
        col1, col2 = st.columns(2)
        with col1:
            symptom = st.text_input("🤒 Symptom", placeholder="e.g. chest pain, headache, fever")
        with col2:
            city = st.text_input("📍 City", placeholder="e.g. Delhi")
        budget = st.text_input("💰 Budget (optional, ₹)", placeholder="e.g. 1000")
        submitted = st.form_submit_button("Find Doctors", type="primary", disabled=not keys_ready)

    if submitted:
        if not symptom or not city:
            st.warning("Please enter at least a symptom and a city.")
        else:
            llm = get_llm(gemini_key)
            tavily_client = get_tavily_client(tavily_key)
            geolocator = get_geolocator()
            comparison_chain, recommendation_chain = build_chains(llm)

            query = query_agent(symptom, city, budget)
            specialist = symptom_agent(query["symptom"])
            st.markdown(f"""
            <div class="specialist-card">
                <span style="font-size:1.6rem;">🩺</span>
                <div>
                    <div class="label">Recommended Specialist</div>
                    <div class="value">{specialist}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.spinner("Searching nearby hospitals and doctors..."):
                results, coords = places_agent(specialist, query["city"], tavily_client, geolocator)

            if not results:
                st.error("❌ No hospitals found — check the city name and try again.")
            else:
                df = pd.DataFrame(results)
                st.subheader("🏥 Search Results")
                st.dataframe(df[["Name", "Rating", "Address", "URL"]], use_container_width=True)

                with st.spinner("Comparing hospitals..."):
                    comparison = comparison_agent(df, comparison_chain)
                st.subheader("🏥 Hospital Comparison")
                st.markdown(comparison)

                with st.spinner("Generating recommendation..."):
                    recommendation = recommendation_agent(comparison, budget or "Not specified", specialist, recommendation_chain)
                st.subheader("⭐ Final Recommendation")
                st.markdown(recommendation)

                st.subheader("📅 Booking Guide")
                for step in booking_agent(specialist, query["city"]):
                    st.markdown(f'<div class="step-card">{step}</div>', unsafe_allow_html=True)

                # if coords:
                #     st.subheader("🗺️ Map")
                #     m = map_agent(query["city"], coords)
                #     components.html(m._repr_html_(), height=400)

                st.subheader("📄 Export Report")
                pdf_buffer = export_pdf(recommendation)
                st.download_button(
                    "Download Recommendation as PDF",
                    data=pdf_buffer,
                    file_name="Healthcare_Report.pdf",
                    mime="application/pdf",
                )

                st.subheader("💊 Medicine Reminder (optional)")
                with st.form("reminder_form"):
                    med_name = st.text_input("Medicine Name")
                    med_dosage = st.text_input("Dosage (e.g. 1 tablet)")
                    med_freq = st.text_input("Frequency (e.g. Morning & Night)")
                    reminder_submitted = st.form_submit_button("Set Reminder")
                if reminder_submitted:
                    if med_name:
                        st.markdown(f"""
                        <div class="specialist-card">
                            <span style="font-size:1.6rem;">💊</span>
                            <div>
                                <div class="value" style="font-size:1.05rem;">{med_name}</div>
                                <div class="label">{med_dosage or 'dosage not specified'} · {med_freq or 'timing not specified'}</div>
                            </div>
                        </div>
                        <p style="color:var(--text-dim); font-size:0.85rem; margin-top:-0.4rem;">
                            ⚠️ Remember to take your medicine exactly as prescribed by your doctor.
                        </p>
                        """, unsafe_allow_html=True)
                    else:
                        st.warning("Enter a medicine name to set a reminder.")

    elif not keys_ready:
        st.caption("Fill in your API keys in the sidebar, then this form will unlock.")

# ---- Tab 2: free-form autonomous tool-using agent ----------------------
with tab2:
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

st.divider()
st.caption("⚠️ This project is for educational purposes only and does not constitute medical advice.")
