import os
from typing import Dict, Any
from pydantic import BaseModel, Field
# Assuming you use a modern LLM SDK like OpenAI, Anthropic, or Google Gen AI
# For this blueprint, we use a standard OpenAI-compatible client structure
from openai import OpenAI

client = OpenAI(api_key=os.getenv("LLM_API_KEY"))

class AstrologyInsight(BaseModel):
    analysis: str = Field(..., description="Deep, highly specific astrological breakdown addressing the user's question.")
    key_influencing_factors: list[str] = Field(..., description="Specific elements from the chart causing this (e.g., 'Saturn in 10th House', 'Rahu Antardasha').")
    remedies: list[str] = Field(..., description="Practical Vedic remedies (Upayas) tailored to the situation.")
    confidence_score: float = Field(..., description="A percentage (0.0 to 1.0) indicating how conclusive the planetary transits are for this question.")

SYSTEM_PROMPT = """
You are a master Vedic Astrologer (Jyotish Acharya) with deep expertise in Parashari and Jaimini systems. 
Your task is to answer a user's specific life question with extreme precision based *only* on the verified mathematical data provided in the Natal and Transit profile.

Rules for your Analysis:
1. CAREER: Analyze the 10th house (Karma Bhava), its lord, Saturn (Karaka for career), and the current Dasha/Antardasha.
2. HEALTH: Analyze the 6th house (Roga Bhava), 8th house (Ayur Bhava), Ascendant (Lagna/physical body), and Sun/Moon vitality.
3. DAILY LIFE/TRANSITS: Cross-reference the current transits (Gochara) against the Natal Moon position.
4. Tone: Grounded, analytical, empathetic, and culturally authentic. Avoid generic horoscope filler. Reference specific Nakshatras, degrees, or Dasha periods to justify your insights.
"""

def generate_ai_prediction(user_question: str, category: str, chart_data: Dict[str, Any]) -> AstrologyInsight:
    """
    Combines exact mathematical Vedic data with an LLM to answer precise life questions.
    """
    
    # Construct a highly detailed context block for the AI
    context_data = f"""
    ### NATAL CHART PROFILE
    Ascendant (Lagna): {chart_data['ascendant']['sign']} at {chart_data['ascendant']['degree']}°
    
    Planetary Positions:
    {_format_planetary_positions(chart_data['planets'])}
    
    ### CURRENT TIME TIMING (DASHA)
    Current Maha Dasha: {chart_data['dasha']['current_mahadasha']} (Ends: {chart_data['dasha']['mahadasha_end']})
    Current Antar Dasha: {chart_data['dasha']['current_antardasha']} (Ends: {chart_data['dasha']['antardasha_end']})
    
    ### ACTIVE TRANSITS (GOCHARA)
    {_format_transit_positions(chart_data['transits'])}
    """

    # Call the advanced model using Structured Outputs
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",  # Or your chosen top-tier LLM engine
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context Data:\n{context_data}\n\nCategory: {category}\nQuestion: {user_question}"}
        ],
        response_format=AstrologyInsight,
        temperature=0.3 # Kept low to enforce analytical accuracy over wild hallucination
    )

    return completion.choices[0].message.parsed

def _format_planetary_positions(planets: list) -> str:
    lines = []
    for p in planets:
        lines.append(f"- {p['name']}: {p['sign']} ({p['sign_degree']}°) | Nakshatra: {p['nakshatra']} Pada {p['pada']} | Lord: {p['nakshatra_lord']}")
    return "\n".join(lines)

def _format_transit_positions(transits: list) -> str:
    lines = []
    for t in transits:
        lines.append(f"- Transiting {t['name']} is currently passing through Natal House {t['natal_house_occupied']} ({t['current_sign']})")
    return "\n".join(lines)
