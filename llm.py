# llm.py - Groq explanation, with a safe fallback
import os
from groq import Groq

MODEL = "openai/gpt-oss-120b"   # backup: "openai/gpt-oss-20b"


def get_key():
    try:
        import streamlit as st
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


def explain(risk, confidence, age_days, urgency, reasons, lang):
    key = get_key()
    if not key:
        return None

    what_to_say = {
        "urgent": "Tell them to take the baby to a doctor or hospital now.",
        "soon": "Tell them to see a doctor within 24 hours and ask about a bilirubin blood test.",
        "routine": "Tell them no warning signs were found, to keep feeding regularly, and to see a doctor if the yellow colour increases or the baby seems unwell.",
    }[urgency]

    if lang == "ur":
        style = (
            "Write only in Urdu script, with no English words. "
            "Use these words: یرقان for jaundice, بچہ for baby, ڈاکٹر for doctor, "
            "خون کا ٹیسٹ for blood test. "
                        "Use correct Urdu grammar, for example اپنے بچے کو, not اپنے بچہ کو. "
            "Do not mention percentages or technical terms."
        )
    else:
        style = "Write in simple English. Do not mention percentages or technical terms."

    prompt = (
        f"A screening tool checked a newborn aged {age_days} days for jaundice. "
        f"Tool result: {risk} risk. Urgency decided by safety rules: {urgency}. "
        f"Reasons: {', '.join(reasons) or 'none'}.\n"
        f"Write 3 to 4 short, calm sentences for the parents. {style} "
        f"{what_to_say} "
        "Say this is only a screening and cannot confirm or rule out jaundice. "
        "Do not diagnose. Do not suggest medicines. "
        "Never say the baby is definitely safe. Keep the urgency exactly as given."
    )

    try:
        client = Groq(api_key=key)
        r = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a careful health information assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1500,
        )
        text = (r.choices[0].message.content or "").strip()
        return text or None
    except Exception as e:
        print("Groq error:", e)
        return None