# agent.py - danger-sign questions, safety rules, messages, Groq explanation

from llm import explain

DANGER_QUESTIONS = {
    "yellow_first_24h": {
        "en": "Did the yellow colour appear in the first 24 hours after birth?",
        "ur": "کیا بچے کا رنگ پیدائش کے پہلے 24 گھنٹوں میں پیلا ہوا؟"},
    "spreading": {
        "en": "Has the yellow colour spread to the legs or soles of the feet?",
        "ur": "کیا پیلا رنگ ٹانگوں یا تلووں تک پھیل گیا ہے؟"},
    "very_sleepy": {
        "en": "Is the baby very sleepy or hard to wake up?",
        "ur": "کیا بچہ بہت زیادہ سوتا ہے یا مشکل سے جاگتا ہے؟"},
    "poor_feeding": {
        "en": "Is the baby feeding poorly?",
        "ur": "کیا بچہ دودھ ٹھیک سے نہیں پی رہا؟"},
    "few_nappies": {
        "en": "Are there fewer wet nappies than usual?",
        "ur": "کیا پیمپر پہلے سے کم گیلے ہو رہے ہیں؟"},
    "cry_arching": {
        "en": "Does the baby have a high-pitched cry or arch the back?",
        "ur": "کیا بچہ تیز آواز میں روتا ہے یا کمر کو پیچھے کی طرف موڑتا ہے؟"},
    "fever": {
        "en": "Does the baby have a fever?",
        "ur": "کیا بچے کو بخار ہے؟"},
    "stool_urine": {
        "en": "Is the stool very pale or the urine dark?",
        "ur": "کیا پاخانہ بہت ہلکے رنگ کا یا پیشاب گہرے رنگ کا ہے؟"},
}

MESSAGES = {
    "urgent": {
        "en": "Please take your baby to a doctor or hospital now.",
        "ur": "براہِ کرم اپنے بچے کو ابھی ڈاکٹر یا ہسپتال لے جائیں۔"},
    "soon": {
        "en": "Please have your baby checked by a doctor within 24 hours and ask about a bilirubin blood test.",
        "ur": "براہِ کرم بچے کو 24 گھنٹوں کے اندر ڈاکٹر کو دکھائیں اور بلیروبن ٹیسٹ کے بارے میں پوچھیں۔"},
    "routine": {
        "en": "No warning signs were found, but this is only a screening. Keep feeding your baby regularly, and see a doctor if the yellow colour increases or the baby seems unwell.",
        "ur": "کوئی خطرے کی علامت نہیں ملی، لیکن یہ صرف ابتدائی جانچ ہے۔ بچے کو باقاعدگی سے دودھ پلائیں، اور اگر پیلا رنگ بڑھے یا بچہ بیمار لگے تو ڈاکٹر سے ملیں۔"},
}


def decide_urgency(risk, age_days, symptoms):
    """Fixed rules decide urgency. The language model never does."""
    reasons = [k for k in symptoms if k in DANGER_QUESTIONS]
    if reasons:
        return "urgent", reasons
    if age_days is not None and age_days < 1 and risk != "low":
        return "urgent", ["very_young_baby"]
    if risk in ("high", "unsure"):
        return "soon", ["model_" + risk]
    return "routine", []


def run_agent(risk, confidence, age_days, symptoms, language="en"):
    lang = "ur" if language == "ur" else "en"
    urgency, reasons = decide_urgency(risk, age_days, symptoms)
    message = MESSAGES[urgency][lang]
    explanation = explain(risk, confidence, age_days, urgency, reasons, lang)
    return {
        "urgency": urgency,
        "message": message,
        "explanation": explanation or message,
        "reasons": reasons,
        "sources": [],
    }


if __name__ == "__main__":
    tests = [
        ("low", 0.9, 5, [], "en"),
        ("high", 0.8, 5, [], "ur"),
        ("low", 0.9, 5, ["very_sleepy"], "en"),
        ("unsure", 0.5, 0.5, [], "en"),
    ]
    for t in tests:
        r = run_agent(*t)
        print(t, "->", r["urgency"], "|", r["message"])