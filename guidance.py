# guidance.py - Groq agent that decides to search the notes, then answers from them only
import json
from groq import Groq
from llm import get_key, MODEL
from rag import search_guidance

NO_INFO = {
    "en": "I don't have reliable information on that. Please ask a doctor or midwife.",
    "ur": "اس بارے میں میرے پاس قابلِ اعتماد معلومات نہیں ہیں۔ براہِ کرم ڈاکٹر سے پوچھیں۔",
}

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_guidance",
        "description": "Search trusted notes about newborn jaundice. Write the query in English.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]},
    },
}]


def _sources(passages):
    seen = []
    for p in passages:
        if p["source"] not in seen:
            seen.append(p["source"])
    return seen


def ask_guidance(question, language="en", urgency=None):
    lang = "ur" if language == "ur" else "en"
    passages, answer = [], None
    key = get_key()

    if key:
        language_rule = ("Write the answer only in Urdu script with no English words, and use یرقان for jaundice."
                         if lang == "ur" else "Write the answer in simple English.")
        system = (
            "You answer parents' questions about newborn jaundice. "
            "ALWAYS call search_guidance first, with the query written in English. "
            "Answer ONLY from the passages it returns. If the result is NO_RESULTS, say you do not have reliable information and advise asking a doctor. "
            "Never diagnose, never suggest medicines or doses, never say a baby is definitely safe. " "If the question mentions danger signs (very sleepy, not feeding, yellow in the first 24 hours), put the advice to see a doctor first. "
            f"{language_rule} Use 3 to 5 short sentences. "
            f"The urgency decided by the safety rules is: {urgency or 'not set'}. Never contradict it."
        )
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
        try:
            client = Groq(api_key=key)
            first = client.chat.completions.create(
                model=MODEL, messages=msgs, tools=TOOLS, tool_choice="auto",
                temperature=0.2, max_tokens=1500)
            m = first.choices[0].message
            if m.tool_calls:
                call = m.tool_calls[0]
                q = json.loads(call.function.arguments).get("query", question)
                passages = search_guidance(q)
                msgs.append({"role": "assistant", "content": m.content or "",
                             "tool_calls": [{"id": call.id, "type": "function",
                                             "function": {"name": call.function.name,
                                                          "arguments": call.function.arguments}}]})
                msgs.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(passages) if passages else "NO_RESULTS"})
                second = client.chat.completions.create(
                    model=MODEL, messages=msgs, temperature=0.2, max_tokens=1500)
                answer = (second.choices[0].message.content or "").strip() or None
        except Exception as e:
            print("Guidance agent error:", e)
    else:
        passages = search_guidance(question)       # no key: search with the question itself

    if not passages:
        return {"answer": NO_INFO[lang], "sources": [], "used_rag": False}
    if not answer:                                  # Groq failed: show the best note as it is (English)
        answer = passages[0]["text"]
    return {"answer": answer, "sources": _sources(passages), "used_rag": True}