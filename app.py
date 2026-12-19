import html
import streamlit as st
import numpy as np
import cv2
from PIL import Image

from predict import predict
from agent import run_agent, DANGER_QUESTIONS

st.set_page_config(page_title="NeoCare AI", page_icon="👶", layout="centered")

# ---------- colours ----------
TEAL = "#0F766E"
INK = "#12312E"
AMBER = "#E8A317"
RED = "#C0392B"
GREEN = "#2E8B57"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;700&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
html, body, .stApp {{ font-family: 'Figtree', sans-serif; color: {INK}; }}
.block-container {{ padding-top: 1.5rem; max-width: 760px; }}
.brand {{ background: {TEAL}; color: #fff; border-radius: 14px; padding: 22px 24px; }}
.brand h1 {{ color: #fff; margin: 0; font-size: 2rem; padding: 0; }}
.brand p {{ margin: 6px 0 12px 0; opacity: .92; }}
.pill {{ display: inline-block; background: {AMBER}; color: #3B2A00; font-weight: 600;
        border-radius: 999px; padding: 4px 12px; font-size: .85rem; }}
.step {{ font-size: 1.15rem; font-weight: 700; color: {TEAL}; margin-bottom: 4px; }}
.step .num {{ display: inline-block; width: 28px; height: 28px; line-height: 28px; text-align: center;
             background: {TEAL}; color: #fff; border-radius: 50%; margin-right: 10px; font-size: .95rem; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 12px; }}
.stButton > button, .stDownloadButton > button {{ width: 100%; border-radius: 10px; font-weight: 600; padding: .6rem 1rem; }}
.stButton > button[kind="primary"] {{ background: {TEAL}; border-color: {TEAL}; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #0B5C56; border-color: #0B5C56; }}
.result {{ border-left: 8px solid; border-radius: 12px; padding: 16px 20px; margin: 8px 0 14px 0; }}
.result .label {{ font-size: .9rem; opacity: .8; }}
.result .title {{ font-size: 1.7rem; font-weight: 700; margin: 2px 0 6px 0; }}
.result.urgent {{ background: #FDECEA; border-color: {RED}; color: #7A1F16; }}
.result.soon {{ background: #FFF4DB; border-color: #D4900A; color: #6B4700; }}
.result.routine {{ background: #E6F4EC; border-color: {GREEN}; color: #164B2C; }}
.scale {{ display: flex; gap: 8px; margin: 6px 0 4px 0; }}
.scale div {{ flex: 1; text-align: center; padding: 8px 0; border-radius: 10px; background: #E7EEEC; color: #6B7F7B; font-weight: 600; }}
.scale div.on-low {{ background: {GREEN}; color: #fff; }}
.scale div.on-unsure {{ background: {AMBER}; color: #3B2A00; }}
.scale div.on-high {{ background: {RED}; color: #fff; }}
.advice {{ background: #fff; border: 1px solid #D5E3E0; border-radius: 12px; padding: 14px 18px; line-height: 1.6; }}
.urdu {{ font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; line-height: 2.1; }}
.foot {{ color: #5B706C; font-size: .85rem; text-align: center; margin-top: 18px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

TEXT = {
    "en": {
        "tagline": "Newborn jaundice screening for parents",
        "pill": "Screening tool, not a diagnosis",
        "caption": "It does not replace a doctor or a blood test.",
        "step1": "Add a photo",
        "step2": "Tell us about your baby",
        "step3": "Your result",
        "how": "How to take a good photo",
        "tips": "- Place the colour card on the baby's skin\n- Use good daylight\n- Take a close-up",
        "upload": "Upload a skin photo",
        "need_photo": "Upload a photo to continue.",
        "photo_ok": "Photo looks good.",
        "age": "Baby's age in days (0 = less than 24 hours)",
        "questions": "Tick anything you have noticed",
        "danger_live": "Danger signs selected. Please see a doctor now, whatever the photo result says.",
        "check": "Check my baby",
        "risk": "Image risk",
        "confidence": "confidence",
        "urgency": "What to do",
        "advice": "Advice",
        "sources": "Sources",
        "report": "Download report for the doctor",
        "ask": "Ask a question about newborn jaundice",
        "ask_box": "Your question",
        "ask_btn": "Get answer",
        "labels": {"low": "Low", "high": "High", "unsure": "Unsure",
                   "urgent": "See a doctor now", "soon": "See a doctor soon", "routine": "Keep watching"},
        "err_model": "The image model could not run. Please try again.",
        "err_guidance": "Guidance is not available right now.",
        "footer": "NeoCare AI is a screening aid. Always ask a doctor if you are worried.",
    },
    "ur": {
        "tagline": "والدین کے لیے نوزائیدہ بچوں کے یرقان کی جانچ",
        "pill": "ابتدائی جانچ، تشخیص نہیں",
        "caption": "یہ ڈاکٹر یا خون کے ٹیسٹ کا متبادل نہیں۔",
        "step1": "تصویر شامل کریں",
        "step2": "اپنے بچے کے بارے میں بتائیں",
        "step3": "آپ کا نتیجہ",
        "how": "اچھی تصویر کیسے لیں",
        "tips": "- رنگین کارڈ بچے کی جلد پر رکھیں\n- اچھی روشنی استعمال کریں\n- قریب سے تصویر لیں",
        "upload": "جلد کی تصویر اپ لوڈ کریں",
        "need_photo": "آگے بڑھنے کے لیے تصویر اپ لوڈ کریں۔",
        "photo_ok": "تصویر ٹھیک ہے۔",
        "age": "بچے کی عمر دنوں میں (0 = 24 گھنٹے سے کم)",
        "questions": "جو علامات نظر آئیں ان پر نشان لگائیں",
        "danger_live": "خطرے کی علامات منتخب ہیں۔ تصویر کا نتیجہ جو بھی ہو، براہِ کرم ابھی ڈاکٹر کو دکھائیں۔",
        "check": "میرے بچے کی جانچ کریں",
        "risk": "تصویر کا خطرہ",
        "confidence": "اعتماد",
        "urgency": "کیا کرنا ہے",
        "advice": "مشورہ",
        "sources": "ذرائع",
        "report": "ڈاکٹر کے لیے رپورٹ ڈاؤن لوڈ کریں",
        "ask": "یرقان کے بارے میں سوال پوچھیں",
        "ask_box": "آپ کا سوال",
        "ask_btn": "جواب حاصل کریں",
        "labels": {"low": "کم", "high": "زیادہ", "unsure": "غیر یقینی",
                   "urgent": "ابھی ڈاکٹر کو دکھائیں", "soon": "جلد ڈاکٹر کو دکھائیں", "routine": "نگرانی جاری رکھیں"},
        "err_model": "امیج ماڈل نہیں چل سکا۔ براہِ کرم دوبارہ کوشش کریں۔",
        "err_guidance": "رہنمائی ابھی دستیاب نہیں۔",
        "footer": "نیو کیئر اے آئی صرف ابتدائی جانچ ہے۔ پریشانی ہو تو ڈاکٹر سے ضرور پوچھیں۔",
    },
}


def check_quality(image):
    """Thresholds checked on 6 dataset photos (blur 115-310, brightness 117-134)."""
    gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = gray.mean()
    if blur_score < 70:
        return False, {"en": "The photo is blurry. Please take a new, sharper photo.",
                       "ur": "تصویر دھندلی ہے۔ براہِ کرم نئی، صاف تصویر لیں۔"}
    if brightness < 60:
        return False, {"en": "The photo is too dark. Please use better light.",
                       "ur": "تصویر بہت تاریک ہے۔ براہِ کرم بہتر روشنی استعمال کریں۔"}
    if brightness > 200:
        return False, {"en": "The photo is too bright. Please avoid strong glare.",
                       "ur": "تصویر بہت روشن ہے۔ براہِ کرم تیز چمک سے بچیں۔"}
    return True, None


def clean(text):
    return html.escape(str(text)).replace("\n", "<br>")


def step_title(num, text):
    st.markdown(f'<div class="step"><span class="num">{num}</span>{clean(text)}</div>',
                unsafe_allow_html=True)


def show(text, lang):
    cls = "urdu" if lang == "ur" else ""
    st.markdown(f'<div class="{cls}">{clean(text)}</div>', unsafe_allow_html=True)


def build_report(risk, confidence, age_days, symptoms, result):
    lines = [
        "NeoCare AI - screening report (not a diagnosis)",
        "",
        f"Baby's age: {age_days} day(s)",
        f"Image risk: {risk} ({confidence:.0%} confidence)",
        f"Urgency: {result['urgency']}",
        "Danger signs reported: " + (", ".join(DANGER_QUESTIONS[s]["en"] for s in symptoms) or "none"),
        "",
        "Advice: " + result["message"],
        "",
        "This is a screening aid only. It does not replace a doctor or a bilirubin blood test.",
    ]
    return "\n".join(lines)


# ---------- header ----------
top_left, top_right = st.columns([3, 2])
with top_right:
    choice = st.radio("Language / زبان", ["English", "اردو"], horizontal=True)
lang = "ur" if choice == "اردو" else "en"
t = TEXT[lang]
with top_left:
    pass

st.markdown(
    f'<div class="brand"><h1>NeoCare AI</h1><p>{clean(t["tagline"])}</p>'
    f'<span class="pill">{clean(t["pill"])}</span></div>',
    unsafe_allow_html=True)
st.caption(t["caption"])

# ---------- step 1: photo ----------
image, photo_ok = None, False
with st.container(border=True):
    step_title(1, t["step1"])
    with st.expander(t["how"], expanded=True):
        st.markdown(t["tips"])
    photo = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"])
    if photo is None:
        st.info(t["need_photo"])
    else:
        image = Image.open(photo)
        left, right = st.columns([1, 1])
        with left:
            st.image(image, use_container_width=True)
        with right:
            photo_ok, msg = check_quality(image)
            if photo_ok:
                st.success(t["photo_ok"])
            else:
                st.warning(msg[lang])

# ---------- step 2: details ----------
with st.container(border=True):
    step_title(2, t["step2"])
    age_days = st.number_input(t["age"], min_value=0, max_value=60, value=3, step=1)
    st.write(f"**{t['questions']}**")
    symptoms = [key for key, q in DANGER_QUESTIONS.items() if st.checkbox(q[lang], key=key)]
    if symptoms:
        st.error(t["danger_live"])

# ---------- check button ----------
if st.button(t["check"], type="primary", disabled=not photo_ok):
    try:
        with st.spinner("..."):
            risk, confidence = predict(image)
        st.session_state["inputs"] = (risk, confidence, int(age_days), list(symptoms))
        st.session_state["results"] = {}
    except Exception as e:
        st.session_state.pop("inputs", None)
        st.error(t["err_model"])
        print("Prediction error:", e)

# ---------- step 3: result ----------
if "inputs" in st.session_state:
    risk, confidence, age_used, symptoms_used = st.session_state["inputs"]
    cache = st.session_state.setdefault("results", {})
    if lang not in cache:
        try:
            with st.spinner("..."):
                cache[lang] = run_agent(risk, confidence, age_used, symptoms_used, lang)
        except Exception as e:
            st.error(t["err_model"])
            print("Agent error:", e)
    result = cache.get(lang)

    if result:
        labels = t["labels"]
        with st.container(border=True):
            step_title(3, t["step3"])
            urg = result["urgency"]
            st.markdown(
                f'<div class="result {urg}"><div class="label">{clean(t["urgency"])}</div>'
                f'<div class="title">{clean(labels[urg])}</div>'
                f'<div>{clean(result["message"])}</div></div>',
                unsafe_allow_html=True)

            st.write(f"**{t['risk']}**")
            scale = "".join(
                f'<div class="{"on-" + k if k == risk else ""}">{clean(labels[k])}</div>'
                for k in ("low", "unsure", "high"))
            st.markdown(f'<div class="scale">{scale}</div>', unsafe_allow_html=True)
            st.progress(float(min(max(confidence, 0.0), 1.0)))
            st.caption(f"{confidence:.0%} {t['confidence']}")

            st.write(f"**{t['advice']}**")
            cls = "advice urdu" if lang == "ur" else "advice"
            st.markdown(f'<div class="{cls}">{clean(result["explanation"])}</div>',
                        unsafe_allow_html=True)
            if result.get("sources"):
                st.caption(f"{t['sources']}: " + ", ".join(result["sources"]))

            st.download_button(t["report"],
                               build_report(risk, confidence, age_used, symptoms_used, result),
                               file_name="neocare_report.txt")

        with st.expander(t["ask"]):
            question = st.text_input(t["ask_box"])
            if question and st.button(t["ask_btn"]):
                try:
                    from guidance import ask_guidance
                    with st.spinner("..."):
                        ans = ask_guidance(question, lang, result["urgency"])
                    cls = "advice urdu" if lang == "ur" else "advice"
                    st.markdown(f'<div class="{cls}">{clean(ans["answer"])}</div>',
                                unsafe_allow_html=True)
                    if ans["sources"]:
                        st.caption(f"{t['sources']}: " + ", ".join(ans["sources"]))
                except Exception as e:
                    st.error(t["err_guidance"])
                    print("Guidance error:", e)

st.markdown(f'<div class="foot">{clean(t["footer"])}</div>', unsafe_allow_html=True)