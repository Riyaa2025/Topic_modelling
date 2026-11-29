"""Hidden Theme Finder - Streamlit topic modelling app.

Keep this file in the same folder as:
  lda_preprocess.py
  lda_model.gensim
  lda_model.gensim.expElogbeta.npy
  lda_dictionary.gensim
  lda_bigram_model.gensim
  topic_labels.json

Run:
  streamlit run app.py
"""

import html
import json
import re
from pathlib import Path

import numpy as np
import streamlit as st
from pypdf import PdfReader

BASE = Path(__file__).parent

# ---- Tunable thresholds (the model has 30 topics, so chance level is ~3%) ----
STRONG_PROB = 0.40      # top topic share for a confident result
STRONG_MARGIN = 0.10    # top topic must beat the runner-up by this much
WEAK_PROB = 0.28        # below this -> broad / mixed text
LOW_COVERAGE = 0.40     # share of words the model recognises; below = unfamiliar text
MIN_MATCHED = 8         # minimum recognised words to use the LDA result
OUTSIDE_PROB = 0.12     # top share must be below this ...
OUTSIDE_TOP3 = 0.30     # ... AND the top 3 together below this = outside the model's topics

# The 30 LDA topics are fine-grained, so closely related topics (for example
# two astronomy topics) split the probability and look "scattered". Topics are
# therefore also combined into broader theme groups, and the headline is the
# strongest group. The grouping below is our own reading of the topic labels.
GROUP_STRONG = 0.50     # top group share for a confident result
GROUP_MARGIN = 0.15     # ... and lead over the runner-up group
GROUP_WEAK = 0.35       # below this -> broad / mixed text

THEME_GROUPS = {
    "Astronomy & Space Science": [9, 16],
    "Physics & Materials": [0, 5, 14, 15, 23, 25],
    "Machine Learning & AI": [3, 7, 12],
    "Statistics & Probability": [13, 28],
    "Mathematics": [2, 11, 18, 20, 24, 26, 27, 29],
    "Computer Science & Systems": [1, 4, 6, 17, 19, 21, 22],
    "General Research & Methods": [8, 10],
}
GROUP_OF = {t: g for g, ts in THEME_GROUPS.items() for t in ts}

st.set_page_config(
    page_title="Hidden Theme Finder",
    layout="centered",
)


# -------------------- Extra themes (keyword check) --------------------
# The LDA model was trained on research abstracts, so it has no topic for
# modern AI, health, business or climate writing. This small keyword layer
# covers those subjects. Edit or add themes here - no retraining needed.
#
# A theme is detected when at least MIN_DISTINCT different terms appear and
# the terms appear at least MIN_HITS times in total.

# ---- EXTRA-START
EXTRA_THEMES = {
    "Artificial Intelligence & Agentic Systems": [
        "artificial intelligence", "ai", "llm", "large language model",
        "language model", "chatbot", "chatgpt", "gpt", "generative ai",
        "generative", "agentic", "ai agent", "autonomous agent",
        "foundation model", "copilot", "prompt", "hallucination",
        "openai", "anthropic", "autonomous system",
    ],
    "Health & Medicine": [
        "patient", "clinical", "hospital", "treatment", "therapy",
        "symptom", "vaccine", "doctor", "healthcare", "health care",
        "medicine", "diagnosis", "public health", "mental health",
        "clinician", "drug",
    ],
    "Business & Economy": [
        "market", "revenue", "company", "investor", "startup", "profit",
        "economy", "inflation", "customer", "supply chain", "stock",
        "business", "industry", "consumer", "investment",
    ],
    "Climate & Environment": [
        "climate", "emission", "carbon", "renewable", "global warming",
        "sustainability", "pollution", "fossil fuel", "greenhouse gas",
        "solar", "biodiversity", "deforestation", "climate change",
    ],
    "Love & Relationships": [
        "love", "romantic", "romance", "relationship", "attraction",
        "affection", "passion", "partner", "marriage", "friendship",
        "intimacy", "desire", "lust", "attachment", "devotion",
        "companionship", "dating", "couple", "oxytocin", "dopamine",
    ],
    "Psychology & Emotions": [
        "emotion", "feeling", "anxiety", "stress", "happiness", "mindset",
        "motivation", "habit", "mood", "depression", "self-esteem",
        "personality", "psychologist", "resilience", "wellbeing",
    ],
    "Education & Learning": [
        "student", "teacher", "school", "classroom", "curriculum", "exam",
        "education", "college", "lesson", "teaching", "tuition", "scholar",
    ],
    "Sports & Games": [
        "team", "player", "tournament", "coach", "league", "season",
        "championship", "football", "cricket", "athlete", "stadium",
        "tennis", "olympic", "referee",
    ],
    "Food & Cooking": [
        "recipe", "cook", "ingredient", "flavor", "flavour", "kitchen",
        "dish", "meal", "restaurant", "taste", "baking", "cuisine", "chef",
    ],
    "Travel & Places": [
        "travel", "tourist", "destination", "hotel", "trip", "flight",
        "journey", "beach", "sightseeing", "itinerary", "visa", "passport",
    ],
    "Politics & Society": [
        "government", "election", "policy", "president", "parliament",
        "vote", "democracy", "law", "court", "minister", "citizen",
        "protest", "political",
    ],
    "Arts & Culture": [
        "art", "music", "film", "painting", "poetry", "novel", "culture",
        "artist", "museum", "literature", "poet", "theatre", "cinema",
    ],
}

MIN_DISTINCT = 3
MIN_HITS = 4

_EXTRA_PATTERNS = {
    theme: [
        (term, re.compile(r"\b" + re.escape(term) + r"s?\b"))
        for term in terms
    ]
    for theme, terms in EXTRA_THEMES.items()
}


def detect_extra_theme(text):
    """Return the best keyword-matched extra theme, or None."""
    lowered = text.lower()
    best = None

    for theme, patterns in _EXTRA_PATTERNS.items():
        found = {}
        for term, pattern in patterns:
            count = len(pattern.findall(lowered))
            if count:
                found[term] = count

        distinct = len(found)
        hits = sum(found.values())

        if distinct >= MIN_DISTINCT and hits >= MIN_HITS:
            candidate = {
                "name": theme,
                "distinct": distinct,
                "hits": hits,
                "terms": sorted(found, key=found.get, reverse=True),
            }
            if best is None or (distinct, hits) > (best["distinct"], best["hits"]):
                best = candidate

    return best
# ---- EXTRA-END


# -------------------- Styling --------------------
# Plain, document-like look: white page, one blue accent, one typeface,
# sentence-case labels and square corners.

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root {
  --ink: #1f2933;
  --muted: #5f6b7a;
  --line: #d5dbe3;
  --track: #e6eaf0;
  --panel: #f4f6f9;
  --accent: #1f3f73;
  --accent-dark: #162f57;
  --good: #2b6a44;
  --caution: #8a5a00;
}
html, body, [class*="css"], .stApp, textarea, button {
  font-family: 'IBM Plex Sans', 'Segoe UI', Arial, sans-serif;
}
.stApp {background: #ffffff; color: var(--ink);}
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {max-width: 760px; padding-top: 2.4rem; padding-bottom: 3rem;}

/* Header */
h1.title {font-weight: 600; font-size: 1.85rem; letter-spacing: 0;
          margin: 0 0 .35rem 0; color: var(--accent);}
p.sub {color: var(--muted); margin: 0 0 1.6rem 0; font-size: 1rem;
       padding-bottom: 1.1rem; border-bottom: 1px solid var(--line);}

/* Tabs, input and button */
.stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {padding: .5rem 0; font-size: .98rem; color: var(--muted);}
.stTabs [data-baseweb="tab"][aria-selected="true"] {color: var(--accent); font-weight: 600;}
.stTabs [data-baseweb="tab-highlight"] {background-color: var(--accent);}
.stTabs [data-baseweb="tab-border"] {background-color: var(--line);}
textarea {background: #fff !important; border-radius: 3px !important;
          border: 1px solid #b9c2cd !important; color: var(--ink) !important;}
textarea:focus {border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important;}
[data-testid="stFileUploaderDropzone"] {background: var(--panel); border: 1px dashed #b9c2cd; border-radius: 3px;}
.stButton > button {background: var(--accent); color: #fff; border: 0;
                    border-radius: 3px; padding: .5rem 1.4rem; font-weight: 500;}
.stButton > button:hover {background: var(--accent-dark); color: #fff;}
.stButton > button:focus-visible {outline: 2px solid var(--accent); outline-offset: 2px;}

/* Result */
.result {margin-top: 2rem; padding-top: 1.1rem; border-top: 3px solid var(--accent);}
.kicker {font-size: .88rem; font-weight: 600; color: var(--muted);
         text-transform: none; letter-spacing: 0;}
.theme {font-size: 1.9rem; font-weight: 600; line-height: 1.2;
        margin: .3rem 0 .35rem 0; color: var(--ink);}
.theme.unsure {color: var(--muted);}
.pct {color: var(--muted); margin-bottom: 1.5rem; font-size: 1rem;}

.badge {display: inline-block; margin-left: .8rem; font-size: .88rem;
        font-weight: 500; color: var(--muted); vertical-align: baseline;}
.badge::before {content: ""; display: inline-block; width: .55rem; height: .55rem;
                margin-right: .4rem; background: var(--muted);}
.badge.strong {color: var(--good);}   .badge.strong::before {background: var(--good);}
.badge.moderate {color: var(--caution);} .badge.moderate::before {background: var(--caution);}
.badge.keyword {color: var(--accent);} .badge.keyword::before {background: var(--accent);}

.row {display: flex; align-items: center; gap: 1rem;
      padding: .5rem 0; border-bottom: 1px solid var(--track); font-size: .96rem;}
.row .name {width: 15rem; color: var(--ink);}
.row .bar {flex: 1; height: 8px; background: var(--track); overflow: hidden;}
.row .bar > div {height: 100%; background: var(--accent);}
.row .val {width: 3rem; text-align: right; color: var(--ink);
           font-variant-numeric: tabular-nums;}

.chips {margin-top: .4rem; line-height: 1.7;}
.chip {display: inline; color: var(--ink); margin: 0; padding: 0;
       background: none; border: 0; font-size: .98rem;}
.chip:not(:last-child)::after {content: ", ";}

.warn {background: var(--panel); border-left: 3px solid var(--accent);
       color: var(--ink); padding: .65rem .9rem;
       font-size: .92rem; margin-top: 1.2rem;}
.note {color: var(--muted); font-size: .9rem; margin-top: 1rem; line-height: 1.5;}
.stats {color: var(--muted); font-size: .88rem; margin-top: 1.3rem;}
.foot {color: var(--muted); font-size: .85rem; margin-top: 2.6rem;
       padding-top: .9rem; border-top: 1px solid var(--line);}
</style>
""",
    unsafe_allow_html=True,
)


# -------------------- Load saved files --------------------

@st.cache_resource(show_spinner="Loading topic model...")
def load_model():
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel, Phrases

    required_files = [
        "lda_model.gensim",
        "lda_dictionary.gensim",
        "lda_bigram_model.gensim",
        "topic_labels.json",
        "lda_preprocess.py",
    ]

    missing = [
        filename for filename in required_files
        if not (BASE / filename).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required file(s): " + ", ".join(missing)
        )

    from lda_preprocess import lemmatize_texts

    with open(BASE / "topic_labels.json", encoding="utf-8") as f:
        labels = {int(k): v for k, v in json.load(f).items()}

    model = LdaModel.load(str(BASE / "lda_model.gensim"))
    dictionary = Dictionary.load(str(BASE / "lda_dictionary.gensim"))
    bigram = Phrases.load(str(BASE / "lda_bigram_model.gensim"))

    # Normalised topic-word distributions, used to explain results.
    # Built from expElogbeta (saved in lda_model.gensim.expElogbeta.npy)
    # rather than model.get_topics(), which needs the missing .state file.
    beta = np.asarray(model.expElogbeta)  # shape: (num_topics, vocab_size)
    topic_word = beta / beta.sum(axis=1, keepdims=True)

    return model, dictionary, bigram, lemmatize_texts, labels, topic_word


# -------------------- Read PDF --------------------

def read_pdf(file):
    reader = PdfReader(file)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages), len(pages)


# -------------------- Analyse text --------------------

def analyse(text):
    model, dictionary, bigram, lemmatize_texts, labels, topic_word = load_model()

    extra = detect_extra_theme(text)

    empty = {
        "dist": [],
        "words": [],
        "groups": [],
        "matched": 0,
        "coverage": 0.0,
        "labels": labels,
        "extra": extra,
        "recognised": [],
        "topic_words": {},
    }

    processed = lemmatize_texts([text])

    if not processed or not processed[0]:
        return empty

    tokens = bigram[processed[0]]
    bow = dictionary.doc2bow(tokens)

    if not bow:
        return empty

    distribution = sorted(
        model.get_document_topics(bow, minimum_probability=0),
        key=lambda item: item[1],
        reverse=True,
    )

    matched = sum(count for _, count in bow)
    total_tokens = max(len(tokens), 1)
    coverage = matched / total_tokens

    def keywords_for(topic_ids, n=8):
        """Words in the text that most strongly point to a given topic.

        Score = how often the word appears x how specific it is to the topic
        (its share of that word's weight across all topics). This favours
        words that distinguish the topic over generic frequent words.
        """
        ids = [word_id for word_id, _ in bow]
        counts = {word_id: count for word_id, count in bow}
        column_sums = topic_word[:, ids].sum(axis=0)
        specificity = topic_word[list(topic_ids)][:, ids].sum(axis=0) / np.maximum(column_sums, 1e-12)
        scores = {
            word_id: counts[word_id] * float(spec)
            for word_id, spec in zip(ids, specificity)
        }
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [dictionary[word_id] for word_id in ranked[:n]]

    # Combine related topics into broader theme groups.
    group_total = {}
    group_members = {}
    for topic_id, prob in distribution:
        group = GROUP_OF.get(topic_id, "General Research & Methods")
        group_total[group] = group_total.get(group, 0.0) + float(prob)
        group_members.setdefault(group, []).append((topic_id, float(prob)))
    groups = sorted(group_total.items(), key=lambda item: item[1], reverse=True)
    top_group = groups[0][0]

    # For the "how the model read this text" panel.
    recognised = sorted(bow, key=lambda item: item[1], reverse=True)[:20]
    recognised = [(dictionary[word_id], count) for word_id, count in recognised]

    topic_words = {}
    for topic_id, _ in distribution[:3]:
        top_ids = np.argsort(topic_word[topic_id])[::-1][:10]
        topic_words[topic_id] = [dictionary[int(i)] for i in top_ids]

    return {
        "dist": [(topic, float(prob)) for topic, prob in distribution],
        "words": keywords_for(THEME_GROUPS[top_group]),
        "groups": groups,
        "matched": matched,
        "coverage": coverage,
        "labels": labels,
        "extra": extra,
        "recognised": recognised,
        "topic_words": topic_words,
    }


def assess(res):
    """Decide how much to trust the result: 'strong', 'moderate' or 'weak'.

    Judged on the theme groups (combined topics), not single topics."""
    groups = res["groups"]
    top_prob = groups[0][1]
    margin = top_prob - groups[1][1] if len(groups) > 1 else top_prob

    if top_prob >= GROUP_STRONG and margin >= GROUP_MARGIN:
        level = "strong"
    elif top_prob >= GROUP_WEAK:
        level = "moderate"
    else:
        level = "weak"

    unfamiliar = res["coverage"] < LOW_COVERAGE

    # Text full of words the model doesn't know can't be trusted as much.
    if unfamiliar and level == "strong":
        level = "moderate"
    elif unfamiliar and level == "moderate":
        level = "weak"

    return level, unfamiliar


# -------------------- Display helpers --------------------

def rows_html(distribution, theme_name, limit=3):
    shown = [
        (topic, probability)
        for topic, probability in distribution[:limit]
        if probability >= 0.03
    ]
    out = ""
    for topic, probability in shown:
        label = html.escape(theme_name(topic))
        width = max(0, min(100, probability * 100))
        out += (
            '<div class="row">'
            f'<span class="name">{label}</span>'
            '<span class="bar">'
            f'<div style="width:{width:.1f}%"></div>'
            '</span>'
            f'<span class="val">{probability:.0%}</span>'
            '</div>'
        )
    return out


def bars_html(pairs, limit=3, floor=0.05):
    out = ""
    for label, probability in [p for p in pairs if p[1] >= floor][:limit]:
        width = max(0, min(100, probability * 100))
        out += (
            '<div class="row">'
            f'<span class="name">{html.escape(label)}</span>'
            '<span class="bar">'
            f'<div style="width:{width:.1f}%"></div>'
            '</span>'
            f'<span class="val">{probability:.0%}</span>'
            '</div>'
        )
    return out


def chips_html(words):
    return '<div class="chips">' + "".join(
        f'<span class="chip">{html.escape(word.replace("_", " "))}</span>'
        for word in words
    ) + "</div>"


# -------------------- Display results --------------------

def show_result(res):
    if res is None:
        st.warning("Could not analyse this text.")
        return

    extra = res.get("extra")
    labels = res["labels"]
    dist = res["dist"]
    has_lda = bool(dist) and res["matched"] >= MIN_MATCHED

    if has_lda:
        level, unfamiliar = assess(res)
    else:
        level, unfamiliar = "weak", True

    # Use the keyword theme only when the topic model has no usable answer
    # ("weak"). If the model already points to a theme (even tentatively),
    # trust the model: passing mentions of a keyword must not override it.
    use_extra = extra is not None and (not has_lda or level == "weak")

    if not has_lda and not use_extra:
        st.markdown(
            """
            <div class="result">
              <div class="theme unsure">Not enough to go on</div>
              <div class="note">
                Too few words matched the model's vocabulary.
                Try a longer passage with more relevant content.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    def theme_name(topic):
        return labels.get(topic, f"Topic {topic}")

    # ================= Keyword-based theme =================
    if use_extra:
        name = html.escape(extra["name"])
        output = (
            '<div class="result">'
            '<div class="kicker">Main theme'
            '<span class="badge keyword">Keyword match</span></div>'
            f'<div class="theme">{name}</div>'
            f'<div class="pct">Found {extra["hits"]} mentions of '
            f'{extra["distinct"]} different theme-related terms</div>'
            '<div class="kicker" style="margin-top:1.4rem">'
            'Words that point to it</div>'
            + chips_html(extra["terms"][:8])
        )

        if has_lda:
            output += (
                '<div class="kicker" style="margin-top:1.4rem;'
                'margin-bottom:.3rem">Closest research topics '
                '(topic model)</div>'
                + rows_html(dist, theme_name)
            )

        output += (
            '<div class="note">The topic model was trained on research-paper '
            'abstracts and has no topic for this subject, so the main theme '
            'above comes from a keyword check instead. The research topics '
            'listed are the nearest ones the model knows.</div>'
        )

    # ================= LDA-based theme =================
    else:
        top_topic, topic_probability = dist[0]
        group_name, top_probability = res["groups"][0]
        top_name = html.escape(group_name)
        top3_total = sum(p for _, p in dist[:3])
        outside = topic_probability < OUTSIDE_PROB and top3_total < OUTSIDE_TOP3

        if level == "strong":
            kicker, badge, badge_class = "Main theme", "Confident", "strong"
            sub = f"{top_probability:.0%} of this text's topic mix"
            rows_title = "Theme breakdown"
        elif level == "moderate":
            kicker, badge, badge_class = "Likely theme", "Tentative", "moderate"
            sub = f"{top_probability:.0%} of this text's topic mix"
            rows_title = "Theme breakdown"
        elif outside:
            kicker, badge, badge_class = "Result", "Weak match", "moderate"
            top_name = "Outside the model's topics"
            sub = (
                "No topic in the model fits this text well. The nearest "
                "research topics are listed below, but treat them as weak "
                "matches."
            )
            rows_title = "Nearest research topics"
        else:
            kicker, badge, badge_class = "Closest theme", "Broad text", "moderate"
            sub = (
                f"{top_probability:.0%} of this text's topic mix, "
                "spread across several themes"
            )
            rows_title = "Theme breakdown"

        if outside:
            main_rows = rows_html(dist, theme_name)
            specific = ""
        else:
            main_rows = bars_html(res["groups"])
            members = [
                (topic, prob) for topic, prob in dist
                if GROUP_OF.get(topic) == group_name and prob >= 0.03
            ]
            specific = (
                '<div class="kicker" style="margin-top:1.4rem;'
                'margin-bottom:.3rem">'
                f'Specific topics inside {top_name}</div>'
                + rows_html(members, theme_name, limit=5)
            )

        output = (
            '<div class="result">'
            f'<div class="kicker">{kicker}'
            f'<span class="badge {badge_class}">{badge}</span></div>'
            f'<div class="theme">{top_name}</div>'
            f'<div class="pct">{sub}</div>'
            f'<div class="kicker" style="margin-bottom:.3rem">{rows_title}</div>'
            + main_rows
            + specific
            + '<div class="kicker" style="margin-top:1.6rem">'
            f'Words in your text that point to "{html.escape(group_name)}"</div>'
            + chips_html(res["words"])
        )

        if unfamiliar:
            output += (
                '<div class="warn"><b>This text may be outside what the model '
                'knows.</b> The model learned from research-paper abstracts, '
                'and only about '
                f'{res["coverage"]:.0%} of your words were in its vocabulary. '
                'A theme is still shown because the model always picks the '
                'nearest of its known topics, even when none fits well.</div>'
            )
        elif outside:
            output += (
                '<div class="note">Tip: to recognise this kind of subject, '
                'add a theme with its keywords to EXTRA_THEMES in '
                'app.py.</div>'
            )
        elif level == "weak":
            output += (
                '<div class="note">This text touches several themes, so no '
                'single one dominates. The related themes above give the '
                'fuller picture.</div>'
            )
        elif level == "moderate":
            output += (
                '<div class="note">The top topic leads, but not by a wide '
                'margin. Treat this as a rough indication.</div>'
            )

        if res["matched"] < 60:
            output += (
                '<div class="note">This is a short text, so the result is '
                'less reliable.</div>'
            )

    if has_lda:
        output += (
            f'<div class="stats">{res["matched"]} words recognised by the '
            f'topic model ({res["coverage"]:.0%} of the text)</div>'
        )

    output += (
        '<div class="note">Topic-model themes come from an unsupervised model '
        'trained on research abstracts. Percentages are model estimates, not '
        'a measure of accuracy. Topic names were assigned by hand.</div>'
        '</div>'
    )

    st.markdown(output, unsafe_allow_html=True)

    if has_lda:
        with st.expander("How the topic model read this text"):
            st.write(
                f"{res['matched']} words were found in the model's "
                f"vocabulary ({res['coverage']:.0%} of the text)."
            )
            st.write(
                "Most frequent recognised words: "
                + ", ".join(
                    f"{word.replace('_', ' ')} ({count})"
                    for word, count in res["recognised"]
                )
            )
            for topic_id, probability in dist[:3]:
                st.write(
                    f"**{theme_name(topic_id)}** ({probability:.0%}) - "
                    "this topic's top words: "
                    + ", ".join(
                        w.replace("_", " ")
                        for w in res["topic_words"].get(topic_id, [])
                    )
                )


# -------------------- App interface --------------------

st.markdown(
    '<h1 class="title">Hidden Theme Finder</h1>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="sub">Find the main themes in a passage, abstract or PDF.</p>',
    unsafe_allow_html=True,
)

tab_text, tab_pdf = st.tabs(["Paste text", "Upload PDF"])

result = None
error = None
pdf_info = None

with tab_text:
    text_input = st.text_area(
        "Text",
        height=220,
        label_visibility="collapsed",
        placeholder="Paste an abstract, article section, or passage...",
        key="text_input",
    )

    if st.button("Find theme", key="go_text"):
        if len(text_input.split()) < 20:
            error = "Please enter at least 20 words."
        else:
            try:
                with st.spinner("Analysing text..."):
                    result = analyse(text_input)
            except FileNotFoundError as exc:
                error = str(exc)
            except Exception as exc:
                error = f"Could not analyse this text: {exc}"

with tab_pdf:
    pdf_file = st.file_uploader(
        "Upload a text-based PDF",
        type=["pdf"],
        label_visibility="collapsed",
        key="pdf_input",
    )
    st.caption("Text-based PDFs only. Scanned or image-only PDFs can't be read.")

    if st.button("Find theme", key="go_pdf"):
        if pdf_file is None:
            error = "Please upload a PDF first."
        else:
            try:
                with st.spinner("Reading and analysing PDF..."):
                    pdf_text, page_count = read_pdf(pdf_file)

                    if len(pdf_text.split()) < 20:
                        error = (
                            "Not enough readable text was extracted. "
                            "This PDF may be scanned or image-based."
                        )
                    else:
                        result = analyse(pdf_text)
                        pdf_info = f"{pdf_file.name}: {page_count} page(s) read"

            except FileNotFoundError as exc:
                error = str(exc)
            except Exception:
                error = (
                    "This PDF could not be read. Try another "
                    "text-based PDF."
                )

if error:
    st.warning(error)

if pdf_info:
    st.caption(pdf_info)

if result is not None:
    show_result(result)

st.markdown(
    '<div class="foot">Themes come from a topic model (Latent Dirichlet '
    'Allocation, 30 topics) trained on research-paper abstracts.</div>',
    unsafe_allow_html=True,
)
