
"""Hidden Theme Finder - Streamlit topic modelling app.

Keep this file in the same folder as:
  lda_preprocess.py
  lda_model.gensim
  lda_dictionary.gensim
  lda_bigram_model.gensim
  topic_labels.json

Run:
  streamlit run app.py
"""

import html
import json
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

BASE = Path(__file__).parent

st.set_page_config(
    page_title="Hidden Theme Finder",
    page_icon="🔎",
    layout="centered",
)


# -------------------- Styling --------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');
#MainMenu, footer, header [data-testid="stToolbar"] {visibility: hidden;}
.block-container {max-width: 720px; padding-top: 3.2rem;}
h1.title {font-family: 'Newsreader', Georgia, serif; font-weight: 600;
          font-size: 2.5rem; letter-spacing: -0.01em;
          margin: 0 0 .2rem 0; color: #26231f;}
p.sub {color: #6f685d; margin: 0 0 1.8rem 0; font-size: 1.05rem;}
.stTabs [data-baseweb="tab-list"] {gap: 1.4rem; border-bottom: 1px solid #e4ded2;}
.stTabs [data-baseweb="tab"] {padding: .4rem 0; font-size: 1rem;}
.stButton > button {background: #b4532a; color: #fff; border: 0;
                    border-radius: 6px; padding: .55rem 1.4rem;
                    font-weight: 500;}
.stButton > button:hover {background: #99441f; color: #fff;}
textarea {background: #fff !important; border-radius: 8px !important;}
[data-testid="stFileUploaderDropzone"] {background: #fff; border-radius: 8px;}
.result {margin-top: 2rem; padding-top: 1.6rem; border-top: 1px solid #e4ded2;}
.kicker {text-transform: uppercase; letter-spacing: .09em;
         font-size: .75rem; color: #8a8174;}
.theme {font-family: 'Newsreader', Georgia, serif; font-size: 2.3rem;
        font-weight: 600; line-height: 1.15; margin: .2rem 0 .3rem 0;
        color: #26231f;}
.pct {color: #6f685d; margin-bottom: 1.4rem;}
.row {display: flex; align-items: center; gap: .9rem;
      margin: .45rem 0; font-size: .95rem;}
.row .name {width: 14.5rem; color: #3b362f;}
.row .bar {flex: 1; height: 7px; background: #ece6da;
           border-radius: 4px; overflow: hidden;}
.row .bar > div {height: 100%; background: #b4532a; border-radius: 4px;}
.row .val {width: 3rem; text-align: right; color: #6f685d;
           font-variant-numeric: tabular-nums;}
.chips {margin-top: .5rem;}
.chip {display: inline-block; background: #f1ede5; border: 1px solid #e4ded2;
       color: #3b362f; padding: .15rem .65rem; border-radius: 999px;
       margin: 0 .35rem .4rem 0; font-size: .9rem;}
.note {color: #6f685d; font-size: .92rem; margin-top: 1rem;}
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

    return model, dictionary, bigram, lemmatize_texts, labels


# -------------------- Read PDF --------------------

def read_pdf(file):
    reader = PdfReader(file)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages), len(pages)


# -------------------- Analyse text --------------------

def analyse(text):
    model, dictionary, bigram, lemmatize_texts, labels = load_model()

    processed = lemmatize_texts([text])

    if not processed or not processed[0]:
        return None

    tokens = bigram[processed[0]]
    bow = dictionary.doc2bow(tokens)

    if not bow:
        return None

    distribution = sorted(
        model.get_document_topics(bow, minimum_probability=0),
        key=lambda item: item[1],
        reverse=True,
    )

    topic_id = distribution[0][0]
    topic_weights = model.expElogbeta[topic_id]

    # Rank vocabulary terms in the input by their association
    # with the dominant topic.
    input_ids = {word_id for word_id, _ in bow}
    ranked_ids = sorted(
        input_ids,
        key=lambda word_id: -topic_weights[word_id],
    )

    words = [dictionary[word_id] for word_id in ranked_ids[:8]]
    matched = sum(count for _, count in bow)

    return {
        "dist": [(topic, float(prob)) for topic, prob in distribution],
        "words": words,
        "matched": matched,
        "labels": labels,
    }


# -------------------- Display results --------------------

def show_result(res):
    if res is None or res["matched"] < 8:
        st.markdown(
            """
            <div class="result">
              <div class="theme">Not enough to go on</div>
              <div class="note">
                Too few words matched the model's vocabulary.
                Try a longer passage with more relevant content.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    distribution = res["dist"]
    top_topic, top_probability = distribution[0]
    labels = res["labels"]

    def theme_name(topic):
        return labels.get(topic, f"Topic {topic}")

    name = html.escape(theme_name(top_topic))

    others = [
        (topic, probability)
        for topic, probability in distribution[1:4]
        if probability >= 0.05
    ]

    output = (
        '<div class="result">'
        '<div class="kicker">Main theme</div>'
        f'<div class="theme">{name}</div>'
        f'<div class="pct">{top_probability:.1%} topic probability</div>'
    )

    for topic, probability in [(top_topic, top_probability)] + others:
        label = html.escape(theme_name(topic))
        width = max(0, min(100, probability * 100))

        output += (
            '<div class="row">'
            f'<span class="name">{label}</span>'
            '<span class="bar">'
            f'<div style="width:{width:.1f}%"></div>'
            '</span>'
            f'<span class="val">{probability:.0%}</span>'
            '</div>'
        )

    output += (
        '<div class="kicker" style="margin-top:1.6rem">'
        'Words that point to it</div><div class="chips">'
    )

    output += "".join(
        f'<span class="chip">{html.escape(word.replace("_", " "))}</span>'
        for word in res["words"]
    )

    output += "</div>"

    if top_probability < 0.40:
        output += (
            '<div class="note">No single topic strongly dominates. '
            'This text may relate to several topics.</div>'
        )
    elif res["matched"] < 60:
        output += (
            '<div class="note">This is a short text, so treat the '
            'result as a rough indication.</div>'
        )

    output += (
        '<div class="note">Topic probabilities are model estimates, '
        'not verified measures of meaning. Results depend on the '
        'documents used to train the model.</div>'
        '</div>'
    )

    st.markdown(output, unsafe_allow_html=True)


# -------------------- App interface --------------------

st.markdown(
    '<h1 class="title">Hidden Theme Finder</h1>',
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="sub">Explore the main themes in an article, passage, or PDF.</p>',
    unsafe_allow_html=True,
)

tab_text, tab_pdf = st.tabs(["Paste text", "Upload PDF"])

result = None
error = None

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

                        if result is not None:
                            st.caption(f"Read {page_count} PDF page(s).")

            except FileNotFoundError as exc:
                error = str(exc)
            except Exception:
                error = (
                    "This PDF could not be read. Try another "
                    "text-based PDF."
                )

if error:
    st.warning(error)

if result is not None:
    show_result(result)
