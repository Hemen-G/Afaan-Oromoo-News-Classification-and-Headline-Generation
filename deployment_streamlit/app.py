
import streamlit as st
import html
import time
import torch
from huggingface_hub import login
from classifier import load_classifier, classify_article
from transformers import NllbTokenizer, AutoModelForSeq2SeqLM


# =========================================================
# MODEL SETTINGS
# =========================================================
login(token=st.secrets["HF_TOKEN"])
GENERATOR_REPO = (
    "afaan-oromoo-nlp/"
    "afaan-oromoo-news-classifier-and-Headline-generator"
)

DEVICE = torch.device("cpu")


# =========================================================
# LOAD CLASSIFIER
# =========================================================

@st.cache_resource(show_spinner="Loading AfriBERTa classifier...")
def get_classifier():
    return load_classifier()


# =========================================================
# LOAD HEADLINE GENERATOR
# =========================================================

@st.cache_resource(show_spinner="Loading NLLB headline generator...")
def load_generator():

    tokenizer = NllbTokenizer.from_pretrained(
        GENERATOR_REPO,
        subfolder="headline_generation"
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        GENERATOR_REPO,
        subfolder="headline_generation"
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


# =========================================================
# GENERATE HEADLINE
# =========================================================

def generate_headline(article_text, tokenizer, model):

    if not article_text.strip():
        raise ValueError("Please enter a news article first.")

    tokenizer.src_lang = "gaz_Latn"

    target_lang_id = 256135

    inputs = tokenizer(
        article_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        generated_ids = model.generate(
            **inputs,
            forced_bos_token_id=target_lang_id,
            max_new_tokens=64,
            num_beams=4,
            early_stopping=True
        )

    headline = tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0].strip()

    return headline


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="Afaan Oromoo NLP",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# TRANSLATIONS
# =========================================================

translations = {

    "English": {

        "home": "Home",
        "about": "About",
        "features": "Features",
        "help": "Help",
        "language": "Language",

        "welcome": "Welcome to Afaan Oromoo AI News Platform",
        "tagline": "AI for Afaan Oromoo News",
        "subtitle": "AI-powered news analysis for Afaan Oromoo.",

        "input_title": "News Article Input",
        "input_desc": "Enter your article once to classify it and generate a headline.",
        "paste": "Paste your news article here",
        "placeholder": "Paste an Afaan Oromoo news article here...",

        "classification": "News Classification",
        "classification_desc": "Automatically identify the category of an Afaan Oromoo news article.",
        "classify": "Analyze Article",

        "generation": "Headline Generation",
        "generation_desc": "Generate a short and meaningful headline from a news article.",
        "generate": "Generate Headline",

        "analyze": "Analyze News",
        "analyzing": "Analyzing article and generating headline...",

        "result": "Analysis Results",
        "category": "Predicted Category",
        "confidence": "Confidence",
        "probabilities": "Category Probabilities",
        "chunks": "Article Chunks Processed",
        "generated": "Generated Headline",

        "about_title": "About Our Project",
        "about_text": "Afaan Oromoo NLP is an AI-powered platform developed to support Afaan Oromoo news processing using Natural Language Processing and deep learning.",

        "tech": "Technologies Used",
        "afriberta_desc": "Deep learning model for Afaan Oromoo news classification.",
        "nllb_desc": "Sequence-to-sequence model for Afaan Oromoo headline generation.",
        "streamlit_desc": "Python framework used to build this interactive web application.",

        "features_title": "Platform Features",
        "benefits": "Key Benefits",
        "benefit1": "Automatic news categorization",
        "benefit2": "Headline generation",
        "benefit3": "Afaan Oromoo language support",
        "benefit4": "AI-powered news processing",

        "steps_title": "Step-by-Step Instructions",
        "help1": "Open the Home page.",
        "help2": "Paste your Afaan Oromoo news article into the shared input area.",
        "help3": "Click Analyze News to run both AI models.",
        "help4": "View the predicted category and generated headline below.",
        "help_note": "For better results, provide a clear and complete news article.",

        "categories_title": "Available Classification Categories",
        "categories": [
            "Business",
            "Health",
            "Politics",
            "Sports",
            "Technology"
        ],

        "footer_project": "ASTU NLP Project",
        "footer_location": "Ethiopia",

        "empty_error": "Please enter a news article first.",
        "classifier_error": "Classification failed",
        "generator_error": "Headline generation failed",
        "processing_time": "Total processing time"
    },


    "Afaan Oromoo": {

        "home": "Mana",
        "about": "Waa'ee",
        "features": "Amaloota",
        "help": "Gargaarsa",
        "language": "Afaan",

        "welcome": "Baga Nagaan Gara Afaan Oromoo AI News Platform Dhuftan",
        "tagline": "AI Oduu Afaan Oromoo",
        "subtitle": "Oduu Afaan Oromoo AI'n xiinxaluuf.",

        "input_title": "Galmee Oduu",
        "input_desc": "Oduu kee yeroo tokko galchi; ramaduu fi mata-duree uumuuf fayyadami.",
        "paste": "Oduu kee asitti maxxansi",
        "placeholder": "Oduu Afaan Oromoo asitti maxxansi...",

        "classification": "Ramaddii Oduu",
        "classification_desc": "Ramaddii oduu Afaan Oromoo ofumaan adda baasa.",
        "classify": "Oduu Xiinxali",

        "generation": "Mata-duree Oduu",
        "generation_desc": "Oduu irraa mata-duree gabaabaa fi hiika qabu uuma.",
        "generate": "Mata-duree Uumi",

        "analyze": "Oduu Xiinxali",
        "analyzing": "Oduu xiinxalaa fi mata-duree uumaa...",

        "result": "Bu'aa Xiinxalaa",
        "category": "Ramaddii tilmaamame",
        "confidence": "Amantaa",
        "probabilities": "Carraa Ramaddii",
        "chunks": "Kutaa Oduu Xiinxalame",
        "generated": "Mata-duree Uumame",

        "about_title": "Waa'ee Pirojektii Keenya",
        "about_text": "Afaan Oromoo NLP pirojektii AI fayyadamuun oduu Afaan Oromoo xiinxaluuf qophaa'e dha.",

        "tech": "Teeknooloojiiwwan Fayyadamne",
        "afriberta_desc": "Moodeela barumsa gadi fagoo oduu Afaan Oromoo ramaduuf fayyadamu.",
        "nllb_desc": "Moodeela oduu irraa mata-duree Afaan Oromoo uumu.",
        "streamlit_desc": "Appii kana ijaaruuf framework Python fayyadamne.",

        "features_title": "Amaloota Platformii",
        "benefits": "Faayidaawwan",
        "benefit1": "Ramaddii oduu ofumaan",
        "benefit2": "Mata-duree oduu uumuu",
        "benefit3": "Deeggarsa Afaan Oromoo",
        "benefit4": "Xiinxala oduu AI'n",

        "steps_title": "Qajeelfama Tartiiba Tartiibaan",
        "help1": "Fuula Mana bani.",
        "help2": "Oduu Afaan Oromoo kee bakka galchitu keessatti maxxansi.",
        "help3": "Moodeelota AI lamaan hojjechiisuuf Oduu Xiinxali cuqaasi.",
        "help4": "Ramaddii tilmaamamee fi mata-duree uumame ilaali.",
        "help_note": "Bu'aa gaarii argachuuf oduu guutuu fi ifa ta'e galchi.",

        "categories_title": "Ramaddii Oduu Fayyadamnu",
        "categories": [
            "Daldala",
            "Fayyaa",
            "Siyaasa",
            "Ispoortii",
            "Teeknooloojii"
        ],

        "footer_project": "Pirojektii NLP ASTU",
        "footer_location": "Itoophiyaa",

        "empty_error": "Maaloo jalqaba oduu galchi.",
        "classifier_error": "Ramaduun hin milkoofne",
        "generator_error": "Mata-duree uumuu hin milkoofne",
        "processing_time": "Yeroo waliigalaa"
    },


    "Amharic": {

        "home": "መነሻ",
        "about": "ስለ ፕሮጀክቱ",
        "features": "ባህሪያት",
        "help": "እገዛ",
        "language": "ቋንቋ",

        "welcome": "ወደ አፋን ኦሮሞ ኤ/አይ ዜና ፕላትፎርም እንኳን በደህና መጡ",
        "tagline": "AI ለአፋን ኦሮሞ ዜና",
        "subtitle": "ለአፋን ኦሮሞ ዜና በAI የተደገፈ ትንተና።",

        "input_title": "የዜና ጽሑፍ",
        "input_desc": "ጽሑፉን አንድ ጊዜ ያስገቡና ምደባ እና ርዕስ ማመንጨት ያድርጉ።",
        "paste": "የዜና ጽሑፍዎን እዚህ ያስገቡ",
        "placeholder": "የአፋን ኦሮሞ ዜናዎን እዚህ ያስገቡ...",

        "classification": "የዜና ምደባ",
        "classification_desc": "በአፋን ኦሮሞ የተጻፈ የዜና ጽሑፍን ምድብ ለመለየት።",
        "classify": "ዜናውን ተንትን",

        "generation": "የዜና ርዕስ ማመንጨት",
        "generation_desc": "ከዜናው አጭር እና ትርጉም ያለው ርዕስ ይፈጥራል።",
        "generate": "ርዕስ ፍጠር",

        "analyze": "ዜናውን ተንትን",
        "analyzing": "ዜናውን በመተንተን እና ርዕስ በማመንጨት ላይ...",

        "result": "የትንተና ውጤቶች",
        "category": "የተገመተው ምድብ",
        "confidence": "የእምነት ደረጃ",
        "probabilities": "የምድብ ዕድሎች",
        "chunks": "የተተነተኑ የጽሑፍ ክፍሎች",
        "generated": "የተፈጠረ ርዕስ",

        "about_title": "ስለ ፕሮጀክታችን",
        "about_text": "Afaan Oromoo NLP የአፋን ኦሮሞ ዜናን ለመተንተን NLP እና ጥልቅ ትምህርትን የሚጠቀም የAI መድረክ ነው።",

        "tech": "የተጠቀምናቸው ቴክኖሎጂዎች",
        "afriberta_desc": "የአፋን ኦሮሞ ዜናን ለመመደብ የሚጠቀም ጥልቅ የAI ሞዴል።",
        "nllb_desc": "ከዜና የአፋን ኦሮሞ ርዕስ የሚያመነጭ ሞዴል።",
        "streamlit_desc": "ይህን የድር መተግበሪያ ለመገንባት የተጠቀምነው Python framework።",

        "features_title": "የመድረኩ ባህሪያት",
        "benefits": "ዋና ጥቅሞች",
        "benefit1": "የዜና ምደባ በራስ-ሰር",
        "benefit2": "የዜና ርዕስ ማመንጨት",
        "benefit3": "የአፋን ኦሮሞ ቋንቋ ድጋፍ",
        "benefit4": "በAI የዜና ትንተና",

        "steps_title": "ደረጃ በደረጃ የአጠቃቀም መመሪያ",
        "help1": "የመነሻ ገጽን ይክፈቱ።",
        "help2": "የአፋን ኦሮሞ ዜናዎን በጽሑፍ ሳጥኑ ውስጥ ያስገቡ።",
        "help3": "ሁለቱን AI ሞዴሎች ለማስኬድ ዜናውን ተንትን ይጫኑ።",
        "help4": "የተገመተውን ምድብ እና የተፈጠረውን ርዕስ ይመልከቱ።",
        "help_note": "ለተሻለ ውጤት ግልጽ እና ሙሉ የዜና ጽሑፍ ያስገቡ።",

        "categories_title": "የዜና ምድቦች",
        "categories": [
            "ቢዝነስ",
            "ጤና",
            "ፖለቲካ",
            "ስፖርት",
            "ቴክኖሎጂ"
        ],

        "footer_project": "NLP ፕሮጀክት",
        "footer_location": "ASTU",

        "empty_error": "እባክዎ መጀመሪያ የዜና ጽሑፍ ያስገቡ።",
        "classifier_error": "የዜና ምደባ አልተሳካም",
        "generator_error": "ርዕስ ማመንጨት አልተሳካም",
        "processing_time": "የትንተና ጊዜ"
    }
}


# =========================================================
# SESSION STATE
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "language" not in st.session_state:
    st.session_state.language = "English"


lang = st.session_state.language
t = translations[lang]


# =========================================================
# CSS STYLING
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fc;
    color: #202938;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.nav-title {
    font-size: 25px;
    font-weight: 800;
    color: #243b80;
}

/* HERO */

.hero {
    background: linear-gradient(135deg, #3449a4, #7548c9);
    padding: 42px 30px;
    border-radius: 22px;
    color: white;
    text-align: center;
    margin: 20px 0 30px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 34px;
    font-weight: 800;
}

.hero p {
    color: #ffffff !important;
    font-size: 17px;
}

/* CARDS */

.tool-card {
    background: #ffffff;
    color: #202938;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #e1e7f0;
    box-shadow: 0 5px 18px rgba(30, 50, 100, 0.06);
    min-height: 155px;
}

.tool-card h2,
.tool-card h3,
.tool-card h4 {
    color: #293c83 !important;
}

.tool-card p,
.tool-card li {
    color: #263247 !important;
}

/* BUTTONS */

div.stButton > button {
    background-color: #3449a4 !important;
    color: #ffffff !important;
    border: 1px solid #3449a4 !important;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}

div.stButton > button p,
div.stButton > button span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

div.stButton > button:hover {
    background-color: #263780 !important;
    border-color: #263780 !important;
}

/* TEXT INPUT */

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    caret-color: #172033 !important;
    border: 1px solid #9aa9c0 !important;
    border-radius: 10px !important;
}

.stTextArea textarea::placeholder {
    color: #687386 !important;
    -webkit-text-fill-color: #687386 !important;
    opacity: 1 !important;
}

.stTextArea label,
.stTextArea label p {
    color: #243047 !important;
    font-weight: 600 !important;
}

/* CUSTOM ANALYSIS RESULT BOXES */

.custom-result {
    background-color: #E8F5EE !important;
    border: 1px solid #A7D8BC !important;
    border-radius: 12px !important;
    padding: 18px 22px !important;
    margin: 12px 0 !important;
    color: #174B35 !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    line-height: 1.5 !important;
    overflow-wrap: anywhere;
}

.custom-result p {
    color: #174B35 !important;
    -webkit-text-fill-color: #174B35 !important;
    margin: 0 !important;
}


/* METRICS */

div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
}

/* GENERAL TEXT */

.stMarkdown p,
[data-testid="stCaptionContainer"] {
    color: #344054;
}

/* FOOTER */

.footer {
    background-color: #17213e;
    color: #ffffff;
    padding: 24px;
    text-align: center;
    border-radius: 15px;
    margin-top: 35px;
}

.footer p {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

header1, header2 = st.columns([4, 1])

with header1:

    st.markdown(
        '<div class="nav-title">Afaan Oromoo NLP</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div style="color:#344054;">{t["tagline"]}</div>',
        unsafe_allow_html=True
    )

with header2:

    selected_language = st.selectbox(
        t["language"],
        ["English", "Afaan Oromoo", "Amharic"],
        index=["English", "Afaan Oromoo", "Amharic"].index(lang),
        label_visibility="collapsed"
    )

    if selected_language != lang:

        st.session_state.language = selected_language
        st.rerun()


# =========================================================
# NAVIGATION
# =========================================================

st.divider()

nav1, nav2, nav3, nav4 = st.columns(4)

with nav1:
    if st.button(t["home"], use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()

with nav2:
    if st.button(t["about"], use_container_width=True):
        st.session_state.page = "About"
        st.rerun()

with nav3:
    if st.button(t["features"], use_container_width=True):
        st.session_state.page = "Features"
        st.rerun()

with nav4:
    if st.button(t["help"], use_container_width=True):
        st.session_state.page = "Help"
        st.rerun()


# =========================================================
# HOME PAGE
# =========================================================

if st.session_state.page == "Home":

    st.markdown(
        f"""
        <div class="hero">
            <h1>{t["welcome"]}</h1>
            <p>{t["subtitle"]}</p>
            <p>AfriBERTa | NLLB | Natural Language Processing</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="tool-card">
            <h3>{t["input_title"]}</h3>
            <p>{t["input_desc"]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ONE SHARED TEXT BOX

    article_text = st.text_area(
        t["paste"],
        height=230,
        max_chars=5000,
        key="shared_article_input",
        placeholder=t["placeholder"]
    )

    st.caption(
        f"{len(article_text)} / 5000 characters"
    )

    # ONE BUTTON FOR BOTH MODELS

    if st.button(
        t["analyze"],
        key="analyze_news_button",
        use_container_width=True
    ):

        if not article_text.strip():

            st.warning(t["empty_error"])

        else:

            try:

                with st.spinner(t["analyzing"]):

                    start_time = time.time()

                    # CLASSIFICATION

                    classifier_model, classifier_tokenizer = get_classifier()

                    classification_result = classify_article(
                        article_text,
                        classifier_model,
                        classifier_tokenizer
                    )

                    # HEADLINE GENERATION

                    generator_tokenizer, generator_model = load_generator()

                    generated_headline = generate_headline(
                        article_text,
                        generator_tokenizer,
                        generator_model
                    )

                    total_time = time.time() - start_time

                # DISPLAY RESULTS

                st.markdown("---")

                st.subheader(t["result"])

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown(
                        f"""
                        <div class="tool-card">
                            <h3>{t["classification"]}</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="custom-result">'
                        f'{html.escape(t["category"])}: '
                        f'{html.escape(classification_result["category"].title())}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.metric(
                        t["confidence"],
                        f'{classification_result["confidence"] * 100:.2f}%'
                    )

                    st.markdown(
                        f'**{t["probabilities"]}**'
                    )

                    for category, score in classification_result["probabilities"].items():

                        st.write(
                            f"{category.title()}: {score * 100:.2f}%"
                        )

                        st.progress(
                            float(score)
                        )

                    st.caption(
                        f'{t["chunks"]}: '
                        f'{classification_result.get("chunks", "N/A")}'
                    )

                with col2:

                    st.markdown(
                        f"""
                        <div class="tool-card">
                            <h3>{t["generation"]}</h3>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        f'<div class="custom-result">'
                        f'{html.escape(generated_headline)}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                    st.subheader(t["generated"])

                st.caption(
                    f'{t["processing_time"]}: '
                    f'{total_time:.2f} seconds'
                )

            except Exception as e:

                st.error(
                    f"Analysis failed: {e}"
                )


    # FOOTER

    st.markdown(
        f"""
        <div class="footer">
            <p>AfriBERTa | NLLB | Python | Streamlit</p>
            <p>{t["footer_project"]} | {t["footer_location"]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# ABOUT PAGE
# =========================================================

elif st.session_state.page == "About":

    st.title(t["about_title"])

    st.markdown(
        f"""
        <div class="tool-card">
            <p>{t["about_text"]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader(t["tech"])

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="tool-card">
                <h3>AfriBERTa</h3>
                <p>{t["afriberta_desc"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="tool-card">
                <h3>NLLB</h3>
                <p>{t["nllb_desc"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="tool-card">
                <h3>Streamlit</h3>
                <p>{t["streamlit_desc"]}</p>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# FEATURES PAGE
# =========================================================

elif st.session_state.page == "Features":

    st.title(t["features_title"])

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="tool-card">
                <h2>{t["classification"]}</h2>
                <p>{t["classification_desc"]}</p>
                <h4>{t["categories_title"]}</h4>
                <ul>
                    {''.join(f'<li>{category}</li>' for category in t["categories"])}
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="tool-card">
                <h2>{t["generation"]}</h2>
                <p>{t["generation_desc"]}</p>
                <h4>{t["benefits"]}</h4>
                <ul>
                    <li>{t["benefit1"]}</li>
                    <li>{t["benefit2"]}</li>
                    <li>{t["benefit3"]}</li>
                    <li>{t["benefit4"]}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# HELP PAGE
# =========================================================

elif st.session_state.page == "Help":

    st.title(t["steps_title"])

    st.markdown(
        f"""
        <div class="tool-card">
            <h3>{t["steps_title"]}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write(f"1. {t['help1']}")

    st.write(f"2. {t['help2']}")

    st.write(f"3. {t['help3']}")

    st.write(f"4. {t['help4']}")

    st.info(t["help_note"])

    st.markdown("---")

    st.subheader(t["categories_title"])

    for category in t["categories"]:

        st.write(f"- {category}")
