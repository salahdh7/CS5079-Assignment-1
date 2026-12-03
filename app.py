import json
import re
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ARTIFACT_DIR = "sentiment_outputs"
PRIOR_REVIEWS = 10
KEYWORD_STOP_WORDS = (ENGLISH_STOP_WORDS | {"game", "games", "review", "reviews"}) - {"no", "not", "never"}

ASPECT_TERMS = {
    "Gameplay": ["gameplay", "combat", "controls", "mechanics", "difficulty", "movement", "puzzles", "level design", "crafting"],
    "Graphics": ["graphics", "visuals", "textures", "lighting", "art style", "animations", "looks good", "looks great", "looks beautiful", "looks awful"],
    "Performance": ["performance", "frame rate", "frame drops", "fps", "stutter", "stuttering", "lag", "laggy", "crash", "crashes", "crashing", "crashed", "runs smoothly", "runs poorly", "runs well", "optimisation", "optimization", "bugs"],
    "Price": ["price", "expensive", "overpriced", "discount", "value for money", "worth the money", "worth the price", "on sale", "pricing", "price tag"],
    "Story": ["story", "plot", "characters", "dialogue", "narrative", "writing"],
    "Multiplayer": ["multiplayer", "co-op", "coop", "co op", "matchmaking", "servers", "pvp", "play with friends", "playing with friends"],
}

ASPECT_PATTERNS = {
    aspect: re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", re.I)
    for aspect, terms in ASPECT_TERMS.items()
}
PASSAGE_BREAK = re.compile(r"(?<=[.!?])\s+|[;\n]+|(?:,\s*|\s+)(?:but|however|although|yet)\b[\s,]+", re.I)


@st.cache_resource
def load_assets():
    with open(f"{ARTIFACT_DIR}/selected_model.json") as f:
        meta = json.load(f)
    # The app deploys Logistic Regression, so it only needs scikit-learn and not torch.
    if meta["model"] != "Logistic Regression":
        st.error(f"This app runs Logistic Regression, but the notebook selected {meta['model']}.")
        st.stop()
    model = joblib.load(f"{ARTIFACT_DIR}/{meta['artifact']}")
    games = pd.read_csv("games.csv")
    raw_reviews = pd.read_csv("reviews.csv")
    clean_reviews = pd.read_csv("clean_reviews.csv")
    return meta["model"], meta["reason"], model, games, raw_reviews, clean_reviews


selected_name, selection_reason, model, games, raw_reviews, clean_reviews = load_assets()


def prepare_text(text):
    # Same light cleanup as the review_text column the model was trained on.
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\[/?[a-zA-Z0-9]+(?:=[^\]]*)?\]", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", text)
    return " ".join(text.split())


def predict_texts(texts):
    if not texts:
        return np.array([], dtype=int)
    return model.predict(texts)


def score_aspect_passages(reviews):
    rows = []
    for review in reviews.itertuples(index=False):
        for excerpt in PASSAGE_BREAK.split(str(review.review_text)):
            excerpt = excerpt.strip(" ,")
            aspects = [a for a, pat in ASPECT_PATTERNS.items() if pat.search(excerpt)]
            if aspects:
                rows.append({"recommendationid": review.recommendationid, "excerpt": excerpt, "aspect": aspects})
    passages = pd.DataFrame(rows, columns=["recommendationid", "excerpt", "aspect"])
    if passages.empty:
        passages["sentiment"] = []
        return passages
    labels = predict_texts(passages["excerpt"].tolist())
    passages["sentiment"] = np.where(labels == 1, "praised", "criticised")
    return passages.explode("aspect", ignore_index=True)


def summarise_aspects(passages):
    if passages.empty:
        return pd.DataFrame(0, index=list(ASPECT_TERMS), columns=["mentions", "praised", "criticised", "mixed"])
    by_review = passages.groupby(["aspect", "recommendationid"])["sentiment"].agg(
        lambda v: v.iloc[0] if v.nunique() == 1 else "mixed"
    ).reset_index()
    summary = pd.crosstab(by_review["aspect"], by_review["sentiment"]).reindex(
        index=list(ASPECT_TERMS), columns=["praised", "criticised", "mixed"], fill_value=0
    )
    summary.insert(0, "mentions", summary.sum(axis=1))
    return summary


def top_keywords(reviews):
    rows = []
    for label, sentiment in ((1, "Positive"), (0, "Negative")):
        counts = Counter()
        for text in reviews.loc[reviews["label"] == label, "review_clean"].dropna():
            words = re.findall(r"[a-z]{2,}", str(text))
            terms = {w for w in words if w not in KEYWORD_STOP_WORDS}
            terms.update(f"{a} {b}" for a, b in zip(words, words[1:]) if a not in KEYWORD_STOP_WORDS and b not in KEYWORD_STOP_WORDS)
            counts.update(terms)
        for term, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:5]:
            rows.append({"Steam vote": sentiment, "Keyword": term, "Reviews": count})
    return pd.DataFrame(rows)


st.set_page_config(page_title="Steam Game Review Analyser", layout="wide")
st.title("Steam Game Review Analyser")
st.caption(f"Active model: **{selected_name}** — {selection_reason}")

tab1, tab2 = st.tabs(["Game Analyser", "Test a Custom Review"])

with tab1:
    game_names = sorted(games["name"].dropna().unique())
    default_idx = game_names.index("Terraria") if "Terraria" in game_names else 0
    selected_game = st.selectbox("Select a Steam game:", game_names, index=default_idx)

    appid = games.loc[games["name"] == selected_game, "appid"].iloc[0]
    votes = raw_reviews.loc[raw_reviews["appid"] == appid, "voted_up"].dropna()
    total_votes = len(votes)
    pos_votes = int(votes.sum())
    raw_score = pos_votes / total_votes if total_votes else 0
    cat_avg = raw_reviews["voted_up"].mean()
    adj_score = (pos_votes + PRIOR_REVIEWS * cat_avg) / (total_votes + PRIOR_REVIEWS) if total_votes else 0

    game_reviews = clean_reviews[clean_reviews["appid"] == appid]
    passages = score_aspect_passages(game_reviews)
    aspects_df = summarise_aspects(passages)

    c1, c2, c3 = st.columns(3)
    c1.metric("Positive Score (recent reviews)", f"{raw_score:.1%}", f"{pos_votes}/{total_votes} recent reviews", delta_color="off")
    c2.metric("Sample-Size-Adjusted Score", f"{adj_score:.1%}")
    c3.metric("Cleaned Reviews Analysed", len(game_reviews))

    st.subheader("Aspect Breakdown")
    st.dataframe(aspects_df, width="stretch")

    st.subheader("Top Keywords by Steam Vote")
    st.dataframe(top_keywords(game_reviews), width="stretch")

    st.subheader("Example Review Passages")
    if not passages.empty:
        chosen_aspects = st.multiselect("Filter aspects:", list(ASPECT_TERMS), default=list(ASPECT_TERMS))
        filtered = passages[passages["aspect"].isin(chosen_aspects)].drop_duplicates(["aspect", "sentiment", "recommendationid"])
        st.dataframe(filtered[["aspect", "sentiment", "excerpt"]], width="stretch")
    else:
        st.info("No aspect-specific passages found for this game.")

with tab2:
    user_text = st.text_area("Paste a Steam review to analyse:", "Great story and combat, but the frame rate drops constantly in towns.")
    if st.button("Analyse Review") and user_text.strip():
        text = prepare_text(user_text)
        overall = "Positive" if predict_texts([text])[0] == 1 else "Negative"
        st.write(f"**Overall predicted sentiment:** {overall}")
        dummy_df = pd.DataFrame([{"recommendationid": 1, "review_text": text}])
        detected = score_aspect_passages(dummy_df)
        if not detected.empty:
            st.dataframe(detected[["aspect", "sentiment", "excerpt"]], width="stretch")
        else:
            st.info("No specific game aspects (Gameplay, Graphics, Performance, Price, Story, Multiplayer) detected.")
