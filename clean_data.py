import re
from pathlib import Path
import contractions
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent

MIN_WORDS = 5            # remove reviews shorter than this
MAX_WORDS = 1000         # remove extremely long reviews
MIN_ALPHA_RATIO = 0.6    # share of characters that must be A-Z letters
MIN_UNIQUE_RATIO = 0.3   # share of distinct words

# Create regexes to be used for cleaning
URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"\[/?[a-zA-Z0-9]+(?:=[^\]]*)?\]")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
REPEAT_RE = re.compile(r"([A-Za-z])\1{2,}")
SPACE_RE = re.compile(r"\s+")
NON_LETTER_RE = re.compile(r"[^a-z0-9\s]")

# Checks the number of non-space characters that are A-Z letters
def alpha_ratio(text):
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    letters = sum(1 for c in chars if c.isascii() and c.isalpha())
    return letters / len(chars)

def unique_word_ratio(text):
    words = text.lower().split()
    return len(set(words)) / len(words) if words else 0.0

# Removes noise
def text_clean(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = URL_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    text = NON_ASCII_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return SPACE_RE.sub(" ", text).strip()

# Clean the model to be interpreted by models
def model_clean(text):
    text = contractions.fix(text)
    text = text.lower()
    text = NON_LETTER_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()

def main():
    reviews = pd.read_csv(BASE_DIR / "reviews.csv")
    games = pd.read_csv(BASE_DIR / "games.csv")

    steps = []

    def log_step(name, before_df, after_df):
        steps.append((name, len(before_df) - len(after_df), len(after_df)))

    steps.append(("Raw data", 0, len(reviews)))

    # Missing text and empty reviews
    before = reviews
    reviews = reviews.dropna(subset=["review", "voted_up"])
    reviews = reviews[reviews["review"].astype(str).str.strip() != ""]
    log_step("Missing or empty reviews", before, reviews)

    # Duplicate review IDs
    before = reviews
    reviews = reviews.drop_duplicates(subset="recommendationid")
    log_step("Duplicate review IDs", before, reviews)

    reviews = reviews.copy()
    reviews["review"] = reviews["review"].astype(str)

    # Removes any Symbols spam or ASCII art
    before = reviews
    reviews = reviews[reviews["review"].apply(alpha_ratio) >= MIN_ALPHA_RATIO]
    log_step("ASCII art or symbols", before, reviews)

    # Cleaning text
    reviews["review_text"] = reviews["review"].apply(text_clean)

    # Length filters
    reviews["word_count"] = reviews["review_text"].str.split().str.len()
    before = reviews
    reviews = reviews[(reviews["word_count"] >= MIN_WORDS) & (reviews["word_count"] <= MAX_WORDS)]
    log_step(f"Shorter than {MIN_WORDS} or longer than {MAX_WORDS} words", before, reviews)

    # Removes repetitive text spamming
    before = reviews
    is_repetitive = (reviews["word_count"] >= 10) & (
        reviews["review_text"].apply(unique_word_ratio) < MIN_UNIQUE_RATIO
    )
    reviews = reviews[~is_repetitive]
    log_step("Repetitive spam", before, reviews)

    # Clean text for models and drop identical reviews
    reviews["review_clean"] = reviews["review_text"].apply(model_clean)
    before = reviews
    reviews = reviews.drop_duplicates(subset="review_clean")
    log_step("Duplicate review text", before, reviews)

    # Extra features
    reviews["label"] = reviews["voted_up"].astype(int)                 
    reviews["char_count"] = reviews["review_text"].str.len()
    reviews["playtime_hours"] = reviews["playtime_at_review_min"].fillna(0) / 60
    reviews["log_playtime"] = np.log1p(reviews["playtime_hours"])
    reviews["review_date"] = pd.to_datetime(reviews["timestamp_created"], unit="s")

    # Add game information
    games_small = games[["appid", "name", "genres", "price_gbp"]].rename(columns={"name": "game_name"})
    reviews = reviews.merge(games_small, on="appid", how="left")

    # Keep the columns needed
    keep = [
        "appid", "game_name", "genres", "price_gbp", "recommendationid",
        "review_text", "review_clean", "label", "word_count", "char_count",
        "playtime_hours", "log_playtime", "votes_up", "steam_purchase",
        "received_for_free", "refunded", "written_during_early_access", "review_date",
    ]
    keep = [c for c in keep if c in reviews.columns]
    reviews = reviews[keep]
    reviews.to_csv(BASE_DIR / "clean_reviews.csv", index=False, encoding="utf-8")

    # Generate cleaning summary
    print("\nCleaning log")
    print(f"{'Step':<55}{'Removed':>9}{'Left':>9}")
    for name, removed, left in steps:
        print(f"{name:<55}{removed:>9}{left:>9}")

    print(f"\nSaved {len(reviews)} reviews from {reviews['appid'].nunique()} games -> clean_reviews.csv")
    print("\nWord count summary:")
    print(reviews["word_count"].describe().round(1).to_string())
    print("\nReviews per game (min / median / max):",
          reviews.groupby("appid").size().agg(["min", "median", "max"]).tolist())
    print(f"Positive review percentage: {reviews['label'].mean():.1%}")

if __name__ == "__main__":
    main()
