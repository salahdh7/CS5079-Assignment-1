import csv
import json
import time
from pathlib import Path
import requests
import pandas as pd

BASE_DIR = Path(__file__).parent
GAMES_FILE = BASE_DIR / "games.csv"
REVIEWS_FILE = BASE_DIR / "reviews.csv"

TARGET_GAMES = 50          # Get the number of games to be collected
REVIEWS_PER_GAME = 300     # Steam allows up to 100 reviews per request
SLEEP_SECONDS = 2.5        # Avoid rate limiting
MAX_RETRIES = 3

REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
DETAILS_URL = "https://store.steampowered.com/api/appdetails"

CANDIDATE_APPIDS = [
    # Shooters / multiplayer
    730, 440, 578080, 1172470, 359550, 1237970, 1085660, 230410,
    # RPG / open world
    292030, 1091500, 1245620, 1086940, 377160, 489830, 271590, 1174180,
    # Survival / sandbox / crafting
    252490, 892970, 105600, 242760, 1326470, 275850, 1623730, 4000,
    # Indie / platformer / roguelike
    367520, 1145360, 413150, 504230, 646570, 632360, 391540, 262060,
    # Strategy / management / simulation
    289070, 281990, 394360, 255710, 427520, 294100, 227300,
    # Co-op / party / horror
    1426210, 548430, 1966720, 945360, 381210, 322330,
    # Action / adventure / souls-like
    1593500, 814380, 374320, 1151640, 1817070,
    # Extra backups
    620, 570, 238960, 261550, 107410, 1030840, 322170, 346110,
]

# Create GET request helper
SESSION = requests.Session()

# Set cookies to skip age check
SESSION.cookies.set("birthtime", "568022401", domain="store.steampowered.com")
SESSION.cookies.set("mature_content", "1", domain="store.steampowered.com")


def get_json(url, params):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = SESSION.get(url, params=params, timeout=20)
            # If the response succeeds
            if response.status_code == 200:
                try:
                    return response.json()
                except ValueError:
                    print("A Non-JSON response was received.")
            else:
                print(f"HTTP error response: {response.status_code} was recived.")
        except requests.RequestException as error:
            print(f"  Request error: {error}")
        time.sleep(SLEEP_SECONDS * attempt * 2)  # Further delay requests if a response isn't recived
    return None

def fetch_game_details(appid):
    # Returns a list of metadata for a game
    data = get_json(DETAILS_URL, {"appids": appid, "cc": "gb", "l": "english"})
    if not data or str(appid) not in data or not data[str(appid)].get("success"):
        return None

    info = data[str(appid)]["data"]
    if info.get("type") != "game":
        return None

    price = info.get("price_overview", {})
    return {
        "appid": appid,
        "name": info.get("name"),
        "short_description": info.get("short_description"),
        "genres": "|".join(g["description"] for g in info.get("genres", [])),
        "categories": "|".join(c["description"] for c in info.get("categories", [])),
        "developers": "|".join(info.get("developers", [])),
        "is_free": info.get("is_free"),
        "price_gbp": price.get("final", 0) / 100 if price else 0.0,
        "release_date": info.get("release_date", {}).get("date"),
    }

def fetch_reviews(appid, limit=REVIEWS_PER_GAME):
    # Return a list of English only reviews for a game
    reviews = []
    cursor = "*"

    while len(reviews) < limit:
        request_body = {
            "appid": appid,
            "filter": 1,                 # 1 to only get recent reviews
            "languages": ["english"],
            "review_type": 0,            # 0 to get all positive and negative reviews
            "purchase_type": 1,          # 1 to get all purchase types
            "num_per_page": min(100, limit - len(reviews)),
            "cursor": cursor,
        }
        data = get_json(REVIEWS_URL, {"input_json": json.dumps(request_body)})
        if not data:
            break
        data = data.get("response", data)   # Steam service replies are wrapped in "response"
        if not data.get("reviews"):
            break

        for r in data["reviews"]:
            author = r.get("author", {})
            reviews.append({
                "appid": appid,
                "recommendationid": r.get("recommendationid"),
                "review": r.get("review"),
                "voted_up": r.get("voted_up"),          # True = positive (label)
                "timestamp_created": r.get("timestamp_created"),
                "playtime_forever_min": author.get("playtime_forever"),
                "playtime_at_review_min": author.get("playtime_at_review"),
                "author_num_reviews": author.get("num_reviews"),
                "votes_up": r.get("votes_up"),
                "votes_funny": r.get("votes_funny"),
                "steam_purchase": r.get("steam_purchase"),
                "received_for_free": r.get("received_for_free"),
                "written_during_early_access": r.get("written_during_early_access"),
                "refunded": r.get("refunded"),
                "language": r.get("language"),
            })

        new_cursor = data.get("cursor")
        if not new_cursor or new_cursor == cursor:
            break
        cursor = new_cursor
        time.sleep(SLEEP_SECONDS)

    return reviews[:limit]

def append_rows(path, rows):
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
        is_new = False
    else:
        fieldnames = list(rows[0].keys())
        is_new = True
 
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
 
 
def load_finished_appids():
    if GAMES_FILE.exists() and GAMES_FILE.stat().st_size > 0:
        return set(pd.read_csv(GAMES_FILE, usecols=["appid"])["appid"])
    return set()

def main():
    finished = load_finished_appids()
    if finished:
        print(f"Resuming: {len(finished)} games already saved, skipping those.")
 
    for appid in CANDIDATE_APPIDS:
        if len(finished) >= TARGET_GAMES:
            break
        if appid in finished:
            continue
 
        print(f"[{len(finished) + 1}/{TARGET_GAMES}] App {appid}: fetching details...")
        details = fetch_game_details(appid)
        time.sleep(SLEEP_SECONDS)
        if details is None:
            print("  Skipped (no details available)")
            continue
 
        reviews = fetch_reviews(appid)
        if len(reviews) < 20:
            print(f"  Skipped ({details['name']}: only {len(reviews)} reviews)")
            continue

        append_rows(REVIEWS_FILE, reviews)
        append_rows(GAMES_FILE, [details])
        finished.add(appid)
        print(f"  {details['name']}: {len(reviews)} reviews saved")
        time.sleep(SLEEP_SECONDS)
 
    summary = pd.read_csv(REVIEWS_FILE, usecols=["voted_up"])
    print("\nDone.")
    print(f"Games saved:   {len(finished)}  -> {GAMES_FILE.name}")
    print(f"Reviews saved: {len(summary)}  -> {REVIEWS_FILE.name}")
    print(f"Positive review percentage: {summary['voted_up'].mean():.1%}")
 
if __name__ == "__main__":
    main()
