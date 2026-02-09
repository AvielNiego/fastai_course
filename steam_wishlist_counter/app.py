"""
Steam Wishlist Counter - A webapp that fetches your Steam game's wishlist/follower
count every hour and displays it with a slick animated counter.

Since Steam has no public API for wishlist counts, we scrape the follower count
from the Steam community page as a proxy. You can also manually set the exact
wishlist count via the /api/set endpoint.
"""

import json
import os
import re
import threading
import time
from datetime import datetime, timezone

import requests
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

DATA_FILE = os.path.join(os.path.dirname(__file__), "data.json")
# Set your Steam App ID here, or via STEAM_APP_ID env var
STEAM_APP_ID = os.environ.get("STEAM_APP_ID", "CHANGE_ME")
# Multiplier to estimate wishlists from followers (typical range: 7-10)
FOLLOWER_MULTIPLIER = float(os.environ.get("FOLLOWER_MULTIPLIER", "0"))
FETCH_INTERVAL = int(os.environ.get("FETCH_INTERVAL", "3600"))  # seconds


def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {"current": 0, "previous": 0, "history": [], "source": "none", "last_updated": None}


def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)


def fetch_follower_count(app_id):
    """
    Scrape the follower count from the Steam community page.
    This is a public page that doesn't require authentication.
    """
    try:
        # Method 1: Try the Steam store API for basic app details (includes followers sometimes)
        url = f"https://store.steampowered.com/api/appdetails?appids={app_id}"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
    except Exception:
        pass

    # Method 2: Scrape the community hub page for follower/member count
    try:
        url = f"https://store.steampowered.com/app/{app_id}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
            "Cookie": "birthtime=0; wants_mature_content=1; lastagecheckage=1-0-1990",
        }
        resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        resp.raise_for_status()
        text = resp.text

        # Look for follower count in the page - Steam shows it in a specific div
        # Pattern: "FollowButton" area often has count nearby
        match = re.search(r'"num_followers"\s*:\s*(\d+)', text)
        if match:
            return int(match.group(1)), "followers_api"

        # Try another pattern from the page HTML
        match = re.search(r'followers["\s:]+(\d[\d,]*)', text, re.IGNORECASE)
        if match:
            return int(match.group(1).replace(",", "")), "followers_scrape"

    except Exception as e:
        print(f"[{datetime.now()}] Error scraping store page: {e}")

    # Method 3: Try the Steam community group page
    try:
        url = f"https://steamcommunity.com/games/{app_id}"
        resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        resp.raise_for_status()
        text = resp.text

        # Look for member count
        match = re.search(r'memberCount["\s:>]+(\d[\d,]*)', text)
        if match:
            return int(match.group(1).replace(",", "")), "community_members"

        match = re.search(r'(\d[\d,]*)\s*Members', text)
        if match:
            return int(match.group(1).replace(",", "")), "community_members"

    except Exception as e:
        print(f"[{datetime.now()}] Error scraping community page: {e}")

    return None, "error"


def update_count():
    """Fetch the latest count and update our data store."""
    if STEAM_APP_ID == "CHANGE_ME":
        print(f"[{datetime.now()}] STEAM_APP_ID not set, skipping fetch")
        return

    count, source = fetch_follower_count(STEAM_APP_ID)
    if count is None:
        print(f"[{datetime.now()}] Failed to fetch count")
        return

    # Apply multiplier to estimate wishlists from followers
    if FOLLOWER_MULTIPLIER > 0:
        display_count = int(count * FOLLOWER_MULTIPLIER)
        source = f"{source}_x{FOLLOWER_MULTIPLIER}"
    else:
        display_count = count

    data = load_data()
    data["previous"] = data["current"]
    data["current"] = display_count
    data["source"] = source
    data["last_updated"] = datetime.now(timezone.utc).isoformat()
    data["history"].append({
        "count": display_count,
        "raw_count": count,
        "source": source,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    # Keep last 720 entries (~30 days of hourly data)
    data["history"] = data["history"][-720:]
    save_data(data)
    print(f"[{datetime.now()}] Updated count: {data['previous']} -> {display_count} (source: {source})")


def scheduler_loop():
    """Background thread that fetches every FETCH_INTERVAL seconds."""
    while True:
        try:
            update_count()
        except Exception as e:
            print(f"[{datetime.now()}] Scheduler error: {e}")
        time.sleep(FETCH_INTERVAL)


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", app_id=STEAM_APP_ID)


@app.route("/api/count")
def api_count():
    data = load_data()
    return jsonify(data)


@app.route("/api/set", methods=["POST"])
def api_set():
    """
    Manually set the wishlist count (for when you grab the real number from Steamworks).
    POST JSON: {"count": 12345}
    """
    body = request.get_json()
    if not body or "count" not in body:
        return jsonify({"error": "Missing 'count' in request body"}), 400

    new_count = int(body["count"])
    data = load_data()
    data["previous"] = data["current"]
    data["current"] = new_count
    data["source"] = "manual"
    data["last_updated"] = datetime.now(timezone.utc).isoformat()
    data["history"].append({
        "count": new_count,
        "raw_count": new_count,
        "source": "manual",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    data["history"] = data["history"][-720:]
    save_data(data)
    return jsonify({"ok": True, "previous": data["previous"], "current": new_count})


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Force a refresh right now instead of waiting for the next scheduled fetch."""
    update_count()
    return jsonify(load_data())


# ─── Startup ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Do an initial fetch
    print(f"Steam Wishlist Counter starting for App ID: {STEAM_APP_ID}")
    print(f"Fetch interval: {FETCH_INTERVAL}s | Follower multiplier: {FOLLOWER_MULTIPLIER}")
    update_count()

    # Start background scheduler
    t = threading.Thread(target=scheduler_loop, daemon=True)
    t.start()

    app.run(host="0.0.0.0", port=5000, debug=False)
