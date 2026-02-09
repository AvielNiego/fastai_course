# Steam Wishlist Counter

A slick webapp that shows your Steam game's wishlist/follower count with an
animated rolling counter. Every time you visit, you see the previous number
morph into the current one with particle burst effects.

## How it works

- **Backend** (Flask) fetches your game's follower count from Steam every hour
- **Frontend** shows the count with a smooth eased count-up animation
- On each visit, the counter starts at the *previous* value and animates to the
  *current* value, with a delta badge and particle burst
- History is stored in `data.json` and rendered as a sparkline chart

Since Steam has **no public API for wishlist counts**, this scrapes the
follower count from the Steam community/store pages. Followers are a public
proxy for wishlists (typical ratio: 1 follower ≈ 7-10 wishlists).

## Quick start

```bash
cd steam_wishlist_counter
pip install -r requirements.txt

# Set your Steam App ID (find it in your game's store URL)
export STEAM_APP_ID=123456

# Optional: multiply followers to estimate wishlists
export FOLLOWER_MULTIPLIER=9

python app.py
```

Open http://localhost:5000

## Configuration (env vars)

| Variable              | Default      | Description                                      |
|-----------------------|--------------|--------------------------------------------------|
| `STEAM_APP_ID`        | `CHANGE_ME`  | Your game's Steam App ID                         |
| `FOLLOWER_MULTIPLIER` | `0`          | Set >0 to multiply followers (e.g. 9 for ~wishlists) |
| `FETCH_INTERVAL`      | `3600`       | Seconds between fetches (3600 = 1 hour)          |

## Manual override

If you grab the real wishlist number from Steamworks, you can set it directly:

```bash
curl -X POST http://localhost:5000/api/set \
  -H "Content-Type: application/json" \
  -d '{"count": 42069}'
```

## API endpoints

- `GET /` — The animated counter page
- `GET /api/count` — JSON with current, previous, history
- `POST /api/set` — Manually set the count `{"count": N}`
- `POST /api/refresh` — Force an immediate re-fetch from Steam
