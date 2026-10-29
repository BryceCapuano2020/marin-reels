# Instagram setup (one-time, ~30 min)

MarinReels publishes with the **Instagram API with Instagram Login** (host `graph.instagram.com`). It works with a Creator account and needs no Facebook Page. Nothing here is automated; Bryce does it once.

Until this is done everything runs in `--dry-run`. API field and endpoint names live as constants at the top of `src/marin_reels/publish/instagram.py` in case Meta renames something.

## 1. Account

1. Create the Instagram account (name still open in PLAN.md).
2. Instagram app: Settings > Account type and tools > Switch to professional account > **Creator**.

## 2. Meta app

1. Go to <https://developers.facebook.com/apps>, log in, and create a developer account if prompted.
2. **Create app** > use case **Other** > type **Business** (the wording shifts; pick whatever exposes "Instagram").
3. In the app dashboard add the product **Instagram** > **API setup with Instagram login**.
4. Copy the **Instagram app ID** and **Instagram app secret** shown there into `.env` as `IG_APP_ID` and `IG_APP_SECRET`.
5. Permissions needed: `instagram_business_basic`, `instagram_business_content_publish`, and `instagram_business_manage_insights`.

## 3. Connect the account and get a token

1. Under **Generate access tokens**, click **Add account**, log in as the Creator account and accept the permissions. While the app is in Development mode, add the account as an app **Instagram Tester** first (App roles > Roles > Add People > Instagram Testers) and accept the invite in the Instagram app (Settings > Website permissions > Tester invitations).
2. Click **Generate token** for the account. That gives a long-lived (60-day) token. Copy it into `.env` as `IG_ACCESS_TOKEN`.
3. The numeric id shown beside the account is `IG_USER_ID`.
4. Development mode is enough for posting to your own account; you do not need App Review.

## 4. Fill `.env`

```
cp .env.example .env
# edit .env: IG_APP_ID, IG_APP_SECRET, IG_USER_ID, IG_ACCESS_TOKEN
```

`.env` is gitignored. Never paste the token into chat, issues or logs.

## 5. Token refresh

The long-lived token lasts 60 days. The client refreshes it automatically when fewer than 14 days remain (the API only allows refreshing tokens older than 24 hours) and writes the new token and expiry to `data/ig_token.json` (gitignored, mode 600), which takes precedence over `.env` from then on. If the token ever fully expires you must generate a new one (step 3.2) and delete `data/ig_token.json`.

## 6. Smoke test

Once the CLI wiring exists: run the post command with `--dry-run` first, then queue one approved clip marked `trial: true` (a Trial Reel is shown to non-followers only) and run it for real.

## Notes

- Reels must be 9:16 MP4 (H.264/AAC), up to 90 s through the API. The renders already follow this.
- Limit: 100 API-published posts per 24 h; the job checks `content_publishing_limit` before each post.
- Insights: Reels metrics (views, reach, saves, shares, likes, comments, total interactions, average watch time, follows) are pulled at about 1 and 7 days. A metric the API rejects is skipped and noted in the stored raw JSON.
- Posting rules: at most one successful post per local calendar day (America/Los_Angeles, set in `JobConfig.tz`) and at least `min_gap_hours` (12) since the last one. launchd fires on the Mac's *system* time zone, so keep the Mac and `JobConfig.tz` in the same zone. Slots rotate morning, lunch, evening daily for the first 30 days, then settle on the best.
- Safety: container creation and `media_publish` are never auto-retried. If `media_publish` times out, the client checks whether the Reel went live; the container id is saved in the store first, so a later run reconciles it instead of posting twice. Auth, quota, rate-limit and outage errors skip the day with an alert reason and do not count against the clip.
- Missing `IG_USER_ID` / `IG_ACCESS_TOKEN` is an error, never a silent dry run. If you edit `IG_ACCESS_TOKEN` in `.env`, it overrides a saved refreshed token that is older than the edit.
- Schedule: `marin_reels.publish.schedule.install` writes `~/Library/LaunchAgents/com.marinreels.daily.plist` (posts at the slot times) and `com.marinreels.metrics.plist`; logs go to `out/logs/`.
