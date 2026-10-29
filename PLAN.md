# Marin Cycling Reels Pipeline — Plan

Oct 28, 2026 · Bryce

## Overview

A local pipeline on the MacBook turns each Marin road ride (360 footage plus a .fit file) into about three Instagram Reels, queues them for a quick review, and posts one a day on a schedule. It learns from each Reel's performance and reports weekly.

The goal is three things at once: a fun ride log, a growing audience, and a technical project worth building. There is no voiceover and no AI commentary. The personality comes from your face, natural ride sound and live data that appears only when it is interesting.

## Decisions

Every major choice is settled; the camera model is the only purchase left.

| Area | Decision | Why |
| --- | --- | --- |
| Camera | Used Insta360 X4 (X3 if price wins) | Better stabilization and image quality than GoPro Max; footage shows road and rider |
| 360 processing | Batch-export stabilized 360 video from Insta360 Studio, then open tools (ffmpeg) for everything after | One manual drag-and-export step; Insta360's developer SDK could script it later |
| Ride data | .fit files from Wahoo / Karoo | Speed, grade, power, heart rate, GPS |
| Compute | MacBook, stays on | Runs ingest on demand and the daily posting job |
| Moment scoring | Gemini (cloud) | Strongest video understanding; roughly $1–5 per ride |
| Account | New dedicated Instagram Creator account | Clean slate; the API requires a professional account |
| Platforms | Instagram only | Keep scope tight |
| Cadence | 2–3 rides a week, 1 post a day, about 3 clips kept per ride | Keeps a small buffer in the queue |
| On-screen text | Live data only when interesting; no AI commentary | Data is the narrator |
| Post caption | AI drafts for engagement; you always hand-edit | Caption is the one place AI writing shows |
| Audio | Natural sound, wind-reduced | Distinctive, and trending audio can't be added through the API anyway |
| Clip length | Mixed at first; the data decides | Converge on what holds attention |
| Overlays | Modular widgets, all three styles | Chosen per clip by trigger rules |
| Privacy | No blurring or privacy zones | Your call; easy to add later |
| Learning | Auto-adjust ranking plus a weekly report | Improves on its own and explains why |

## Pipeline

Each ride runs through nine stages; the telemetry finds candidate moments cheaply, and the expensive AI only looks at those.

1. **Ingest.** Drop the stabilized 360 export and the .fit into a new ride folder. A folder-watcher picks it up.
2. **Sync.** Align the camera clock to the .fit timeline and check the offset against a known event, such as a stop where speed hits zero and the footage goes still.
3. **Find moments in the telemetry.** Flag climbs (sustained grade, heart rate, watts), fast descents, power spikes, summits and stops, plus a hand-kept list of Marin spots (Hawk Hill, Alpine Dam, Mt Tam and so on). Each flag becomes a candidate window, tagged with what is interesting about it.
4. **Score with Gemini.** Send low-resolution previews of each window, front view and rider view. Gemini rates visual interest (fog, views, wildlife, other riders), reads your facial reactions, and suggests the best angle over time.
5. **Direct the camera.** A virtual director turns the 360 footage into a flat 9:16 shot: road ahead by default, cut to your face at peak effort, pan to the view at a summit.
6. **Add overlays.** Pick widgets by trigger rules (next section) and composite them over the shot.
7. **Clean the audio.** Wind reduction on descents, loudness levelling across clips.
8. **Queue for review.** Keep the top 3 or so clips per ride, each with an AI-drafted caption.
9. **Publish and learn.** A daily job posts the best approved clip; insights flow back into the ranking (see Review, posting and learning).

## Overlay modules

Overlays are a library of independent widgets, each with a rule for when it appears; a clip shows only the ones whose moment is happening. Thresholds below are starting guesses to tune.

| Widget | Style | Appears when | Leaves when |
| --- | --- | --- | --- |
| Speed | Minimal: big number, fades in | Speed above ~50 km/h | Speed drops below ~40 km/h |
| Grade | Minimal | Grade above ~8% | Grade below ~5% |
| Power | Bike computer gauge | Power spike well above your normal | Effort ends |
| Heart rate | Minimal, pulses | Heart rate in your top zone | Back below it |
| Elevation profile | Graphical, fills as you climb | A climb segment | Summit reached |
| Power graph | Graphical, rolling trace | Sprint or attack | Effort ends |
| Mini map | Graphical | Opening seconds, or a named spot | After a few seconds |
| Summit card | Minimal: climb name, height gained, time | Top of a named climb | End of clip |

Rules to keep it clean: at most two widgets on screen at once, and nothing in the area Instagram covers with its own buttons and caption.

## Review, posting and learning

You approve and edit captions on a local page; a daily job does the posting; performance data retunes the ranking.

**Review page (local, on the Mac)**

- Preview each queued clip with its drafted caption.
- Approve or reject, edit the caption, and leave a written note ("too long", "more face", "great angle").
- Notes are stored with the clip and feed the learning loop.

**Posting**

- A daily scheduled job on the Mac posts the top approved clip through the Instagram API.
- Empty queue: skip the day rather than post something weaker.
- Guard: at most one successful post per local calendar day (Pacific time) and at least 12 hours since the last one, so a missed job that runs late on wake doesn't stack with the next slot's run.
- Posting time rotates across a few slots (morning, lunch, evening) for the first month, then settles on the best one.
- Trial Reels (shown to non-followers first) are used for experiments, such as music versus natural sound.

**Learning loop**

- Pull each Reel's stats at about 1 day and 7 days: views, watch time, completion, shares, saves, follows.
- Record each clip's features: length, content type (climb, descent, scenic, data), overlay widgets used, camera path, face time, post slot, and your notes.
- Retune the ranking weights automatically.
- Weekly report: what performed, what changed in the ranking and why, and any experiment results.

## Build milestones

Build in five steps, each usable on its own, starting with the cheapest and most uncertain part: whether the telemetry finds good moments.

- [ ] **0. Setup.** Buy the camera, create the Instagram Creator account, set up the Meta developer app, shoot two or three test rides.
- [ ] **1. Sync and moment detection.** One real ride in, a list of candidate windows out. Done when the flags match what you remember as the good bits.
- [ ] **2. One clip end to end.** Fixed camera angle, one overlay widget, cleaned audio, 9:16 export. Done when a clip looks postable.
- [ ] **3. Review page and posting.** Queue, approve, edit caption, scheduled daily post with the once-a-day guard. Done when the account posts on its own for a week.
- [ ] **4. Gemini scoring and camera director.** Ranking by visual interest and reactions; the 360 view moves between road, face and scenery. Done when picks beat telemetry-only picks by your judgment.
- [ ] **5. Learning loop.** Insights pull, feature log, auto-tuning, weekly report. Done after the first report you actually act on.

## Costs

Running costs should land around $5–30 a month; the camera is the only real outlay.

| Item | Cost | Note |
| --- | --- | --- |
| Insta360 X4 or X3, used | One-time, check current listings | The only hardware purchase |
| Gemini scoring | ~$5–30 / month | Only candidate windows are sent, at low resolution, so well under the ~$1–5 for a full ride ([video cost estimates](https://vorplabs.com/models/video-understanding-costs)) |
| Instagram API | Free | Up to 100 API posts per 24 hours ([Meta docs](https://developers.facebook.com/documentation/instagram-platform/content-publishing)) |
| Insta360 Studio, ffmpeg, overlay tools | Free | Rendering runs on the Mac |

Gemini's promotional Flash pricing is due to rise after December 31, 2026 ([pricing note](https://www.eesel.ai/blog/gemini-omni-1-1-flash-pricing)), so recheck the model choice then.

## Risks and open items

The pipeline is very buildable; the biggest risk is the content itself, not the code.

| Risk | Mitigation |
| --- | --- |
| POV cycling is a crowded niche | Lean on your face, real effort and Marin-specific spots; build recurring series ("every climb in Marin, ranked") |
| Virality can't be predicted up front | Treat early months as data collection; trust your own performance data over any score |
| API Reels are capped at 90 seconds ([guide](https://postproxy.dev/blog/instagram-reels-api-publishing-guide/)) | Keep clips under 90 seconds |
| No trending audio through the API | Natural sound by default; test music with Trial Reels |
| Wind noise on fast descents | Wind-reduction step; drop clips that are still too noisy |
| Mac asleep at post time | Job runs late on wake; the once-per-day and 12-hour guard prevents doubled posts |
| Automatic 360 reframing is the fiddliest stage | It comes in milestone 4, after a fixed-angle version already works |
| Rendering in a sandbox is slow | Run the render step natively on macOS |

Original footage works in your favour: since April 2026, Instagram has cut recommendation reach for accounts that mostly repost others' work ([TechCrunch](https://techcrunch.com/2026/04/30/instagram-restricts-reach-of-content-aggregators-in-new-crackdown/)).

**Open items**

- [ ] Pick and buy the camera (X4 vs X3 on price)
- [ ] Decide on a mount: a handlebar or top-tube mount on a selfie stick, so the stick disappears in the 360 stitch
- [ ] Name the Instagram account
- [ ] List the Marin spots worth flagging
