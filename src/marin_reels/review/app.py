"""Local review page: queue, clip detail, approve/reject, caption edit, notes, priority.

Plain server-rendered forms (no JS needed); each request opens its own short-lived store
connection, so the app is safe under the threadpool. Bind to 127.0.0.1 only: there is no auth.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from marin_reels.store import CLIP_STATUSES, Clip, Store, open_store

HERE = Path(__file__).parent
# Tab key -> clip statuses shown. "review" is what still needs a decision.
TABS: dict[str, tuple[str, ...]] = {
    "review": ("rendered", "queued"),
    "approved": ("approved",),
    "rejected": ("rejected",),
    "posted": ("posted",),
    "failed": ("failed",),
    "all": CLIP_STATUSES,
}


def _fmt_dt(dt: datetime | None) -> str:
    return "never" if dt is None else dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _ago(dt: datetime | None, now: datetime) -> str:
    if dt is None:
        return ""
    secs = int((now - dt).total_seconds())
    if secs < 0:
        return "in the future"
    if secs < 3600:
        return f"{secs // 60} min ago"
    if secs < 86400:
        return f"{secs // 3600} h ago"
    return f"{secs // 86400} d ago"


def create_app(store_path: Path | str, media_root: Path | str) -> FastAPI:
    """Build the review app over the store at ``store_path``, serving media under ``media_root``.

    Clip paths in the store may be absolute or relative to ``media_root``; only files inside
    ``media_root`` are ever served.
    """
    db_path = Path(store_path)
    root = Path(media_root).resolve()
    open_store(db_path).close()  # make sure the schema exists
    templates = Jinja2Templates(directory=HERE / "templates")

    def media_url(path: str | None) -> str | None:
        if not path:
            return None
        p = Path(path)
        try:
            rel = (p if p.is_absolute() else root / p).resolve().relative_to(root)
        except ValueError:
            return None
        return f"/media/{rel.as_posix()}"

    templates.env.globals["media_url"] = media_url
    templates.env.filters["fmt_dt"] = _fmt_dt

    def get_store() -> Any:
        store = open_store(db_path)
        try:
            yield store
        finally:
            store.close()

    app = FastAPI(title="MarinReels review", docs_url=None, redoc_url=None, openapi_url=None)

    def clip_or_404(store: Store, clip_id: int) -> Clip:
        try:
            return store.get_clip(clip_id)
        except KeyError:
            raise HTTPException(404, "no such clip") from None

    def back(request: Request, clip_id: int, form_next: str | None) -> RedirectResponse:
        # Only same-site relative redirects.
        target = form_next if form_next and form_next.startswith("/") else f"/clips/{clip_id}"
        if target.startswith("//"):
            target = f"/clips/{clip_id}"
        return RedirectResponse(target, status_code=303)

    @app.get("/")
    def queue(request: Request, status: str = "review", store: Store = Depends(get_store)) -> Any:
        if status not in TABS:
            raise HTTPException(404, "unknown tab")
        wanted = TABS[status]
        items = [i for i in store.list_queue() if i.clip.status in wanted]
        counts = store.status_counts()
        tab_counts = {k: sum(counts[s] for s in v) for k, v in TABS.items()}
        now = datetime.now(UTC)
        nxt = store.next_clip_to_post()
        last = store.last_post_time()
        return templates.TemplateResponse(
            request,
            "queue.html",
            {
                "items": items,
                "tab": status,
                "tabs": tab_counts,
                "next_clip": nxt,
                "last_post": last,
                "last_post_ago": _ago(last, now),
            },
        )

    @app.get("/clips/{clip_id}")
    def detail(request: Request, clip_id: int, store: Store = Depends(get_store)) -> Any:
        clip_or_404(store, clip_id)
        item = store.get_queue_item(clip_id)
        nxt = store.next_clip_to_post()
        last = store.last_post_time()
        peers = store.list_clips(status=item.clip.status)
        return templates.TemplateResponse(
            request,
            "clip.html",
            {
                "item": item,
                "clip": item.clip,
                "notes": store.list_notes(clip_id),
                "posts": store.list_posts(clip_id),
                "ride": store.get_ride(item.clip.ride_id),
                "position": next(n for n, c in enumerate(peers) if c.id == clip_id) + 1,
                "peer_count": len(peers),
                "next_clip": nxt,
                "last_post": last,
                "last_post_ago": _ago(last, datetime.now(UTC)),
            },
        )

    @app.post("/clips/{clip_id}/approve")
    def approve(
        request: Request,
        clip_id: int,
        next: str | None = Form(None),
        store: Store = Depends(get_store),
    ) -> Response:
        clip_or_404(store, clip_id)
        store.approve(clip_id)
        return back(request, clip_id, next)

    @app.post("/clips/{clip_id}/reject")
    def reject(
        request: Request,
        clip_id: int,
        next: str | None = Form(None),
        store: Store = Depends(get_store),
    ) -> Response:
        clip_or_404(store, clip_id)
        store.reject(clip_id)
        return back(request, clip_id, next)

    @app.post("/clips/{clip_id}/caption")
    def caption(
        request: Request,
        clip_id: int,
        caption: str = Form(""),
        next: str | None = Form(None),
        store: Store = Depends(get_store),
    ) -> Response:
        clip_or_404(store, clip_id)
        store.edit_caption(clip_id, caption.strip())
        return back(request, clip_id, next)

    @app.post("/clips/{clip_id}/note")
    def note(
        request: Request,
        clip_id: int,
        body: str = Form(""),
        next: str | None = Form(None),
        store: Store = Depends(get_store),
    ) -> Response:
        clip_or_404(store, clip_id)
        if body.strip():
            store.add_note(clip_id, body)
        return back(request, clip_id, next)

    @app.post("/clips/{clip_id}/move")
    def move(
        request: Request,
        clip_id: int,
        direction: str = Form(...),
        next: str | None = Form(None),
        store: Store = Depends(get_store),
    ) -> Response:
        clip_or_404(store, clip_id)
        if direction not in ("up", "down"):
            raise HTTPException(422, "direction must be up or down")
        store.move_rank(clip_id, direction)
        return back(request, clip_id, next)

    @app.get("/media/{path:path}")
    def media(path: str) -> FileResponse:
        try:
            full = (root / path).resolve()
            full.relative_to(root)
        except (ValueError, OSError):
            raise HTTPException(404, "not found") from None
        if not full.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(full)

    return app


def serve(
    store_path: Path | str,
    media_root: Path | str,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Run the review page with uvicorn (blocking). Local use only: there is no auth."""
    import uvicorn

    uvicorn.run(create_app(store_path, media_root), host=host, port=port, log_level="info")
