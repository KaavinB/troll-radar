"""Every request to Wikimedia identifies this project, as their policy asks."""

import os

import httpx

DEFAULT_USER_AGENT = "TrollRadar/0.1 (https://github.com/KaavinB/troll-radar)"


def user_agent() -> str:
    if contact := os.environ.get("TROLLRADAR_CONTACT", "").strip():
        return f"TrollRadar/0.1 (portfolio project; contact: {contact})"
    return DEFAULT_USER_AGENT


def client(timeout: float = 60.0, connections: int = 10) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent()},
        timeout=timeout,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=connections),
    )
