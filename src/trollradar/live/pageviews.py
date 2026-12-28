"""How many people read a page: the average daily views by people (not bots) over the past week.

Shown next to a flag for context. A failed lookup returns None, so it never stops the scorer.
"""

from datetime import UTC, date, datetime, timedelta
from urllib.parse import quote

import httpx

from trollradar.http import client

URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "en.wikipedia/all-access/user/{title}/daily/{start}/{end}"
)
DAYS = 7
NOT_FOUND = 404


class PageviewsClient:
    def __init__(self, http_client: httpx.Client | None = None):
        self._owns_http = http_client is None
        self._http = client(timeout=5.0) if http_client is None else http_client

    def daily_average(self, page_title: str, today: date | None = None) -> float | None:
        """Views per day over the 7 full days before `today` (UTC). 0.0 if the API has no data."""
        end = (today or datetime.now(UTC).date()) - timedelta(days=1)
        start = end - timedelta(days=DAYS - 1)
        url = URL.format(
            title=quote(page_title.replace(" ", "_"), safe=""),
            start=start.strftime("%Y%m%d"),
            end=end.strftime("%Y%m%d"),
        )
        try:
            reply = self._http.get(url)
        except httpx.HTTPError:
            return None
        if reply.status_code == NOT_FOUND:
            return 0.0
        if reply.status_code != 200:
            return None
        try:
            views = sum(int(item["views"]) for item in reply.json()["items"])
        except (ValueError, KeyError, TypeError):
            return None
        return views / DAYS

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> "PageviewsClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
