"""Private, short-lived workspaces held only in server memory."""

from __future__ import annotations

import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from app.discounts.engine import DiscountEngine
from app.discounts.shops import Shop

LIFETIME_SECONDS = 60 * 60
CONNECTED_LIFETIME_SECONDS = 12 * 60 * 60
MAX_WORKSPACES = 20


@dataclass
class Workspace:
    engine: DiscountEngine
    source: str
    notes: list[str]
    quarantined: int
    expires_at: float
    shop: Shop | None = None


class WorkspaceStore:
    """Maps unguessable tokens to trained engines. A restart forgets everything."""

    def __init__(self) -> None:
        self._items: OrderedDict[str, Workspace] = OrderedDict()
        self._lock = Lock()

    def add(self, workspace: Workspace) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._drop_expired()
            while len(self._items) >= MAX_WORKSPACES:
                # Someone browsing the demo must not push out a connected shop.
                idle = (key for key, item in self._items.items() if item.shop is None)
                del self._items[next(idle, next(iter(self._items)))]
            self._items[token] = workspace
        return token

    def get(self, token: str) -> Workspace | None:
        with self._lock:
            self._drop_expired()
            return self._items.get(token)

    def find_shop(self, shop_id: str) -> Workspace | None:
        with self._lock:
            self._drop_expired()
            return next((item for item in self._items.values() if item.shop and item.shop.id == shop_id), None)

    def delete(self, token: str) -> bool:
        with self._lock:
            return self._items.pop(token, None) is not None

    def _drop_expired(self) -> None:
        now = time.monotonic()
        for token in [key for key, item in self._items.items() if item.expires_at <= now]:
            del self._items[token]


store = WorkspaceStore()
