"""A shop's Razorpay test account and its carts, held only in server memory."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import RLock
from typing import Any
from urllib.parse import quote as url_quote
from uuid import uuid4

import razorpay
import requests

from app.discounts.engine import DiscountEngine
from app.discounts.goals import PART_UPFRONT_SHARE

MAX_CARTS = 500
LINK_LIFETIME_SECONDS = 24 * 60 * 60
STATUS_CHECK_SECONDS = 20
RAZORPAY_TIMEOUT_SECONDS = 10


class ShopError(ValueError):
    """A problem the merchant can act on."""


def indian_phone(raw: str) -> str:
    """Return +91 and ten digits, or an empty string when none was given."""
    digits = re.sub(r"\D", "", raw)
    if not digits:
        return ""
    digits = digits.removeprefix("0") if len(digits) == 11 else digits
    digits = digits.removeprefix("91") if len(digits) == 12 else digits
    if not re.fullmatch(r"[6-9]\d{9}", digits):
        raise ShopError("Enter a 10-digit Indian mobile number.")
    return f"+91{digits}"


class RazorpayAccount:
    """One merchant's own test keys. They are never logged or sent back."""

    def __init__(self, key_id: str, key_secret: str) -> None:
        if not key_id.startswith("rzp_test_"):
            raise ShopError("Use test keys, which start with rzp_test_. Live keys are not accepted.")
        self.key_hint = f"rzp_test_…{key_id[-4:]}"
        self._links = razorpay.Client(auth=(key_id, key_secret)).payment_link

    def _call(self, method: str, *args: Any) -> dict[str, Any]:
        try:
            return getattr(self._links, method)(*args, timeout=RAZORPAY_TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            raise ShopError("Razorpay could not be reached. Try again in a minute.") from exc
        except (razorpay.errors.BadRequestError, razorpay.errors.GatewayError, razorpay.errors.ServerError) as exc:
            reason = re.sub(r"rzp_(?:test|live)_\w+", "[key]", str(exc))[:200]
            raise ShopError(f"Razorpay said: {reason or 'the request failed'}") from exc
        except ValueError as exc:
            raise ShopError("Razorpay sent an answer that could not be read. Try again.") from exc

    def verify(self) -> None:
        self._call("all", {"count": 1})

    def create_link(self, payload: dict[str, Any]) -> dict[str, Any]:
        link = self._call("create", payload)
        if not str(link.get("short_url", "")).startswith("https://"):
            raise ShopError("Razorpay did not return a payment link. Try again.")
        return link

    def link_status(self, link_id: str) -> str:
        return str(self._call("fetch", link_id).get("status", ""))


@dataclass
class Cart:
    id: str
    order_value: float
    item: str
    name: str
    phone: str
    verified: bool
    quote: dict[str, Any]
    offer_id: str
    repeat: bool
    seen_at: float
    status: str = "open"  # open | sent | paid | bought | dismissed
    link: dict[str, Any] | None = None
    checked_at: float = 0.0


@dataclass
class Shop:
    name: str
    account: RazorpayAccount
    id: str = field(default_factory=lambda: secrets.token_urlsafe(12))
    signing_secret: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    wait_minutes: float = 15
    show_at_checkout: bool = False
    max_pct: float = 20
    carts: OrderedDict[str, Cart] = field(default_factory=OrderedDict)
    discounted_phones: set[str] = field(default_factory=set)
    lock: RLock = field(default_factory=RLock)

    # ---- carts coming in ----------------------------------------------

    def sign(self, cart_id: str, order_value: float, phone: str) -> str:
        """The shop's own server signs a cart so a shopper cannot change its price."""
        message = f"{cart_id}|{order_value:.2f}|{phone}".encode()
        return hmac.new(self.signing_secret.encode(), message, hashlib.sha256).hexdigest()

    def record(
        self, engine: DiscountEngine, *, cart_id: str, order_value: float, phone: str,
        name: str, item: str, details: dict[str, float], signature: str,
    ) -> Cart:
        verified = hmac.compare_digest(self.sign(cart_id, order_value, phone), signature)
        phone = indian_phone(phone)
        case = {feature.name: feature.default for feature in engine.setup.features}
        case.update({key: value for key, value in details.items() if key in case})
        case["order_value"] = order_value
        quote = engine.quote(case)
        with self.lock:
            known = self.carts.get(cart_id)
            if known and (known.status != "open" or (known.verified and not verified)):
                return known
            repeat = bool(phone) and phone in self.discounted_phones
            cart = Cart(
                id=cart_id, order_value=order_value, item=item, name=name, phone=phone,
                verified=verified, quote=quote, repeat=repeat, seen_at=time.time(),
                offer_id="none" if repeat else self._allowed_offer(quote),
            )
            self.carts[cart_id] = cart
            while len(self.carts) > MAX_CARTS:
                self.carts.popitem(last=False)
            return cart

    def _allowed_offer(self, quote: dict[str, Any]) -> str:
        """The engine's suggestion, or the best offer under the merchant's limit."""
        rungs = {rung["id"]: rung for rung in quote["ladder"]}
        if rungs[quote["suggested"]]["pct"] <= self.max_pct:
            return quote["suggested"]
        allowed = [rung for rung in rungs.values() if rung["pct"] <= self.max_pct]
        return max(allowed, key=lambda rung: rung["profit"])["id"]

    def configure(self, *, wait_minutes: float, show_at_checkout: bool, max_pct: float) -> None:
        """A lower limit applies at once to carts that have no link yet."""
        with self.lock:
            self.wait_minutes, self.show_at_checkout, self.max_pct = wait_minutes, show_at_checkout, max_pct
            for cart in self.carts.values():
                if cart.status == "open" and not cart.repeat:
                    cart.offer_id = self._allowed_offer(cart.quote)

    # ---- offers going out ---------------------------------------------

    def price(self, cart: Cart, offer_id: str) -> dict[str, Any]:
        rung = next((rung for rung in cart.quote["ladder"] if rung["id"] == offer_id), None)
        if rung is None:
            raise ShopError("Choose one of the offers shown for this cart.")
        saving = round(cart.order_value * rung["pct"] / 100, 2)
        total = round(cart.order_value - saving, 2)
        now = round(total * PART_UPFRONT_SHARE, 2) if rung["mode"] == "part" else total
        return {"offer": rung["label"], "pct": rung["pct"], "saving": saving, "pay_now": now,
                "on_delivery": round(total - now, 2)}

    def send(self, cart_id: str, offer_id: str, *, sms: bool = False) -> Cart:
        """Create the payment link once. Asking again returns the same link."""
        with self.lock:
            cart = self.carts.get(cart_id)
            if cart is None:
                raise ShopError("This cart is no longer in the list.")
            if cart.link:
                return cart
            if cart.status != "open":
                raise ShopError("This cart is already closed.")
            price = self.price(cart, offer_id)
            if price["pct"] and cart.phone in self.discounted_phones:
                raise ShopError("This number already had a discount. Send the link without one.")
            if price["pay_now"] < 1:
                raise ShopError("Razorpay needs a payment of at least ₹1.")
            payload: dict[str, Any] = {
                "amount": round(price["pay_now"] * 100),
                "currency": "INR",
                "reference_id": uuid4().hex,
                "description": f"{cart.item or 'Your order'} from {self.name}"[:200],
                "expire_by": int(time.time()) + LINK_LIFETIME_SECONDS,
                "reminder_enable": False,
                "notify": {"sms": bool(sms and cart.phone), "email": False},
                "notes": {"cart_id": cart.id, "discount": price["offer"], "order_value": str(cart.order_value)},
            }
            if cart.phone:
                payload["customer"] = {"name": cart.name or "Customer", "contact": cart.phone}
            link = self.account.create_link(payload)
            cart.offer_id, cart.status = offer_id, "sent"
            cart.link = {"id": link["id"], "url": link["short_url"], "sms": payload["notify"]["sms"], **price}
            if price["pct"] and cart.phone:
                self.discounted_phones.add(cart.phone)
            return cart

    def message(self, cart: Cart) -> str:
        assert cart.link
        link = cart.link
        lines = [f"Hi {cart.name or 'there'}, your {cart.item or 'order'} from {self.name} is still waiting."]
        if link["saving"]:
            lines.append(f"Take ₹{link['saving']:,.0f} off if you pay within 24 hours.")
        rest = f" and ₹{link['on_delivery']:,.0f} on delivery" if link["on_delivery"] else ""
        lines.append(f"Pay ₹{link['pay_now']:,.0f} now{rest}: {link['url']}")
        return " ".join(lines)

    def close(self, cart_id: str, status: str) -> None:
        with self.lock:
            cart = self.carts.get(cart_id)
            if cart and cart.status in {"open", "sent"}:
                cart.status = status

    # ---- the merchant's list ------------------------------------------

    def check_payments(self) -> None:
        """Ask Razorpay which sent links were paid. A failed check waits for the next one."""
        now = time.time()
        due = [cart for cart in list(self.carts.values())
               if cart.link and cart.status == "sent" and now - cart.checked_at > STATUS_CHECK_SECONDS]
        for cart in due[:5]:
            cart.checked_at = now
            try:
                if self.account.link_status(cart.link["id"]) == "paid":  # type: ignore[index]
                    self.close(cart.id, "paid")
            except ShopError:
                return

    def describe(self) -> dict[str, Any]:
        now = time.time()
        rows = []
        for cart in reversed(list(self.carts.values())):
            waited = now - cart.seen_at
            text = self.message(cart) if cart.link else ""
            rows.append({
                "id": cart.id, "item": cart.item, "name": cart.name, "phone": cart.phone,
                "order_value": cart.order_value, "verified": cart.verified, "repeat": cart.repeat,
                "status": "shopping" if cart.status == "open" and waited < self.wait_minutes * 60 else cart.status,
                "minutes": int(waited // 60), "suggested": cart.offer_id, "reason": cart.quote["reason"],
                "offers": [{"id": rung["id"], **self.price(cart, rung["id"])} for rung in cart.quote["ladder"]
                           if not cart.repeat or rung["id"] == "none"],
                "link": cart.link,
                "whatsapp": f"https://wa.me/{cart.phone[1:]}?text={url_quote(text)}" if text and cart.phone else "",
                "sms": f"sms:{cart.phone}?body={url_quote(text)}" if text and cart.phone else "",
            })
        return {
            "id": self.id, "name": self.name, "key_hint": self.account.key_hint,
            "signing_secret": self.signing_secret, "wait_minutes": self.wait_minutes,
            "show_at_checkout": self.show_at_checkout, "max_pct": self.max_pct, "carts": rows,
        }
