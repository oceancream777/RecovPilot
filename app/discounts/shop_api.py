"""Routes for the merchant's cart list, and the public ones the plugin calls."""

from __future__ import annotations

import time
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.discounts.api import ActiveWorkspace, never_cache
from app.discounts.shops import RazorpayAccount, Shop, ShopError
from app.discounts.workspace import (
    CONNECTED_LIFETIME_SECONDS,
    LIFETIME_SECONDS,
    Workspace,
    store,
)

router = APIRouter(prefix="/api/v1/discounts", tags=["Carts"], dependencies=[Depends(never_cache)])


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ConnectRequest(Strict):
    name: str = Field(min_length=1, max_length=60)
    key_id: str = Field(min_length=10, max_length=60)
    key_secret: SecretStr = Field(min_length=8, max_length=80)


class ShopSettings(Strict):
    wait_minutes: float = Field(ge=0, le=1440)
    show_at_checkout: bool
    max_pct: float = Field(ge=0, le=90)


class CartRequest(Strict):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[\w.\-]+$")
    order_value: float = Field(ge=1, le=1_000_000)
    item: str = Field(default="", max_length=80)
    name: str = Field(default="", max_length=60)
    phone: str = Field(default="", max_length=20)
    details: dict[str, float] = Field(default_factory=dict, max_length=20)
    signature: str = Field(default="", max_length=64, pattern=r"^[0-9a-f]*$")


class SendRequest(Strict):
    offer: str = Field(max_length=20)
    sms: bool = False


class SampleOrder(Strict):
    name: str = Field(default="", max_length=60)
    phone: str = Field(default="", max_length=20)


def _shop(workspace: ActiveWorkspace) -> Shop:
    if workspace.shop is None:
        raise HTTPException(409, "Connect a Razorpay test account first.")
    return workspace.shop


def _public(shop_id: str) -> Workspace:
    workspace = store.find_shop(shop_id)
    if workspace is None:
        raise HTTPException(404, "This shop is not connected.")
    return workspace


MyShop = Annotated[Shop, Depends(_shop)]
PublicShop = Annotated[Workspace, Depends(_public)]


# ---- the merchant, holding the workspace token ----


@router.post("/shop", status_code=201)
def connect(body: ConnectRequest, workspace: ActiveWorkspace) -> dict[str, Any]:
    """Check the keys with Razorpay, then keep them in memory only."""
    try:
        account = RazorpayAccount(body.key_id, body.key_secret.get_secret_value())
        account.verify()
    except ShopError as exc:
        raise HTTPException(422, str(exc)) from exc
    workspace.shop = Shop(name=body.name, account=account)
    workspace.expires_at = time.monotonic() + CONNECTED_LIFETIME_SECONDS
    return workspace.shop.describe()


@router.delete("/shop", status_code=204)
def disconnect(workspace: ActiveWorkspace) -> None:
    workspace.shop = None
    workspace.expires_at = time.monotonic() + LIFETIME_SECONDS


@router.get("/shop")
def cart_list(shop: MyShop) -> dict[str, Any]:
    shop.check_payments()
    return shop.describe()


@router.put("/shop")
def settings(body: ShopSettings, shop: MyShop) -> dict[str, Any]:
    shop.configure(**body.model_dump())
    return shop.describe()


@router.post("/shop/carts/{cart_id}/send")
def approve(cart_id: str, body: SendRequest, shop: MyShop) -> dict[str, Any]:
    try:
        shop.send(cart_id, body.offer, sms=body.sms)
    except ShopError as exc:
        raise HTTPException(422, str(exc)) from exc
    return shop.describe()


@router.post("/shop/carts/{cart_id}/dismiss")
def dismiss(cart_id: str, shop: MyShop) -> dict[str, Any]:
    shop.close(cart_id, "dismissed")
    return shop.describe()


# ---- the plugin, on the shop's own checkout page ----


def _checkout_view(workspace: Workspace, cart_id: str) -> dict[str, Any]:
    shop = workspace.shop
    cart = shop.carts.get(cart_id) if shop else None
    if shop is None or cart is None or not shop.show_at_checkout or cart.status != "open":
        return {"offer": None}
    price = shop.price(cart, cart.offer_id)
    return {"offer": {**price, "can_pay": cart.verified} if price["pct"] else None}


@router.post("/shops/{shop_id}/carts", status_code=202)
def cart_seen(body: CartRequest, workspace: PublicShop) -> dict[str, Any]:
    assert workspace.shop
    try:
        workspace.shop.record(
            workspace.engine, cart_id=body.id, **body.model_dump(exclude={"id"})
        )
    except ShopError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _checkout_view(workspace, body.id)


@router.post("/shops/{shop_id}/carts/{cart_id}/done", status_code=204)
def cart_done(cart_id: str, workspace: PublicShop) -> None:
    assert workspace.shop
    workspace.shop.close(cart_id, "bought")


@router.post("/shops/{shop_id}/carts/{cart_id}/pay")
def pay_at_checkout(cart_id: str, workspace: PublicShop) -> dict[str, str]:
    """The shopper takes the offer shown at checkout. The merchant allowed this in advance."""
    shop = workspace.shop
    assert shop
    cart = shop.carts.get(cart_id)
    if cart is None or not cart.verified or not (cart.link or _checkout_view(workspace, cart_id)["offer"]):
        raise HTTPException(409, "This offer is not available.")
    try:
        cart = shop.send(cart_id, cart.offer_id)
    except ShopError as exc:
        raise HTTPException(422, str(exc)) from exc
    assert cart.link
    return {"url": cart.link["url"]}


@router.post("/shops/{shop_id}/sample-order")
def sample_order(body: SampleOrder, workspace: PublicShop) -> dict[str, Any]:
    """Stand in for a shop's own server: it knows the price and signs the cart."""
    shop = workspace.shop
    assert shop
    value = float(workspace.engine.setup.features[0].default)
    cart_id = f"test-{uuid4().hex[:12]}"
    return {
        "id": cart_id, "order_value": value, "item": "Test order", "name": body.name,
        "phone": body.phone, "signature": shop.sign(cart_id, value, body.phone),
    }


@router.get("/shops/{shop_id}")
def public_shop(workspace: PublicShop) -> dict[str, Any]:
    assert workspace.shop
    return {"name": workspace.shop.name, "order_value": workspace.engine.setup.features[0].default}
