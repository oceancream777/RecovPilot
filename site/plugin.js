// RecovPilot cart plugin. Add it to a checkout page:
//   <div data-recovpilot-offer></div>
//   <script src="https://YOUR-SERVER/plugin.js" data-shop="SHOP_ID"></script>
// Then call RecovPilot.cart({...}) when checkout opens and RecovPilot.done(id)
// when the order goes through. It keeps nothing in the shopper's browser.
{
  const script = document.currentScript;
  const api = new URL(`api/v1/discounts/shops/${encodeURIComponent(script.dataset.shop)}`, script.src).href;
  const rupees = n => `₹${n.toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;
  const post = async (path, body) => {
    const response = await fetch(api + path, {
      method: 'POST', cache: 'no-store', keepalive: true,
      headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}),
    });
    const answer = response.status === 204 ? {} : await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof answer.detail === 'string' ? answer.detail : 'RecovPilot could not read this cart.');
    return answer;
  };

  const show = (id, offer) => {
    const place = document.querySelector('[data-recovpilot-offer]');
    if (!place) return;
    place.replaceChildren();
    if (!offer) return;
    const text = document.createElement('p');
    text.textContent = `${rupees(offer.saving)} off if you pay online now. `
      + (offer.on_delivery ? `Pay ${rupees(offer.pay_now)} today and ${rupees(offer.on_delivery)} on delivery.` : `You pay ${rupees(offer.pay_now)}.`);
    place.append(text);
    if (!offer.can_pay) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = `Pay ${rupees(offer.pay_now)}`;
    button.addEventListener('click', async () => {
      button.disabled = true;
      try { location.assign((await post(`/carts/${encodeURIComponent(id)}/pay`)).url); }
      catch (error) { text.textContent = error.message; button.remove(); }
    });
    place.append(button);
  };

  window.RecovPilot = {
    /** Tell RecovPilot about a cart. Resolves to the offer to show, or null. */
    async cart(cart) {
      const { offer } = await post('/carts', cart);
      show(cart.id, offer);
      return offer;
    },
    /** The shopper completed the order, so leave them alone. */
    done(id) {
      show(id, null);
      return post(`/carts/${encodeURIComponent(id)}/done`);
    },
  };
}
