{
  // The site runs in two modes with one interface. With the RecovPilot server
  // it prices orders live. Without it, it reads the files in demo/, which the
  // same engine wrote. The workspace token lives only in this variable.
  const API = 'api/v1/discounts';
  const $ = id => document.getElementById(id);
  const inr = (n, digits = 0) => (n < 0 ? '−₹' : '₹') + Math.abs(n).toLocaleString('en-IN', { maximumFractionDigits: digits, minimumFractionDigits: 0 });
  const pct = n => `${Math.round(n * 10) / 10}%`;

  /** Build an element. Strings become text, never markup. */
  const h = (tag, props = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (key === 'style') Object.assign(node.style, value);
      else if (key.startsWith('aria-')) node.setAttribute(key, value);
      else node[key] = value;
    }
    node.append(...children.filter(child => child !== null && child !== undefined));
    return node;
  };

  let setups = {};            // id -> goal, business type and the form to draw
  let live = false;
  let setup = 'retention-food';
  const demo = {};            // id -> { workspace, quotes } from demo/
  const sessions = {};        // id -> { token, workspace } on a live server
  let shopHome = null;        // the setup whose session holds the connected shop
  let request = 0;
  let placed = [];            // tape labels and the marks they belong to
  const cases = {};           // id -> { feature: value }

  const about = () => setups[setup];
  const session = () => sessions[setup];
  const workspace = () => session()?.workspace ?? demo[setup].workspace;
  const lower = text => text[0].toLowerCase() + text.slice(1);

  const call = async (path, options = {}) => {
    const { from = setup, ...request } = options;
    const token = sessions[from]?.token;
    const response = await fetch(`${API}${path}`, {
      ...request,
      cache: 'no-store',
      headers: { ...(token ? { 'X-Workspace-Token': token } : {}), ...request.headers },
    });
    if (response.status === 204) return null;
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(typeof body.detail === 'string' ? body.detail : 'The server could not do that. Check the values and try again.');
      error.status = response.status;
      throw error;
    }
    return body;
  };
  const send = (path, method, body, from = setup) => call(path, { from, method, body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } });

  // ---- the order form ----
  const choice = (name, legend, options, chosen, pick) => h('fieldset', {}, h('legend', {}, legend),
    h('div', { className: 'picks' }, ...options.map(([value, label]) => {
      const input = h('input', { type: 'radio', name, id: `f-${name}-${value}`, checked: chosen === value });
      input.addEventListener('change', () => pick(value));
      return h('label', {}, input, h('span', {}, label));
    })));

  const drawForm = () => {
    const businesses = Object.values(setups).filter(item => item.goal.id === about().goal.id);
    $('case').replaceChildren(choice('business', 'Kind of business', businesses.map(item => [item.id, item.business.label]), setup, open), ...about().features.map(feature => {
      if (live && session() && feature.name === 'order_value') {
        const input = h('input', { id: 'f-order_value', type: 'number', min: 1, max: 1000000, step: 'any', value: cases[setup].order_value });
        input.addEventListener('input', () => {
          if (input.validity.valid && input.value) { cases[setup].order_value = Number(input.value); price(); }
        });
        return h('label', {}, `${feature.label}, ₹`, input);
      }
      return choice(feature.name, feature.label, feature.choices, cases[setup][feature.name], value => { cases[setup][feature.name] = value; price(); });
    }));
  };

  const price = async () => {
    const mine = ++request;
    const chosen = setup;
    const values = { ...cases[chosen] };
    try {
      const quote = session()
        ? await send('/quote', 'POST', { case: values })
        : demo[chosen].quotes[about().features.map(feature => values[feature.name]).join('|')];
      if (mine === request && quote) drawQuote(quote);
    } catch (error) {
      if (mine !== request) return;
      if (error.status === 410) { delete sessions[chosen]; drawAll(); }
      $('reason').textContent = error.message;
    }
  };

  // ---- the answer ----
  const drawQuote = quote => {
    const pick = quote.ladder.find(item => item.id === quote.suggested);
    const none = quote.ladder[0];
    const prepaid = about().goal.id === 'prepaid';
    const share = value => `${Math.round(value * 100)}%`;
    const worth = ({ gain }) => Math.abs(gain) < 0.5 ? 'That earns about the same as no offer.' : `That earns ${inr(Math.abs(gain), 1)} ${gain < 0 ? 'less' : 'more'} than no offer.`;
    if (quote.held_back) {
      $('offer').replaceChildren(h('div', {}, h('p', { className: 'offer' }, 'No discount')));
      $('reason').textContent = quote.reason;
    } else if (prepaid) {
      // The question here is the smallest discount that works, one per way of paying.
      $('offer').replaceChildren(...quote.minimums.map(least => h('div', {},
        h('h2', {}, least.mode === 'part' ? 'To pay 20% now' : 'To pay in full'),
        h('p', { className: `offer${least.pct === null ? ' none' : ''}` }, least.pct === null ? 'Not enough' : least.pct ? `${inr(least.amount)} off` : 'No discount'),
        h('p', {}, least.pct === null ? `Even ${least.largest_pct}% off, the most tested, gets only ${share(least.best_chance)} to pay online.`
          : !least.pct ? `${share(least.chance)} pay online without one.`
          : `${least.tested ? '' : 'About '}${least.pct}% is the smallest discount that gets at least half of shoppers like this to pay online. ${worth(least)}`))));
      $('reason').textContent = `Best for profit: ${lower(pick.label)}. ${quote.reason}`;
    } else {
      const least = quote.minimums[0];
      $('offer').replaceChildren(h('div', {}, h('p', { className: 'offer' }, pick.pct ? `${inr(pick.discount_inr)} off` : 'No discount')));
      $('reason').textContent = `${quote.reason} ` + (least.pct === null ? `Even ${least.largest_pct}% off, the most tested, brings back only ${share(least.best_chance)} of customers like this.`
        : least.pct ? `The smallest discount that brings back at least half of customers like this is ${least.tested ? '' : 'about '}${least.pct}%.${least.pct === pick.pct ? '' : ` ${worth(least)}`}`
        : `${share(least.chance)} of customers like this come back without one.`);
    }
    drawTape(quote, pick);
    drawResults(quote, pick);

    const most = Math.max(1, ...quote.ladder.map(item => item.profit));
    $('ladder-lead').textContent = pick.pct
      ? `On a ${inr(quote.order_value)} order, “${pick.label}” is expected to earn ${inr(pick.gain, 1)} more than giving nothing.`
      : quote.held_back ? 'Some offers below may look better, but shoppers who refused three or more parcels never get one. That stops people collecting discounts on parcels they send back.'
      : `On a ${inr(quote.order_value)} order, giving nothing is expected to earn ${inr(none.profit, 1)}. No offer beats that by the ₹2 it takes to be worth making.`;
    $('ladder').replaceChildren(...quote.ladder.map(item => h('div', { className: `rung${item === pick ? ' on' : ''}` },
      h('div', {}, item.label, h('em', {}, prepaid ? `${share(item.convinced)} pay online, ${share(item.completion)} kept` : `${share(item.completion)} order again`)),
      h('div', { className: 'bar', style: { width: `${Math.max(0, item.profit) / most * 100}%` } }),
      h('div', { className: 'num' }, inr(item.profit, 1), h('em', {}, `${item.past_orders.toLocaleString('en-IN')} past ${about().goal.unit}`)))));
  };

  // ---- results tables: past, present, rivals, suggestion, then by customer type ----
  const present = {};          // setup -> the offer the seller gives now
  const quoteFor = values => session()
    ? send('/quote', 'POST', { case: values })
    : Promise.resolve(demo[setup].quotes[about().features.map(feature => values[feature.name]).join('|')]);
  const GROUPS = {
    prepaid: [
      ['First order, metro', { past_orders: 0, refused_orders: 0, city_tier: 1 }],
      ['First order, tier 3 or smaller', { past_orders: 0, refused_orders: 0, city_tier: 3 }],
      ['Ordered twice before, tier 2', { past_orders: 2, refused_orders: 0, city_tier: 2 }],
      ['Loyal, 8 or more orders, metro', { past_orders: 8, refused_orders: 0, city_tier: 1 }],
      ['Refused a parcel before, tier 2', { past_orders: 2, refused_orders: 1, city_tier: 2 }],
    ],
    retention: [
      ['Knows the item, you are 20% dearer', { knows_item: 1, price_gap_pct: 20, bad_last_order: 0 }],
      ['Knows the item, you are 10% dearer', { knows_item: 1, price_gap_pct: 10, bad_last_order: 0 }],
      ['Knows the item, same price as rival', { knows_item: 1, price_gap_pct: 0, bad_last_order: 0 }],
      ['Still deciding, you are 10% dearer', { knows_item: 0, price_gap_pct: 10, bad_last_order: 0 }],
      ['Last order went wrong', { knows_item: 1, price_gap_pct: 10, bad_last_order: 1 }],
    ],
  };
  const needed = least => !least ? '—'
    : least.pct === null ? `No tested discount works (up to ${least.largest_pct}%)`
    : least.pct === 0 ? 'Not needed'
    : `${least.tested ? '' : 'About '}${least.pct}% off (${inr(least.amount)})`;
  const cell = (text, extra) => h('td', {}, text, extra ? h('small', {}, extra) : null);
  const money = (value, at) => h('td', { className: 'num' }, inr(value, 1), at ? h('small', {}, at) : null);
  const vsNone = (value, none) => h('td', { className: 'num' }, Math.abs(value - none) < 0.5 ? 'Same' : `${value > none ? '+' : '−'}${inr(Math.abs(value - none), 1).replace('−', '')}`);

  const drawResults = async (quote, pick) => {
    const prepaid = about().goal.id === 'prepaid';
    const share = value => `${Math.round(value * 100)}%`;
    const chance = item => prepaid ? `${share(item.convinced)} pay online` : `${share(item.completion)} order again`;
    const none = quote.ladder[0];
    const past = quote.history;
    const byLabel = quote.ladder.find(item => item.label === past.most_common) ?? none;
    const now = quote.ladder.find(item => item.id === present[setup]) ?? byLabel;
    const select = h('select', { 'aria-label': 'What you offer now' }, ...quote.ladder.map(item => h('option', { value: item.id, selected: item.id === now.id }, item.label)));
    select.addEventListener('change', () => { present[setup] = select.value; drawResults(quote, pick); });
    const rivals = quote.rivals.length ? quote.rivals.map(rival => h('tr', {},
      h('th', { scope: 'row' }, `Competitor: ${rival.rival}`),
      cell(`${inr(rival.amount)} off (${pct(rival.pct)})`, rival.label), cell('—'),
      money(rival.profit, rival.beyond_tested ? 'at most, beyond your tested levels' : 'if you matched it'), vsNone(rival.profit, none.profit)))
      : [h('tr', {}, h('th', { scope: 'row' }, 'Competitors'), h('td', { colSpan: 4, className: 'no' }, session() ? 'No rival offers yet. Add them under What rivals are showing.' : 'No rival offers preset for this kind of business.'))];
    $('results').replaceChildren(
      h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', {}, 'Discount'), h('th', {}, 'Chance it works'), h('th', { className: 'num' }, 'Expected profit per order'), h('th', { className: 'num' }, 'Against no offer'))),
      h('tbody', {},
        h('tr', {}, h('th', { scope: 'row' }, 'Your past'), cell(`${inr(past.average_inr)} off on average`, `Most often: ${past.most_common} (${Math.round(past.most_common_share)}% of ${past.orders.toLocaleString('en-IN')} similar orders)`), cell('—'), money(past.profit, 'your past mix'), vsNone(past.profit, none.profit)),
        h('tr', {}, h('th', { scope: 'row' }, 'Your present'), h('td', {}, select, h('small', {}, 'Choose what you give now')), cell(chance(now)), money(now.profit), vsNone(now.profit, none.profit)),
        ...rivals,
        h('tr', { className: 'us' }, h('th', { scope: 'row' }, 'Our suggestion'), cell(h('b', {}, pick.pct ? `${pick.label} (${inr(pick.discount_inr)})` : 'No discount'), quote.held_back ? 'Held back: three or more refused parcels' : null), cell(chance(pick)), money(pick.profit), vsNone(pick.profit, none.profit))));

    const mine = request;
    const base = { ...cases[setup] };
    const groups = GROUPS[about().goal.id];
    $('groups-title').textContent = prepaid ? 'Paying 20% now or in full: discount needed, by customer type' : 'Keeping customers: the smallest discount needed, by customer type';
    $('groups-lead').textContent = `Each row is a ${inr(base.order_value)} order, learned from ${session() && workspace().source === 'upload' ? 'your' : 'the'} order history. “Not needed” means more than half do it without a discount. The smallest discount that works can still earn less than giving nothing, so the last column shows what pays.`;
    let quotes;
    try { quotes = await Promise.all(groups.map(([, values]) => quoteFor({ ...base, ...values }))); } catch { return; }
    if (mine !== request) return;
    const rows = groups.map(([label], i) => {
      const q = quotes[i];
      if (!q) return h('tr', {}, h('th', { scope: 'row' }, label), h('td', { colSpan: 3, className: 'no' }, 'Not in the demo grid'));
      const best = q.ladder.find(item => item.id === q.suggested);
      const bestCell = cell(best.pct ? best.label : 'No discount', best.pct ? `+${inr(best.gain, 1)} an order against no offer` : null);
      if (prepaid) {
        const part = q.minimums.find(m => m.mode === 'part');
        const full = q.minimums.find(m => m.mode === 'full');
        return h('tr', {}, h('th', { scope: 'row' }, label), cell(needed(part)), cell(needed(full)), bestCell);
      }
      return h('tr', {}, h('th', { scope: 'row' }, label), cell(needed(q.minimums[0])), bestCell, cell(chance(q.ladder[0]), 'without any offer'));
    });
    $('groups').replaceChildren(
      h('thead', {}, h('tr', {}, h('th', {}, 'Customer type'),
        ...(prepaid ? [h('th', {}, 'To pay 20% now'), h('th', {}, 'To pay in full'), h('th', {}, 'Best for profit')]
          : [h('th', {}, 'Smallest discount that keeps them'), h('th', {}, 'Best for profit'), h('th', {}, 'Come back anyway')]))),
      h('tbody', {}, ...rows));
  };

  const drawTape = (quote, pick) => {
    const rivals = quote.rivals;
    const furthest = Math.max(...quote.ladder.map(item => item.pct), quote.history.average_pct, ...rivals.map(rival => rival.pct));
    const step = furthest > 25 ? 10 : 5;
    const end = Math.ceil(furthest / step) * step + (furthest % step ? 0 : step);
    const at = value => value / end * 100;
    placed = [];
    const lane = (kind, marks, title, detail) => {
      const text = h('div', { className: 'txt' }, h('b', {}, title), h('span', {}, detail));
      placed.push({ text, from: at(Math.min(...marks)), to: at(Math.max(...marks)) });
      return h('div', { className: `lane ${kind}` }, ...marks.map(mark => h('i', { style: { left: `${at(mark)}%` } })), text);
    };
    const same = rivals.length > 1 && rivals.every(rival => Math.round(rival.amount) === Math.round(rivals[0].amount));
    const rivalText = !rivals.length ? 'No rival offer fits this order'
      : same ? `${rivals.map(rival => rival.rival).join(', ')}: ${inr(rivals[0].amount)}`
      : rivals.map(rival => `${rival.rival} ${inr(rival.amount)}`).join(', ');
    const past = quote.history;
    const ticks = [];
    const minor = step / 5;
    for (let value = 0; value <= end; value += minor) ticks.push(h('i', { className: value % step ? '' : 'big', style: { left: `${at(value)}%` } }));
    for (let value = 0; value <= end; value += step) ticks.push(h('span', { className: value === end ? 'end' : '', style: { left: `${at(value)}%` } }, `${value}%`));
    $('tape').replaceChildren(
      lane('', [past.average_pct], `You give ${inr(past.average_inr)} on average`, `Earns ${inr(past.profit, 1)} an order`),
      lane('rival', rivals.length ? rivals.map(rival => rival.pct) : [0], rivalText,
        rivals.length ? `Matching ${rivals[0].rival} earns ${inr(rivals[0].profit, 1)}${rivals[0].beyond_tested ? ' at most' : ''}` : session() ? 'Add one below' : 'None preset'),
      lane('pick', [pick.pct], pick.pct ? `Give ${pick.label}` : 'Give nothing', `Earns ${inr(pick.profit, 1)} an order`),
      h('div', { className: 'ruler', 'aria-hidden': 'true' }, ...ticks));
    placeLabels();
  };

  /** Put each tape label on the roomier side of its marks, always on screen. */
  const placeLabels = () => {
    const width = $('tape').clientWidth;
    for (const { text, from, to } of placed) {
      const flip = from > 100 - to;
      const left = flip ? from / 100 * width - 12 - text.offsetWidth : to / 100 * width + 12;
      text.style.left = `${Math.max(0, Math.min(left, width - text.offsetWidth))}px`;
      text.style.textAlign = flip ? 'right' : 'left';
    }
  };

  // ---- proof, rivals, notes ----
  const drawWorkspace = () => {
    const data = workspace();
    const proof = data.evidence;
    const today = proof.per_100_vs_today;
    const none = proof.per_100_vs_no_offer;
    const sample = data.source === 'sample';
    $('proof-title').textContent = !proof.proven ? 'Not yet proven against today’s discounts'
      : sample ? 'On made-up orders, it beats today’s discounts' : 'It beats today’s discounts';
    $('proof-lead').textContent = `Each of ${proof.tested_on.toLocaleString('en-IN')} past ${about().goal.unit} was priced by a model that had not seen it, then checked against what happened. `
      + (sample ? 'These customers are made up for the demo, and so is how they react to price. This shows the method works, not what your business would earn.' : '')
      + (!sample && !proof.randomised ? 'Your past discounts were not given at random, so treat this as an estimate. A small random test would settle it.' : '');
    const range = item => `The gain is likely between ${inr(item.low)} and ${inr(item.high)}${item.low <= 0 && item.high >= 0 ? ', so there may be no gain' : ''}`;
    $('proof').replaceChildren(h('div', { className: 'figures' },
      h('div', {}, h('b', {}, inr(Math.abs(today.gain))), `${today.gain < 0 ? 'less' : 'more'} per 100 ${about().goal.unit} than today’s discounts. `, range(today), '.'),
      h('div', {}, h('b', {}, inr(Math.abs(none.gain))), `${none.gain < 0 ? 'less' : 'more'} per 100 ${about().goal.unit} than giving no discounts. `, range(none), '.'),
      h('div', {}, h('b', {}, `${Math.round(proof.offers_suggested_pct)}%`), `of ${about().goal.unit} get an offer. Today it is ${Math.round(proof.offers_given_today_pct)}%.`)));
    $('segment-lead').textContent = `Share of past ${about().goal.unit} that ended as “${lower(about().goal.outcome)}”, without and with an offer.`;
    $('segments').replaceChildren(...data.segments.map(group => h('div', { className: 'pair' },
      h('b', {}, group.label),
      h('section', {},
        h('div', {}, h('i', { style: { width: `${group.without}%` } }), h('span', {}, `${Math.round(group.without)}% without an offer`)),
        h('div', { className: 'with' }, h('i', { style: { width: `${group.with}%` } }), h('span', {}, `${Math.round(group.with)}% with an offer`))))));

    $('rivals').replaceChildren(...(data.rivals.length ? [] : [h('p', {}, live ? 'No rival offers yet. Add the ones your customers see.' : 'No rival offers are preset for this kind of business. On your own server you can add the ones your customers see.')]), ...data.rivals.map((rival, index) => {
      const remove = session() ? h('button', { type: 'button', className: 'quiet', 'aria-label': `Remove ${rival.rival} ${rival.label}` }, 'Remove') : null;
      remove?.addEventListener('click', () => saveRivals(data.rivals.filter((_, i) => i !== index)));
      const seen = /^https:/.test(rival.source) ? h('a', { href: rival.source }, `Seen ${rival.seen_on}`) : null;
      return h('div', { className: 'rivalrow' }, h('b', {}, rival.rival),
        h('span', {}, rival.label, rival.min_order ? h('small', {}, ` on orders over ${inr(rival.min_order)}`) : null),
        h('small', {}, rival.condition, remove && seen ? '. ' : null, remove ? seen : null),
        remove ?? seen ?? h('span'));
    }));
    $('rival-form').hidden = !session();
    $('upload').hidden = !live;
    $('hosted-note').hidden = live;
    $('carts-note').hidden = live;
    $('connect').hidden = !session() || shopHome !== null;
    $('delete').hidden = sample;
    $('template').href = `${API}/template?${query()}`;
    $('failure-label').textContent = about().goal.failure_label;
    $('margin').value = data.economics.margin_pct;
    $('failure').value = data.economics.failure_cost;
    $('funded').value = data.economics.funded_share * 100;
    $('notes').replaceChildren(...data.notes.map(note => h('p', {}, note)));
    $('source').textContent = sample
      ? `${about().business.demo_brand} is a made-up brand with ${data.orders.toLocaleString('en-IN')} synthetic ${about().goal.unit}. Earnings assume a ${pct(data.economics.margin_pct)} margin and ${inr(data.economics.failure_cost)} lost on each ${about().goal.id === 'prepaid' ? 'refused parcel' : 'customer who does not return'}`
        + (data.economics.funded_share < 1 ? `, with the brand paying ${pct(data.economics.funded_share * 100)} of each discount.` : '.')
      : `Showing ${data.orders.toLocaleString('en-IN')} of your ${about().goal.unit}. This data is deleted within ${data.expires_in_minutes} minutes.`;
  };

  const query = (more = {}) => new URLSearchParams({ goal: about().goal.id, business: about().business.id, ...more });

  const drawAll = () => {
    $('question').textContent = about().goal.question;
    for (const button of $('goals').children) button.setAttribute('aria-pressed', button.dataset.id === about().goal.id);
    drawForm();
    drawWorkspace();
    price();
  };

  /** Show one goal and business type, loading its demo the first time. */
  const open = async id => {
    const mine = setup = id;
    ++request;
    if (!demo[id]) {
      const response = await fetch(`demo/${id}.json`).catch(() => null);
      if (!response?.ok) { $('reason').textContent = 'This demo did not load. Choose it again to retry.'; return; }
      demo[id] = await response.json();
    }
    if (mine !== setup) return;
    const focused = document.activeElement?.id;
    drawAll();
    if (focused) $(focused)?.focus({ preventScroll: true });
    if (live && !sessions[id]) openSample(id).catch(() => {});
  };

  const saveRivals = async rivals => {
    const kept = rivals.map(({ rival, label, pct, flat, cap, min_order, condition, source, seen_on }) => ({ rival, label, pct, flat, cap, min_order, condition, source, seen_on }));
    $('rival-error').textContent = '';
    try {
      session().workspace = await send('/rivals', 'PUT', { rivals: kept });
      drawWorkspace();
      price();
      return true;
    } catch (error) {
      $('rival-error').textContent = error.message;
      return false;
    }
  };

  const openSample = async id => {
    const { token, ...data } = await call(`/workspaces/sample?${new URLSearchParams({ goal: setups[id].goal.id, business: setups[id].business.id })}`, { method: 'POST' });
    if (sessions[id]) return;
    sessions[id] = { token, workspace: data };
    if (id === setup) drawAll();
  };

  const forget = id => {
    const token = sessions[id]?.token;
    delete sessions[id];
    return token && fetch(`${API}/workspace`, { method: 'DELETE', headers: { 'X-Workspace-Token': token }, keepalive: true }).catch(() => {});
  };

  // ---- carts ----
  const shopCall = (path, method = 'GET', body) => body ? send(`/shop${path}`, method, body, shopHome) : call(`/shop${path}`, { method, from: shopHome });

  const drawShop = shop => {
    $('connect').hidden = true;
    $('shop').hidden = false;
    const home = setups[shopHome];
    const sample = sessions[shopHome]?.workspace.source === 'sample';
    $('shop-status').textContent = `${shop.name} is connected with ${shop.key_hint}. Discounts come from “${home.goal.label}” for ${lower(home.business.label)}, trained on ${sample ? 'made-up customers' : 'your data'}. Keep this page open, because closing it disconnects the shop.`;
    const page = new URL('.', location.href).href;
    $('test-shop').href = `shop.html?shop=${encodeURIComponent(shop.id)}`;
    $('snippet').textContent = [
      '<div data-recovpilot-offer></div>',
      `<script src="${page}plugin.js" data-shop="${shop.id}"></script>`,
      '<script>',
      '  // When checkout opens. Your server makes the signature.',
      `  RecovPilot.cart({ id: "ORDER-1", order_value: 1500, item: "Blue shirt", name: "Asha", phone: "9876543210",`,
      `    details: { ${home.features.slice(1).map(item => `${item.name}: ${item.default}`).join(', ')} }, signature: "..." });`,
      '  // When the order goes through:',
      '  // RecovPilot.done("ORDER-1");',
      '</script>',
      '',
      'Signature, made on your server (never in the page):',
      'HMAC-SHA256 of "id|order_value|phone", such as "ORDER-1|1500.00|9876543210", as hex.',
      `Signing secret: ${shop.signing_secret}`,
    ].join('\n');
    drawCarts(shop);
  };

  const states = { shopping: 'At checkout', open: 'Left without paying', sent: 'Link ready', paid: 'Paid', bought: 'Bought without a link', dismissed: 'Dismissed' };
  const drawCarts = shop => {
    // A list that redraws under someone's cursor loses their choice.
    if ($('carts').contains(document.activeElement) && document.activeElement.tagName === 'SELECT') return;
    const chosen = Object.fromEntries([...$('carts').querySelectorAll('select')].map(item => [item.dataset.cart, item.value]));
    const act = async (path, body) => {
      $('cart-error').textContent = '';
      try { drawCarts(await shopCall(`/carts/${encodeURIComponent(path[0])}/${path[1]}`, 'POST', body ?? {})); }
      catch (error) { $('cart-error').textContent = error.message; }
    };
    if (!shop.carts.length) return $('carts').replaceChildren(h('p', {}, 'No carts yet. Open the test shop, enter a name and number, and leave without paying.'));
    $('carts').replaceChildren(...shop.carts.map(cart => {
      const title = h('div', {}, h('b', {}, `${cart.item || 'Order'}, ${inr(cart.order_value, 2)}`),
        h('small', {}, [cart.name, cart.phone].filter(Boolean).join(', ') || 'No contact details'),
        cart.verified ? null : h('small', { className: 'warn' }, 'Amount not signed by your server. Check it against the order.'));
      const state = h('div', {}, h('b', {}, states[cart.status]), h('small', {}, cart.minutes < 1 ? 'Just now' : `${cart.minutes} min ago`));
      const actions = h('div', { className: 'actions' });
      if (cart.status === 'open' || cart.status === 'shopping') {
        const pick = h('select', { 'aria-label': `Discount for ${cart.name || cart.id}` }, ...cart.offers.map(offer => h('option', { value: offer.id },
          `${offer.offer}${offer.id === cart.suggested ? ' (suggested)' : ''}: pay ${inr(offer.pay_now, 2)}${offer.on_delivery ? ' now' : ''}`)));
        pick.dataset.cart = cart.id;
        pick.value = chosen[cart.id] ?? cart.suggested;
        const approve = h('button', { type: 'button', disabled: cart.status === 'shopping' }, 'Approve and make link');
        approve.addEventListener('click', () => { approve.disabled = true; act([cart.id, 'send'], { offer: pick.value }); });
        const drop = h('button', { type: 'button', className: 'quiet' }, 'Dismiss');
        drop.addEventListener('click', () => act([cart.id, 'dismiss']));
        actions.append(pick, approve);
        if (cart.phone && cart.status === 'open') {
          const text = h('button', { type: 'button', className: 'quiet' }, 'Approve and let Razorpay text it');
          text.addEventListener('click', () => { text.disabled = true; act([cart.id, 'send'], { offer: pick.value, sms: true }); });
          actions.append(text);
        }
        actions.append(drop, h('small', {}, cart.repeat ? 'This number already had a discount, so it gets none.' : cart.reason));
      } else if (cart.link) {
        if (cart.status === 'sent' && cart.whatsapp) actions.append(
          h('a', { className: 'button', href: cart.whatsapp, target: '_blank', rel: 'noopener' }, 'Send on WhatsApp'),
          h('a', { className: 'button quiet', href: cart.sms }, 'Send by SMS'));
        actions.append(h('a', { href: cart.link.url, target: '_blank', rel: 'noopener' }, cart.link.url),
          h('small', {}, `${cart.link.offer}. ${inr(cart.link.pay_now, 2)} to pay.${cart.link.sms ? ' Razorpay was asked to text it.' : ''}`));
      }
      return h('div', { className: 'cart' }, title, state, actions);
    }));
  };

  const forgetShop = message => {
    shopHome = null;
    $('shop').hidden = true;
    $('connect').hidden = !session();
    $('connect-error').textContent = message ?? '';
  };

  setInterval(async () => {
    if (!shopHome || document.hidden) return;
    const home = shopHome;
    try { const shop = await shopCall(''); if (home === shopHome) drawCarts(shop); }
    catch (error) { if (home === shopHome && (error.status === 410 || error.status === 409)) forgetShop('The shop was disconnected. Connect it again.'); }
  }, 5000);

  $('connect').addEventListener('submit', async event => {
    event.preventDefault();
    const button = $('connect-button');
    const home = setup;
    button.disabled = true;
    $('connect-error').textContent = '';
    try {
      const shop = await send('/shop', 'POST', { name: $('shop-name').value, key_id: $('key-id').value, key_secret: $('key-secret').value }, home);
      event.target.reset();
      shopHome = home;
      $('wait').value = shop.wait_minutes;
      $('max-pct').value = shop.max_pct;
      $('at-checkout').checked = shop.show_at_checkout;
      drawShop(shop);
    } catch (error) { $('connect-error').textContent = error.message; }
    button.disabled = false;
  });

  $('shop-settings').addEventListener('submit', async event => {
    event.preventDefault();
    $('cart-error').textContent = '';
    try { drawShop(await shopCall('', 'PUT', { wait_minutes: Number($('wait').value), max_pct: Number($('max-pct').value), show_at_checkout: $('at-checkout').checked })); }
    catch (error) { $('cart-error').textContent = error.message; }
  });

  $('disconnect').addEventListener('click', async () => {
    await shopCall('', 'DELETE').catch(() => {});
    forgetShop();
  });

  // ---- events ----
  $('case').addEventListener('submit', event => event.preventDefault());

  $('rival-form').addEventListener('submit', async event => {
    event.preventDefault();
    const amount = Number($('rival-amount').value);
    const percent = $('rival-type').value === 'pct';
    const cap = Number($('rival-cap').value) || null;
    const label = (percent ? `${amount}% off` : `${inr(amount)} off`) + (cap ? ` up to ${inr(cap)}` : '');
    const added = await saveRivals([...workspace().rivals, {
      rival: $('rival-name').value, label, pct: percent ? amount : 0, flat: percent ? 0 : amount, cap, min_order: Number($('rival-min').value) || 0,
    }]);
    if (added) event.target.reset();
  });

  $('upload').addEventListener('submit', async event => {
    event.preventDefault();
    const file = $('file').files[0];
    const button = $('upload-button');
    const chosen = setup;
    button.disabled = true;
    $('upload-status').textContent = 'Learning from your customers. This takes a few seconds.';
    try {
      const settings = query({ margin_pct: $('margin').value, failure_cost: $('failure').value, funded_share: Number($('funded').value) / 100 });
      const { token, ...data } = await call(`/workspaces?${settings}`, { method: 'POST', body: file, headers: { 'Content-Type': 'text/csv' } });
      forget(chosen);
      if (chosen === shopHome) forgetShop('Your new data is loaded. Connect the shop again to use it.');
      sessions[chosen] = { token, workspace: data };
      $('file').value = '';
      $('upload-status').textContent = `Learned from ${data.orders.toLocaleString('en-IN')} ${setups[chosen].goal.unit}. The calculator above now uses your data.`;
      drawAll();
    } catch (error) { $('upload-status').textContent = error.message; }
    button.disabled = false;
  });

  $('delete').addEventListener('click', async () => {
    await forget(setup);
    if (setup === shopHome) forgetShop();
    $('upload-status').textContent = 'Your data was deleted. The demo is back.';
    drawAll();
    openSample(setup).catch(() => {});
  });

  addEventListener('pagehide', () => Object.keys(sessions).forEach(forget));

  const start = async saved => {
    setups = Object.fromEntries((await (await fetch('demo/index.json')).json()).map(item => [item.id, item]));
    for (const [id, item] of Object.entries(setups)) {
      cases[id] = Object.fromEntries(item.features.map(feature => [feature.name, saved?.cases?.[id]?.[feature.name] ?? feature.default]));
    }
    const goals = new Map(Object.values(setups).map(item => [item.goal.id, item.goal]));
    $('goals').replaceChildren(...[...goals.values()].map(goal => {
      const button = h('button', { type: 'button' }, goal.label);
      button.dataset.id = goal.id;
      button.addEventListener('click', () => {
        $('upload-status').textContent = '';
        const same = `${goal.id}-${about().business.id}`;
        open(setups[same] ? same : Object.keys(setups).find(id => setups[id].goal.id === goal.id));
      });
      return button;
    }));
    await open(setups[saved?.setup] ? saved.setup : setup);
    try { live = Array.isArray(await call('/setups')); } catch { live = false; }
    if (live) open(setup);
  };
  const watchTape = new ResizeObserver(() => placeLabels());
  watchTape.observe($('tape'));
  document.fonts?.ready.then(placeLabels);
  const boot = saved => start(saved).catch(() => { $('reason').textContent = 'The demo did not load. Reload the page to try again.'; });
  window.claude?.hot?.snapshot?.(() => ({ setup, cases }));
  window.claude?.hot?.ready ? window.claude.hot.ready(boot) : boot(window.claude?.hot?.data);
}
