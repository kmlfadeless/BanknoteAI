// Chat page: renders the history, deletes the chat, the buttons (banknote / coin, modern / old / don't know) and
// sends what the customer writes (JSON), or their photos with or without words (a form).
// Assistant text supports **bold**, [links](https://...) and line breaks.
(() => {
  const script = document.currentScript;
  const list = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("text");
  const kindPicker = document.getElementById("kind-picker");
  const kindWants = document.getElementById("kind-wants"); // "Tell me about its history", "I want to buy one"
  let wants = {}; // what was ticked at the start of this chat (from the server)
  const periodPicker = document.getElementById("period-picker");
  const photoPanel = document.getElementById("photo-panel"); // null: this deployment reads no photos
  const photoFiles = document.getElementById("photo-files");
  const photoPreviews = document.getElementById("photo-previews");
  const photoProblem = document.getElementById("photo-problem");
  // One primary action: the composer's Send button sends the text, the chosen photos, or both.
  const sendButton = document.getElementById("send");
  let photos = []; // the photos chosen (sent with the Send button)
  const placeholder = input.placeholder;
  // The keys for pasting a photo (shown as keycaps in the panel); touch screens get no keyboard hints.
  const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const PASTE_KEYS = MAC ? "⌘+V" : "Ctrl+V";
  const TOUCH_ONLY = window.matchMedia("(hover: none) and (pointer: coarse)").matches;
  document.querySelectorAll("[data-paste-modifier]").forEach((key) => {
    key.textContent = MAC ? "⌘" : "Ctrl";
    if (MAC) key.setAttribute("title", "Command");
  });

  const escape = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const render = (text) =>
    escape(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[([^\]]+)\]\((https:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/\n/g, "<br>");

  function add(role, text, state = "") {
    const div = document.createElement("div");
    div.className = `msg msg-${role}` + (state ? ` msg-${state}` : "");
    div.innerHTML = render(text);
    list.appendChild(div);
    return div;
  }

  // While a request runs: a spinning coin, the step the assistant is on right now (asked from the server about once
  // a second: the graph's steps in plain words), the steps already done with a tick, the seconds so far, and a
  // moving bar. Removed when the answer comes.
  function working() {
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-working";
    div.setAttribute("role", "status");
    div.setAttribute("aria-live", "polite");
    div.innerHTML =
      '<div class="working-head"><span class="working-coin" aria-hidden="true"></span>' +
      '<span class="working-now">Working on it</span><span class="working-time"></span></div>' +
      '<ul class="working-done"></ul><div class="working-bar" aria-hidden="true"><span></span></div>';
    list.appendChild(div);
    const now = div.querySelector(".working-now");
    const done = div.querySelector(".working-done");
    const time = div.querySelector(".working-time");
    const started = Date.now();
    let shown = [];
    let stopped = false;

    function show(steps) {
      if (!steps.length || steps.join("|") === shown.join("|")) return;
      done.innerHTML = "";
      steps.slice(0, -1).forEach((step) => {
        const li = document.createElement("li");
        li.textContent = step;
        if (!shown.includes(step)) li.className = "fresh";
        done.appendChild(li);
      });
      const current = steps[steps.length - 1];
      if (now.textContent !== current) {
        now.classList.remove("changed");
        void now.offsetWidth; // restart the fade-in
        now.textContent = current;
        now.classList.add("changed");
      }
      shown = steps;
      }

    const tick = setInterval(() => {
      const seconds = Math.round((Date.now() - started) / 1000);
      time.textContent = seconds >= 2 ? `${seconds} s` : "";
    }, 500);
    async function poll() {
      if (stopped) return;
      try {
        const response = await fetch(script.dataset.progressUrl, { cache: "no-store" });
        if (response.ok) {
          const progress = await response.json();
          if (!stopped && progress.running) show(progress.steps);
        }
      } catch (error) {
        // the animation goes on without the step names
      }
      if (!stopped) setTimeout(poll, 800);
    }
    setTimeout(poll, 400);
    return {
      remove() {
        stopped = true;
        clearInterval(tick);
        div.remove();
      },
    };
  }

  // A result list: every item with its pictures and short facts; its "More details" are asked from the server when
  // opened (the full catalog data costs one request, the first time). The whole list is the answer (in Found);
  // "Confirm match" under an item narrows Found to it (not for a currency overview: the whole collection was asked).
  // Only the latest list takes clicks; the text box stays open for questions and "not this one, it has ...".
  const pickers = [];
  function lockPickers() {
    pickers.forEach((p) => {
      p.querySelectorAll(".card-actions").forEach((a) => (a.hidden = true));
      p.querySelectorAll("details.item-more:not([data-loaded])").forEach((d) => (d.hidden = true));
      p.querySelectorAll(".figures-button").forEach((b) => b.remove()); // its numbers now mean the new list
    });
  }

  function addPicker(picker, active) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-picker";
    const intro = document.createElement("p");
    intro.innerHTML = render(picker.intro);
    const items = document.createElement("div");
    items.className = "result-list";
    const buttons = [];
    picker.items.forEach((item) => {
      const article = document.createElement("article");
      article.className = "result-card";
      article.dataset.number = item.number;
      article.dataset.revision = picker.revision;
      const pictures = document.createElement("span");
      pictures.className = "result-pictures";
      item.images.forEach((src, i) =>
        pictures.appendChild(picture(src, i === 0 ? "Obverse" : "Reverse", (item.links || [])[i],
                                     (item.fallbacks || [])[i], dropCredit(pictures), lost(pictures))));
      if (!item.images.length) noPictures(pictures);
      const about = document.createElement("div");
      about.className = "result-about";
      const facts = [item.country, item.years, item.ids].filter(Boolean).join(" · ");
      // The server's source line: "Source: Numista · N#…" for a catalog record, or our AI's unverified suggestion.
      // A catalog record: the attribution as text, and a button to open it (a small text link was easy to miss).
      const source = item.url || !item.source ? `Source: Numista · ${item.numista_id}` : item.source;
      // A thematic list: "Save to Found" (older servers: any label other than the confirmation's).
      const saving = picker.saving ?? !["This is mine", "Confirm match"].includes(picker.mine_label || "Confirm match");
      about.innerHTML = `<span class="mine-badge" hidden>${saving ? "Saved" : "Yours"}</span>` +
        `<span class="mine-badge not-mine-badge" hidden>Not yours</span>` +
        render(`${item.number}. **${item.title}**`) +
        (facts ? `<br>${escape(facts)}` : "") +
        (item.note ? `<br><small>${escape(item.note)}</small>` : "") +
        (item.status ? `<br><small class="result-status">${escape(item.status)}</small>` : "") +
        (item.credits ? `<br>${credits(item.credits).outerHTML}` : "") +
        `<div class="source-line"><span class="source">${render(source)}${museumLinks(item.museum)}</span>` +
        `${numistaButton(item.url)}</div>`;
      if (active) about.appendChild(moreDetails(item.number, null, picker.revision));
      // One row of actions (it wraps on a narrow screen): the answer first (green Confirm match, or Not this one
      // for the only result, which is saved as the answer without a confirmation), then the requests to the
      // assistant (History, Where to buy: quieter), then Check in catalog for an AI suggestion.
      const actions = document.createElement("div");
      actions.className = "card-actions";
      const add = (label, className, onClick, goal) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `button small ${className}`;
        button.textContent = label;
        if (goal) button.dataset.goal = goal;
        button.addEventListener("click", onClick);
        actions.appendChild(button);
        buttons.push(button);
      };
      if (active && picker.mine_buttons) {
        add(picker.mine_label || "Confirm match", "confirm", () =>
          post(script.dataset.mineUrl, { number: item.number, revision: picker.revision },
            saving ? `Save number ${item.number} to Found` : `Number ${item.number} is my ${kind}`, buttons,
            () => markMine(div, [item.number], saving)));
      }
      if (active && picker.not_mine_button && script.dataset.notMineUrl) {
        add(picker.not_mine_label || "Not this one", "secondary", () =>
          post(script.dataset.notMineUrl, { number: item.number, revision: picker.revision },
            `This is not my ${kind}`, buttons, () => markNotMine(div, [item.number])));
      }
      if (active && !saving && item.history_available && script.dataset.historyUrl) {
        add("History", "link-button", (event) =>
          post(script.dataset.historyUrl, { number: item.number, revision: picker.revision },
            event.currentTarget.textContent === "Full history" ? `Tell me the full history of number ${item.number}`
              : `Tell me the history of number ${item.number}`, buttons), "history");
      }
      if (active && !saving && item.buyable && script.dataset.offersUrl) {
        add("Where to buy", "link-button", () =>
          post(script.dataset.offersUrl, { number: item.number, revision: picker.revision },
            `Where can I buy number ${item.number}?`, buttons), "buy");
      }
      if (active && item.checkable && script.dataset.verifyUrl) { // one targeted catalog lookup, only on this click
        add("Check in catalog", "", () =>
          post(script.dataset.verifyUrl, { number: item.number, revision: picker.revision },
            `Check number ${item.number} in the catalog`, buttons));
      }
      if (actions.children.length) about.appendChild(actions);
      // "More details" and the buttons go under the pictures and the text, across the whole card.
      article.append(pictures, about, ...about.querySelectorAll(":scope > .item-more, :scope > .card-actions"));
      items.appendChild(article);
    });
    const footer = document.createElement("p");
    footer.innerHTML = render(picker.footer);
    div.append(intro, items, footer);
    if (active && picker.more_search) { // exactly one more catalog request, only on this click
      const actions = document.createElement("div");
      actions.className = "card-actions";
      const more = document.createElement("button");
      more.type = "button";
      more.className = "button small";
      more.textContent = "One more search";
      more.addEventListener("click", () =>
        post(script.dataset.moreUrl, { revision: picker.revision }, "One more search, please", buttons));
      actions.appendChild(more);
      buttons.push(more);
      div.appendChild(actions);
    }
    list.appendChild(div);
    pickers.push(div);
    if (active) enrichPictures(div, picker.revision);
    return div;
  }

  // Commons pictures arrive after the list is on screen. A newer list makes the answer stale: ignored.
  async function enrichPictures(div, revision) {
    if (!script.dataset.picturesUrl) return;
    let data;
    try {
      data = await postJson(script.dataset.picturesUrl, { revision });
    } catch {
      return; // the list keeps the catalog's pictures
    }
    if (pickers[pickers.length - 1] !== div || data.revision !== revision) return;
    Object.entries(data.items || {}).forEach(([number, item]) => {
      const card = div.querySelector(`.result-card[data-number="${number}"]`);
      if (!card) return;
      const about = card.querySelector(".result-about");
      const source = about.querySelector(".source");
      if (item.museum && source && !source.querySelector(".museum-links")) {
        source.insertAdjacentHTML("beforeend", museumLinks(item.museum));
      }
      if (!item.images) return;
      const box = card.querySelector(".result-pictures");
      const catalogPictures = [...box.querySelectorAll("img:not(.no-image)")].map((img) => img.src);
      box.replaceChildren(...item.images.map((src, i) =>
        picture(src, i === 0 ? "Obverse" : "Reverse", item.links[i], catalogPictures[i], dropCredit(box),
                lost(box))));
      if (item.credits && !about.querySelector(".picture-credit")) {
        about.querySelector(".source-line").before(credits(item.credits), document.createElement("br"));
      }
    });
  }

  // "One more search" under a reply without a list (nothing found): exactly one more catalog request.
  function addMoreSearch(after) {
    if (!after) return;
    const actions = document.createElement("div");
    actions.className = "card-actions";
    const more = document.createElement("button");
    more.type = "button";
    more.className = "button small";
    more.textContent = "One more search";
    more.addEventListener("click", () => {
      actions.remove();
      post(script.dataset.moreUrl, {}, "One more search, please", [more]);
    });
    actions.appendChild(more);
    after.appendChild(actions);
  }

  // The assistant asked before showing unclear results: they can be shown at once (kept, no new catalog request).
  // The label says what is skipped: "Continue without another photo" or "Skip this question and show results".
  function addShowHeld(after, label) {
    if (!after || !script.dataset.showHeldUrl) return;
    label = label || "Skip this question and show results";
    const actions = document.createElement("div");
    actions.className = "card-actions";
    const show = document.createElement("button");
    show.type = "button";
    show.className = "button secondary small";
    show.textContent = label;
    show.addEventListener("click", () => {
      actions.remove();
      post(script.dataset.showHeldUrl, {}, label, [show]);
    });
    actions.appendChild(show);
    after.appendChild(actions);
  }

  // The photo and the customer's description contradict each other: which is right? Each button sends its own words as
  // a message; the correct details may be typed instead.
  function addPhotoQuestion(after) {
    if (!after) return;
    const actions = document.createElement("div");
    actions.className = "card-actions";
    const buttons = ["The photo is right", "My description is right"].map((answer) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button secondary small";
      button.textContent = answer;
      button.addEventListener("click", () => post(script.dataset.url, { text: answer }, answer, buttons));
      return button;
    });
    actions.id = "photo-question";
    actions.append(...buttons);
    after.appendChild(actions);
  }

  // What the reply cost: model calls, tokens, price (when known; "about" for an estimate), catalog requests.
  function addUsage(after, usage) {
    if (!after || !usage) return;
    const parts = [];
    if (usage.model_calls) parts.push(`${usage.model_calls} AI call${usage.model_calls > 1 ? "s" : ""}`);
    const tokens = (usage.tokens_in || 0) + (usage.tokens_out || 0);
    if (tokens) parts.push(`${tokens.toLocaleString("en")} tokens`);
    if (usage.cost_usd != null) {
      const about = usage.cost_source === "provider" && usage.cost_complete ? "" : "about ";
      parts.push(`${about}$${usage.cost_usd.toFixed(4)}`);
    } else if (usage.model_calls) {
      parts.push("price unknown");
    }
    if (usage.catalog_requests) parts.push(`${usage.catalog_requests} catalog request${usage.catalog_requests > 1 ? "s" : ""}`);
    if (!parts.length) return;
    const line = document.createElement("small");
    line.className = "usage-line";
    line.textContent = parts.join(" · ");
    after.appendChild(line);
  }

  // The item(s) marked as theirs: a badge on them, the others lose theirs.
  function markMine(div, numbers, keep = false) { // keep: saving adds to the earlier saved items
    const mine = [].concat(numbers).map(String);
    div.querySelectorAll(".result-card").forEach((card) => {
      const yours = mine.includes(card.dataset.number) || (keep && card.classList.contains("is-mine"));
      card.classList.toggle("is-mine", yours);
      card.querySelector(".mine-badge").hidden = !yours;
    });
  }

  // "Not this one" was pressed (or the chat is loaded again after it): the card says so, its button goes.
  function markNotMine(div, numbers) {
    const rejected = [].concat(numbers).map(String);
    div.querySelectorAll(".result-card").forEach((card) => {
      const not = rejected.includes(card.dataset.number);
      card.classList.toggle("is-not-mine", not);
      card.querySelector(".not-mine-badge").hidden = !not;
      if (not) card.querySelectorAll(".card-actions").forEach((a) => (a.hidden = true));
    });
  }

  // The catalog record on Numista, as a button: easy to see and to tap.
  function numistaButton(url) {
    if (!url || !url.startsWith("https://")) return "";
    return `<a class="numista-button" href="${escape(url)}" target="_blank" rel="noopener noreferrer">` +
      `Open on Numista <span aria-hidden="true">↗</span></a>`;
  }

  // The item's pages in museum collections (Smithsonian; Europeana in older records), after its Numista link.
  function museumLinks(list) {
    if (!list || !list.length) return "";
    const links = list.map((m) =>
      `<a href="${escape(m.url)}" target="_blank" rel="noopener noreferrer">${escape(m.source)}</a>`);
    return `<span class="museum-links"> · Museum record${list.length > 1 ? "s" : ""}: ${links.join(", ")}</span>`;
  }

  // Open-licence pictures: their source, authors and licences, linked to the file pages (the licences ask for it).
  function credits(list) {
    const line = document.createElement("small");
    line.className = "picture-credit";
    const named = list.map((c) => {
      const who = [c.author, c.licence].filter(Boolean).join(", ");
      const source = escape(c.source || "Wikimedia Commons");
      return `<a href="${escape(c.page)}" target="_blank" rel="noopener noreferrer">${source}</a>` +
        (who ? ` (${escape(who)})` : "");
    });
    line.innerHTML = `Picture${list.length > 1 ? "s" : ""}: ${named.join("; ")}`;
    return line;
  }

  // A picture that fails to load: the other verified source if there is one (a Commons file that does not load
  // gives way to the catalog's picture, and its credit line goes with it), else the "No image" placeholder.
  // onLost(link): what happens when neither source loads (a result's pictures: the link goes, see `lost`).
  function picture(src, alt, page, fallback = null, onFallback = null, onLost = null) {
    const link = document.createElement("a");
    link.href = page || src;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const img = document.createElement("img");
    const placeholder = () => {
      img.onerror = null;
      img.src = script.dataset.noImage;
      img.alt = img.title = "No image";
      img.className = "no-image";
      link.removeAttribute("href");
    };
    const gone = () => (onLost ? onLost(link) : placeholder());
    img.onerror = () => {
      if (!fallback) return gone();
      img.onerror = gone;
      img.src = fallback;
      link.href = fallback;
      if (onFallback) onFallback();
    };
    img.src = src;
    img.alt = alt;
    img.loading = "lazy";
    img.referrerPolicy = "no-referrer";
    link.appendChild(img);
    return link;
  }

  const dropCredit = (box) => () => box.closest("article")?.querySelector(".picture-credit")?.remove();

  // A result's picture that does not load is removed; when none is left, ONE stand-in for them all (`noPictures`).
  const lost = (box) => (link) => {
    link.remove();
    if (!box.querySelector("img")) {
      dropCredit(box)();
      noPictures(box);
    }
  };

  // A result without a picture: one "No image" placeholder. Never the customer's own photo: next to a result it
  // reads as that result's picture.
  function noPictures(box) {
    const img = document.createElement("img");
    img.src = script.dataset.noImage;
    img.alt = img.title = "No image";
    img.className = "no-image";
    box.replaceChildren(img);
  }

  function row(list, label, value) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    if (value instanceof Node) dd.appendChild(value);
    else dd.textContent = value;
    list.append(dt, dd);
    return dd;
  }

  async function postJson(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const answer = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(answer.error || response.statusText || "server error");
    return answer;
  }

  // What the goals agent produced for the latest list (from the server, kept with the chat: never asked again on
  // a reload): a short history under a card, and shop offers. History is kept apart from the catalog's details.
  function applyGoals(goals) {
    const div = pickers[pickers.length - 1];
    if (!div || !goals) return;
    div.querySelectorAll(".result-card").forEach((card) => {
      const number = card.dataset.number;
      const history = (goals.history || {})[number] || {};
      // What the customer asked for is its own chat message (below): the card shows only the start-of-chat goals.
      if (history.intro && !history.intro_in_chat && !card.querySelector(".history-intro")) {
        const box = document.createElement("div");
        box.className = "history-intro";
        box.innerHTML = `<h4>History</h4><p>${render(history.intro)}</p>`;
        card.appendChild(box);
      }
      const shop = (goals.offers || {})[number];
      if (shop && !shop.in_chat) showOffers(card, shop);
      // The buttons follow what is already shown (from the saved chat: a reload asks nothing again). An
      // introduction is shown: "Full history"; the full story is in the chat: no button that would write it
      // again. Offers are shown: no Where to buy; a failed search or none found: it stays, to try again.
      const historyButton = card.querySelector('[data-goal="history"]');
      if (historyButton) {
        historyButton.textContent = history.intro ? "Full history" : "History";
        historyButton.hidden = Boolean(history.detail);
      }
      const buyButton = card.querySelector('[data-goal="buy"]');
      if (buyButton) buyButton.hidden = Boolean(shop?.offers?.length);
    });
  }

  // Shop offers: links as found by a web search (untrusted pages, opened in a new tab), prices as the page wrote
  // them. A table (seller, listing, price, link); on a narrow screen each row becomes a small card (CSS). On a card
  // (the start-of-chat goal) with its heading; in the message that answers Where to buy, the message says it.
  function showOffers(card, shop, inMessage = false) {
    card.querySelector(".offers")?.remove();
    const box = document.createElement("div");
    box.className = "offers";
    if (shop.replaced) {
      const note = document.createElement("p");
      note.className = "source";
      note.textContent = "A newer shop search for this item replaced these offers: see further down.";
      box.appendChild(note);
      card.appendChild(box);
      return;
    }
    if (!inMessage) {
      const heading = document.createElement("h4");
      heading.textContent = `Where to buy, in ${shop.country}`;
      box.appendChild(heading);
    }
    if (!(shop.offers || []).length) {
      if (inMessage) return; // the message's own text says why

      const none = document.createElement("p");
      none.textContent = shop.outcome === "no_relevant_results"
        ? `I found no suitable offer for it in ${shop.country}. You can try again with Where to buy.`
        : "The shop search did not work this time. You can try again later.";
      box.appendChild(none);
    } else {
      const table = document.createElement("table");
      table.className = "offer-table";
      table.innerHTML = "<thead><tr><th scope=\"col\">Seller</th><th scope=\"col\">Listing</th>" +
        "<th scope=\"col\">Price</th><th scope=\"col\"><span class=\"visually-hidden\">Link</span></th></tr></thead>";
      const body = document.createElement("tbody");
      shop.offers.forEach((offer) => {
        const row = document.createElement("tr");
        const link = `<a class="offer-open" href="${escape(offer.url)}" target="_blank" ` +
          `rel="noopener noreferrer nofollow">Open listing <span aria-hidden="true">↗</span></a>`;
        row.innerHTML = `<td class="offer-site" data-label="Seller">${escape(offer.site)}</td>` +
          `<td class="offer-title" data-label="Listing">${escape(offer.title)}` +
          (offer.completed ? ' <span class="offer-ended">completed auction</span>' : "") +
          (MARKET_TAGS[offer.market] ? ` <span class="offer-market">${MARKET_TAGS[offer.market]}</span>` : "") +
          (offer.fit === "same_type" ? ' <span class="offer-market">variant not confirmed</span>' : "") +
          "</td>" +
          `<td class="offer-price" data-label="Price">${offer.price ? escape(offer.price)
            : '<span class="offer-no-price">see listing</span>'}</td>` +
          `<td class="offer-link">${link}</td>`;
        body.appendChild(row);
      });
      table.appendChild(body);
      const note = document.createElement("p");
      note.className = "source";
      note.textContent = "Found by a web search. Prices and availability may change: check the exact issue, its " +
        "condition and the shipping costs on the shop's site. These shops are not checked by us.";
      box.append(table, note);
    }
    card.appendChild(box);
  }

  // "More details" (folded): asked from the server the first time it is opened. The printing figures only on a
  // further click (one more catalog request).
  function moreDetails(number, known = null, revision = undefined) {
    const details = document.createElement("details");
    details.className = "item-more";
    const summary = document.createElement("summary");
    summary.textContent = "More details";
    const body = document.createElement("div");
    details.append(summary, body);
    if (known) {
      details.dataset.loaded = "";
      fillDetails(body, known, number, revision);
      return details;
    }
    details.addEventListener("toggle", async () => {
      if (!details.open || details.dataset.loading !== undefined || details.dataset.loaded !== undefined) return;
      details.dataset.loading = "";
      body.innerHTML = '<p class="details-loading"><span class="working-coin" aria-hidden="true"></span>' +
        "Getting the catalog details…</p>";
      try {
        fillDetails(body, await postJson(script.dataset.detailsUrl, { number, revision }), number, revision);
        details.dataset.loaded = "";
      } catch (error) {
        body.innerHTML = "";
        const failed = document.createElement("p");
        failed.className = "item-note";
        failed.textContent = `Could not get the details: ${error.message}. Close and open again to retry.`;
        body.appendChild(failed);
      } finally {
        delete details.dataset.loading;
      }
    });
    return details;
  }

  function fillDetails(body, data, number, revision = undefined) {
    body.innerHTML = "";
    const rows = document.createElement("dl");
    rows.className = "item-rows";
    (data.more || []).forEach(([label, value]) => row(rows, label, value));
    if (data.figures === "") row(rows, data.figures_label, "not known");
    else if (data.figures) row(rows, data.figures_label, data.figures);
    else if (data.figures === null) {
      const ask = document.createElement("button");
      ask.type = "button";
      ask.className = "link-button figures-button";
      ask.textContent = "Show printing figures";
      const cell = row(rows, data.figures_label, ask);
      ask.addEventListener("click", async () => {
        ask.disabled = true;
        ask.textContent = "Asking the catalog…";
        try {
          cell.textContent = (await postJson(script.dataset.figuresUrl, { number, revision })).figures;
        } catch (error) {
          ask.disabled = false;
          ask.textContent = "Show printing figures";
          cell.appendChild(document.createTextNode(` (${error.message})`));
        }
      });
    }
    if (rows.children.length) body.appendChild(rows);
    if (data.about) {
      const about = document.createElement("p");
      about.textContent = data.about;
      body.appendChild(about);
    }
    if (data.check) {  // the full record checked again against what was described (our own words)
      const check = document.createElement("p");
      check.className = "item-note";
      check.textContent = data.check;
      body.appendChild(check);
    }
    if (data.expired) {
      const note = document.createElement("p");
      note.className = "item-note";
      note.textContent = "The catalog details are only kept for an hour; see the Numista link for them.";
      body.appendChild(note);
    }
  }

  // Cards of chats from before the list showed every item's details: shown as they were, without buttons.
  function addCards(view) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-picker";
    const several = view.cards.length > 1;
    view.cards.forEach((card) => {
      const article = document.createElement("article");
      article.className = "item-card";
      const title = document.createElement("h3");
      title.textContent = (several ? `${card.number}. ` : "") + card.title;
      article.appendChild(title);
      if (card.images.length) {
        const pictures = document.createElement("div");
        pictures.className = "item-pictures";
        card.images.forEach((src, i) =>
          pictures.appendChild(picture(src, i === 0 ? "Obverse" : "Reverse", (card.links || [])[i],
                                       (card.fallbacks || [])[i], dropCredit(pictures), lost(pictures))));
        article.appendChild(pictures);
        if (card.credits) article.appendChild(credits(card.credits));
      }
      if (card.rows.length) {
        const rows = document.createElement("dl");
        rows.className = "item-rows";
        card.rows.forEach(([label, value]) => row(rows, label, value));
        article.appendChild(rows);
      }
      if (card.more && card.more.length) article.appendChild(moreDetails(card.number, { more: card.more }));
      if (card.about) {
        const about = document.createElement("p");
        about.textContent = card.about;
        article.appendChild(about);
      }
      const line = document.createElement("div");
      line.className = "source-line";
      line.innerHTML = `<span class="source">${render(`Source: Numista · ${card.numista_id}`)}` +
        `${museumLinks(card.museum)}</span>${numistaButton(card.url)}`;
      article.appendChild(line);
      div.appendChild(article);
    });
    const footer = document.createElement("p");
    footer.innerHTML = render(view.footer);
    div.appendChild(footer);
    list.appendChild(div);
    return div;
  }

  // Where a seller is, as the server assessed it: local sellers need no tag;
  // those not serving the country are never shown.
  const MARKET_TAGS = { ships_here: "ships to your country", unknown: "location not confirmed" };

  function addMessage(m, active = false) {
    if (m.picker) return addPicker(m.picker, active);
    if (m.card) return addCards(m.card);
    const div = add(m.role, m.text);
    if (m.history) div.classList.add("msg-history"); // our model's history text: apart from the catalog details
    if (m.offers) { // the answer to Where to buy: its own message, the offers kept with the chat
      div.classList.add("msg-offers");
      showOffers(div, m.offers, true);
    }
    if (m.photos?.length) div.appendChild(savedPhotos(m.photos));
    return div;
  }

  // The customer's saved photos ("Save my photos" on): their thumbnails under what was read from them.
  function savedPhotos(urls) {
    const box = document.createElement("div");
    box.className = "msg-photos";
    urls.forEach((url, index) => {
      const link = document.createElement("a");
      link.href = url;
      link.target = "_blank";
      const img = document.createElement("img");
      img.src = url;
      img.alt = `Photo ${index + 1}`;
      img.loading = "lazy";
      link.appendChild(img);
      box.appendChild(link);
    });
    return box;
  }

  // The latest list takes clicks while the chat is still about it.
  const isActive = (m, phase) => Boolean(m.picker) && (phase === "results" || phase === "selected");

  // The chat's name in the list: it changes with the first description.
  function showTitle(title) {
    if (title) document.getElementById("delete-chat").dataset.title = title;
    const link = document.querySelector(".chat-list li[data-current] a");
    if (!title || !link || link.title === title) return;
    link.title = title;
    link.firstChild.textContent = `${title} `;
  }

  // The chat list: the server sends the 10 latest chats; the next 10 come when the list is scrolled near its end
  // (or with "Load more chats"), one request at a time, until there are no more. Entries already shown are never
  // added twice. Scrolling the conversation itself loads nothing.
  const chatList = document.querySelector(".chat-list");
  const chatItems = document.getElementById("chat-items");
  const chatsMore = document.getElementById("chats-more");
  const chatsLoading = document.getElementById("chats-loading");
  let chatsNext = chatItems.dataset.next || null;
  let loadingChats = false;
  async function moreChats() {
    if (!chatsNext || loadingChats) return;
    loadingChats = true;
    chatsLoading.hidden = false;
    chatsMore.disabled = true;
    try {
      const url = `${chatItems.dataset.pageUrl}&before=${encodeURIComponent(chatsNext)}`;
      const response = await fetch(url, { headers: { Accept: "application/json" } });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || response.statusText);
      const box = document.createElement("template");
      box.innerHTML = data.html;
      box.content.querySelectorAll("li[data-id]").forEach((li) => {
        if (!chatItems.querySelector(`li[data-id="${CSS.escape(li.dataset.id)}"]`)) chatItems.appendChild(li);
      });
      chatsNext = data.next || null;
    } catch (error) {
      chatsLoading.textContent = `Could not load more chats: ${error.message}`;
      chatsLoading.hidden = false;
      loadingChats = false;
      chatsMore.disabled = false;
      return;
    }
    loadingChats = false;
    chatsLoading.hidden = true;
    chatsMore.disabled = false;
    chatsMore.hidden = !chatsNext;
  }
  function fillChats() { // a short list (or one an entry just left) gets the next page while there is room
    if (chatsNext && chatList.scrollHeight <= chatList.clientHeight + 120) moreChats();
  }
  chatsMore.addEventListener("click", moreChats);
  fillChats();
  chatList.addEventListener("scroll", () => {
    if (chatList.scrollTop + chatList.clientHeight >= chatList.scrollHeight - 120) moreChats();
  }, { passive: true });

  // Kind: only its buttons. Period: its buttons, and the text box for typing the years instead. While the item is asked
  // for: the photo panel and the text box, for photos, words or both. The panel is large for the first message and when
  // a photo is asked for, and one line beside any other question.
  const ASKS_FOR_ITEM = ["choose_method", "describe", "await_photos"]; // as BEFORE_RESULTS on the server
  const takesPhotos = () => Boolean(photoPanel) && ASKS_FOR_ITEM.includes(phaseNow);
  let phaseNow = null;
  let photoOffered = false;
  function showPhase(phase) {
    phaseNow = phase;
    if (phase !== "results" && phase !== "selected") lockPickers();
    kindPicker.hidden = phase !== "choose_kind";
    kindWants.hidden = phase !== "choose_kind";
    periodPicker.hidden = phase !== "choose_period" && phase !== "choose_era";
    const compact = phase === "describe" && !photoOffered;
    if (photoPanel) {
      photoPanel.hidden = !takesPhotos();
      photoPanel.classList.toggle("compact", compact);
      if (!takesPhotos() && photos.length) { photos = []; showPhotos(); }
    }
    const paste = TOUCH_ONLY ? "" : ` (or paste them: ${PASTE_KEYS})`;
    input.placeholder = !takesPhotos() ? placeholder
      : compact ? `Answer here, or add photos above${paste}…` : `Add photos above${paste}, describe it here, or both…`;
    updateSend();
    form.hidden = phase === "choose_kind";
    if (!form.hidden && !(TOUCH_ONLY && takesPhotos())) input.focus({ preventScroll: true });
  }

  // The Send button: "Send" for text, also with photos; "Send photo" / "Send 2 photos" for photos alone. Green once a
  // photo is chosen, disabled while a message is on its way.
  function updateSend(label = null) {
    const alone = photos.length > 0 && !input.value.trim();
    sendButton.textContent = label || (!alone ? "Send" : photos.length === 2 ? "Send 2 photos" : "Send photo");
    sendButton.classList.toggle("confirm", photos.length > 0);
    sendButton.disabled = waiting;
  }
  input.addEventListener("input", () => { if (!waiting) updateSend(); });

  // Following the conversation. While the customer waits, the page stays at the bottom: the waiting steps grow,
  // the answer replaces them (unless the customer scrolls up to read). An answer taller than the window is shown
  // from its start; a short one at the bottom.
  let waiting = false;
  let following = true;
  const page = document.documentElement;
  const nearBottom = () => window.innerHeight + window.scrollY >= page.scrollHeight - 80;
  const toBottom = () => window.scrollTo({ top: page.scrollHeight, behavior: "instant" });
  window.addEventListener("scroll", () => { if (waiting) following = nearBottom(); }, { passive: true });
  new ResizeObserver(() => { if (waiting && following) toBottom(); }).observe(list);

  function showReply(first) {
    if (!first) return toBottom();
    const top = first.getBoundingClientRect().top + window.scrollY;
    if (page.scrollHeight - top > window.innerHeight) {
      first.scrollIntoView({ block: "start", behavior: "instant" }); // below the fixed header (scroll-padding-top)
    } else {
      toBottom();
    }
  }

  // The buttons of the question just answered go away at once (also when the answer was typed); the reply decides
  // what comes next. One request at a time.
  // extra: the photos' thumbnails, shown in the customer's message; words: what was written with them, a message of its
  // own (as the server keeps it).
  async function post(url, body, userText, controls, done = null, extra = null, words = "") {
    if (waiting) return;
    waiting = true;
    following = true;
    [kindPicker, periodPicker, photoPanel].forEach((p) => { if (p) p.hidden = true; });
    const sent = add("user", userText);
    if (extra) sent.appendChild(extra);
    const written = words ? add("user", words) : null;
    const pending = working();
    toBottom();
    controls.forEach((c) => (c.disabled = true));
    let first = null;
    try {
      const upload = body instanceof FormData; // photos: multipart, the browser sets the boundary
      const response = await fetch(url, {
        method: "POST",
        headers: upload ? {} : { "Content-Type": "application/json" },
        body: upload ? body : JSON.stringify(body),
      });
      const data = await response.json().catch(() => ({}));
      waiting = false;
      pending.remove();
      if (!response.ok) throw new Error(data.error || response.statusText || "server error");
      if (data.user_text) { // what the photos were read as (as saved in the chat), above their thumbnails
        sent.innerHTML = render(data.user_text);
        if (extra) sent.appendChild(extra);
      }
      photoOffered = Boolean(data.photo_offered);
      if (data.messages.some((m) => m.picker)) lockPickers();
      kind = data.kind || kind;
      wants = data.wants || wants;
      const added = data.messages.map((m) => addMessage(m, isActive(m, data.phase)));
      if (data.more_search && !data.messages.some((m) => m.picker)) addMoreSearch(added[added.length - 1]);
      document.getElementById("photo-question")?.remove(); // answered, or asked again below
      if (data.photo_question) addPhotoQuestion(added[added.length - 1]);
      if (data.held) addShowHeld(added[added.length - 1], data.held_label);
      applyGoals(data.goals);
      if (data.usage) addUsage(added[added.length - 1], data.usage.message);
      // What the customer asked for with a button (offers, history) is always brought into view.
      const asked = added.find((div, i) => data.messages[i].offers || data.messages[i].history);
      first = asked || (following ? added[0] : null);
      if (done) done();
      if (pickers.length) markMine(pickers[pickers.length - 1], data.mine || []);
      if (pickers.length && data.not_mine) markNotMine(pickers[pickers.length - 1], data.not_mine);
      foundCount = data.found_count ?? foundCount;
      showTitle(data.chat_title);
      showPhase(data.phase);
      if (first) showReply(first);
    } catch (error) {
      waiting = false;
      pending.remove();
      if (extra) { // the photos stay selected and the words in the text box, for another try
        sent.remove();
        written?.remove();
        if (!input.value) input.value = words;
      }
      showPhase(phaseNow); // the buttons come back: the question is still open
      add("assistant", `Something went wrong: ${error.message}`, "error");
      if (following) toBottom();
    } finally {
      waiting = false;
      controls.forEach((c) => (c.disabled = false));
      updateSend(); // the Send button follows the phase, not the request that just ended
    }
  }

  const view = JSON.parse(document.getElementById("view").textContent);
  let foundCount = view.found_count || 0;
  let kind = view.kind || "item";
  wants = view.wants || {};
  const lastView = view.messages.map((m) => Boolean(m.picker || m.card)).lastIndexOf(true);
  const shown = view.messages.map((m, i) => addMessage(m, i === lastView && isActive(m, view.phase)));
  if (view.photo_question) addPhotoQuestion(shown[shown.length - 1]);
  if (view.held) addShowHeld(shown[shown.length - 1], view.held_label);
  applyGoals(view.goals);
  if (pickers.length) markMine(pickers[pickers.length - 1], view.mine || []);
  if (pickers.length && view.not_mine) markNotMine(pickers[pickers.length - 1], view.not_mine);
  photoOffered = Boolean(view.photo_offered);
  showPhase(view.phase);
  toBottom(); // an open chat starts at its latest message

  const chosenWants = () => Object.fromEntries(
    [...kindWants.querySelectorAll("[data-want]")].map((box) => [box.dataset.want, box.checked]));
  const kindButtons = [...kindPicker.querySelectorAll("button")];
  kindButtons.forEach((button) =>
    button.addEventListener("click", () =>
      post(script.dataset.kindUrl, { kind: button.dataset.kind, wants: chosenWants() },
           button.querySelector("span").textContent, kindButtons),
    ),
  );
  // The photos: one or two, chosen or dropped anywhere on the page; previews with a remove button.
  // Checked here for a quick answer, and again on the server. Never sent anywhere but our server.
  const PHOTO_TYPES = ["image/jpeg", "image/png", "image/webp"];
  const PHOTO_BYTES = 8 * 1024 * 1024;
  function showPhotos(problem = "") {
    photoPreviews.replaceChildren(...photos.map((file, index) => {
      const figure = document.createElement("figure");
      figure.className = "photo-preview";
      const img = document.createElement("img");
      img.src = URL.createObjectURL(file);
      img.alt = `Photo ${index + 1}`;
      img.onload = () => URL.revokeObjectURL(img.src);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove photo ${index + 1}`);
      remove.addEventListener("click", () => { photos.splice(index, 1); showPhotos(); });
      const caption = document.createElement("figcaption");
      caption.textContent = `Photo ${index + 1}`;
      figure.append(img, remove, caption);
      return figure;
    }));
    photoProblem.textContent = problem;
    photoProblem.hidden = !problem;
    updateSend();
  }
  function addPhotos(files) {
    let problem = "";
    for (const file of files) {
      if (!PHOTO_TYPES.includes(file.type)) problem = "Please choose JPEG, PNG or WebP photos.";
      else if (file.size > PHOTO_BYTES) problem = "Each photo may be at most 8 MB.";
      else if (photos.length >= 2) problem = "At most two photos: remove one first.";
      else photos.push(file);
    }
    showPhotos(problem);
  }
  photoFiles?.addEventListener("change", () => { addPhotos(photoFiles.files); photoFiles.value = ""; });
  const draggingFiles = (event) => takesPhotos() && !waiting && [...event.dataTransfer.types].includes("Files");
  document.addEventListener("dragover", (event) => {
    if (!draggingFiles(event)) return;
    event.preventDefault();
    document.body.classList.add("photo-dragging");
  });
  document.addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) document.body.classList.remove("photo-dragging");
  });
  document.addEventListener("drop", (event) => {
    document.body.classList.remove("photo-dragging");
    if (!draggingFiles(event)) return;
    event.preventDefault();
    addPhotos(event.dataTransfer.files);
  });
  // Pasted from the clipboard (Ctrl+V / Cmd+V anywhere on the page): one image per paste, or several at once.
  document.addEventListener("paste", (event) => {
    if (!takesPhotos() || waiting || !event.clipboardData) return;
    const images = [...event.clipboardData.items]
      .filter((item) => item.kind === "file" && item.type.startsWith("image/"))
      .map((item) => item.getAsFile())
      .filter(Boolean);
    if (!images.length) return;
    event.preventDefault();
    addPhotos(images);
  });
  function sendPhotos(words) {
    const body = new FormData();
    if (words) body.append("text", words);
    photos.forEach((file) => body.append("photos", file));
    const thumbs = document.createElement("div");
    thumbs.className = "msg-photos";
    photos.forEach((file, index) => {
      const img = document.createElement("img");
      img.src = URL.createObjectURL(file); // this page only: the photos are not stored
      img.alt = `Photo ${index + 1}`;
      thumbs.appendChild(img);
    });
    const text = photos.length === 1 ? "1 photo" : `${photos.length} photos`;
    const sending = post(script.dataset.photoUrl, body, text, [sendButton],
                         () => { photos = []; showPhotos(); }, thumbs, words);
    updateSend("Sending…");
    return sending;
  }

  const periodButtons = [...periodPicker.querySelectorAll("button")];
  periodButtons.forEach((button) =>
    button.addEventListener("click", () =>
      post(script.dataset.periodUrl, { period: button.dataset.period }, button.textContent.trim(), periodButtons),
    ),
  );

  // Delete (the button above the chat, or the cross in the chat list): always confirmed in the dialog, which also
  // asks whether to keep the chat's items in Found (only when it has any).
  const dialog = document.getElementById("delete-dialog");
  let deleting = null;
  function confirmDelete(item) {
    const current = item.hasAttribute("data-current");
    const count = current ? foundCount : Number(item.dataset.found || 0);
    deleting = { item, current, url: item.dataset.deleteUrl };
    document.getElementById("delete-name").textContent = item.querySelector("a")?.title || item.dataset.title || "";
    document.getElementById("delete-found").hidden = count === 0;
    document.getElementById("delete-count").textContent = count === 1 ? "1 item" : `${count} items`;
    document.getElementById("delete-keep").hidden = count === 0;
    document.getElementById("delete-all").textContent = count ? "Delete chat and Found items" : "Delete chat";
    dialog.returnValue = "cancel";
    dialog.showModal();
  }
  // The button above the chat: the open chat, also when its entry is not loaded in the list (yet).
  const deleteCurrent = document.getElementById("delete-chat");
  deleteCurrent.toggleAttribute("data-current", true);
  deleteCurrent.addEventListener("click", () => confirmDelete(deleteCurrent));
  chatItems.addEventListener("click", (event) => { // also for entries loaded later
    const button = event.target.closest(".chat-delete");
    if (button) confirmDelete(button.closest("li"));
  });
  dialog.addEventListener("close", async () => {
    if (!deleting || (dialog.returnValue !== "all" && dialog.returnValue !== "keep")) return;
    const { item, current, url } = deleting;
    deleting = null;
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keep_found: dialog.returnValue === "keep" }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || response.statusText);
      if (current) window.location.assign(data.redirect);
      else item.remove();
      if (!current) fillChats(); // keep the list filled when an entry goes
    } catch (error) {
      add("assistant", `Could not delete the chat: ${error.message}`, "error");
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (waiting) return;
    const text = input.value.trim();
    if (!text && !photos.length) return;
    input.value = "";
    if (photos.length) return sendPhotos(text);
    post(script.dataset.url, { text }, text, [sendButton]);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
})();
