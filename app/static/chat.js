// Chat page: renders the history, deletes the chat, the buttons (banknote / coin, photo / description, modern / old / don't know) and
// sends messages as JSON.
// Assistant text supports **bold**, [links](https://...) and line breaks.
(() => {
  const script = document.currentScript;
  const list = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("text");
  const kindPicker = document.getElementById("kind-picker");
  const methodPicker = document.getElementById("method-picker");
  const periodPicker = document.getElementById("period-picker");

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
    div.scrollIntoView({ block: "end" });
    return div;
  }

  // A result list: one card per item (pictures and Numista data while the chat has them), ticked and sent with
  // "Choose". Only the latest list can be chosen from, and only while the chat is in the results phase; the text box
  // stays open for "not this one, it has ...".
  const pickers = [];
  function lockPickers() {
    pickers.forEach((p) => {
      p.querySelectorAll("input, button").forEach((c) => (c.disabled = true));
      const button = p.querySelector(".picker-choose");
      if (button) button.hidden = true;
    });
  }

  function addPicker(picker, active) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-picker";
    const intro = document.createElement("p");
    intro.innerHTML = render(picker.intro);
    const form = document.createElement("form");
    form.className = "result-list";
    picker.items.forEach((item) => {
      const label = document.createElement("label");
      label.className = "result-card";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = item.number;
      box.disabled = !active;
      label.appendChild(box);
      const pictures = document.createElement("span");
      pictures.className = "result-pictures";
      item.images.forEach((src, i) => {
        const img = document.createElement("img");
        img.src = src;
        img.alt = i === 0 ? "Obverse" : "Reverse";
        img.loading = "lazy";
        img.referrerPolicy = "no-referrer";
        pictures.appendChild(img);
      });
      label.appendChild(pictures);
      const about = document.createElement("span");
      const facts = [item.country, item.years, item.ids].filter(Boolean).join(" · ");
      const link = item.url
        ? `[Numista · ${item.numista_id}](${item.url})`
        : `Numista · ${item.numista_id}`;
      about.innerHTML = render(`${item.number}. **${item.title}**`) +
        (facts ? `<br>${escape(facts)}` : "") +
        (item.note ? `<br><small>${escape(item.note)}</small>` : "") +
        `<br><span class="source">${render(`Source: ${link}`)}</span>`;
      label.appendChild(about);
      form.appendChild(label);
    });
    const choose = document.createElement("button");
    choose.type = "submit";
    choose.className = "button picker-choose";
    choose.textContent = "Choose";
    choose.disabled = true;
    choose.hidden = !active;
    form.appendChild(choose);
    form.addEventListener("change", () => {
      choose.disabled = !form.querySelector("input:checked");
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const numbers = [...form.querySelectorAll("input:checked")].map((b) => Number(b.value));
      if (!numbers.length) return;
      post(script.dataset.chooseUrl, { numbers }, `Chosen: ${numbers.join(", ")}`, [choose]);
    });
    const footer = document.createElement("p");
    footer.innerHTML = render(picker.footer);
    div.append(intro, form, footer);
    list.appendChild(div);
    pickers.push(div);
    div.scrollIntoView({ block: "end" });
    return div;
  }

  // The chosen item(s): pictures, the details as rows, the source; under them "Yes, this is my banknote" (green)
  // and "No, not this one". The buttons only work on the latest cards until the customer answers; typing works too.
  const cardSets = [];
  function lockCards() {
    cardSets.forEach((set) => set.querySelectorAll(".card-actions").forEach((a) => (a.hidden = true)));
  }

  function picture(src, alt) {
    const link = document.createElement("a");
    link.href = src;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const img = document.createElement("img");
    img.src = src;
    img.alt = alt;
    img.loading = "lazy";
    img.referrerPolicy = "no-referrer";
    link.appendChild(img);
    return link;
  }

  function addCards(view, active) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant msg-picker";
    const several = view.cards.length > 1;
    const buttons = [];
    view.cards.forEach((card) => {
      const article = document.createElement("article");
      article.className = "item-card";
      const title = document.createElement("h3");
      title.textContent = (several ? `${card.number}. ` : "") + card.title;
      article.appendChild(title);
      if (card.images.length) {
        const pictures = document.createElement("div");
        pictures.className = "item-pictures";
        card.images.forEach((src, i) => pictures.appendChild(picture(src, i === 0 ? "Obverse" : "Reverse")));
        article.appendChild(pictures);
      }
      if (card.rows.length) {
        const rows = document.createElement("dl");
        rows.className = "item-rows";
        card.rows.forEach(([label, value]) => {
          const dt = document.createElement("dt");
          dt.textContent = label;
          const dd = document.createElement("dd");
          dd.textContent = value;
          rows.append(dt, dd);
        });
        article.appendChild(rows);
      }
      if (card.about) {
        const about = document.createElement("p");
        about.textContent = card.about;
        article.appendChild(about);
      }
      if (card.note) {
        const note = document.createElement("p");
        note.className = "item-note";
        note.textContent = card.note;
        article.appendChild(note);
      }
      const source = document.createElement("p");
      source.className = "source";
      source.innerHTML = render(card.url ? `Source: [Numista · ${card.numista_id}](${card.url})`
                                        : `Source: Numista · ${card.numista_id}`);
      article.appendChild(source);
      if (active) {
        const actions = document.createElement("div");
        actions.className = "card-actions";
        const yes = document.createElement("button");
        yes.type = "button";
        yes.className = "button confirm";
        yes.textContent = several ? "Yes, this one is mine" : `Yes, this is my ${kind}`;
        yes.addEventListener("click", () => answerCard(card.number, yes.textContent));
        actions.appendChild(yes);
        buttons.push(yes);
        article.appendChild(actions);
      }
      div.appendChild(article);
    });
    if (active) {
      const actions = document.createElement("div");
      actions.className = "card-actions";
      const no = document.createElement("button");
      no.type = "button";
      no.className = "button";
      no.textContent = several ? "No, none of these" : "No, not this one";
      no.addEventListener("click", () => answerCard(0, no.textContent));
      actions.appendChild(no);
      buttons.push(no);
      div.appendChild(actions);
    }
    const footer = document.createElement("p");
    footer.innerHTML = render(view.footer);
    div.appendChild(footer);
    list.appendChild(div);
    cardSets.push(div);
    div.scrollIntoView({ block: "end" });
    function answerCard(number, text) {
      post(script.dataset.cardUrl, { number }, text, buttons);
    }
    return div;
  }

  function addMessage(m, active = false) {
    if (m.picker) return addPicker(m.picker, active);
    if (m.card) return addCards(m.card, active);
    return add(m.role, m.text);
  }

  // Which list or card still takes clicks: the latest one, while the chat waits for that answer.
  const isActive = (m, phase, confirmed) =>
    (m.picker && phase === "results") || (m.card && phase === "selected" && !confirmed);

  // The chat's name in the list: it changes with the first description.
  function showTitle(title) {
    const link = document.querySelector(".chat-list li[data-current] a");
    if (!title || !link || link.title === title) return;
    link.title = title;
    link.firstChild.textContent = `${title} `;
  }

  // Kind and method: only their buttons. Period: its buttons, and the text box for typing the years instead.
  function showPhase(phase, confirmed = false) {
    if (phase !== "results") lockPickers();
    if (phase !== "selected" || confirmed) lockCards();
    kindPicker.hidden = phase !== "choose_kind";
    methodPicker.hidden = phase !== "choose_method";
    periodPicker.hidden = phase !== "choose_period";
    const picker = phase === "choose_kind" ? kindPicker : phase === "choose_method" ? methodPicker : null;
    form.hidden = picker !== null;
    (picker || form).scrollIntoView({ block: "end" });
    if (!picker) input.focus();
  }

  async function post(url, body, userText, controls) {
    add("user", userText);
    const pending = add("assistant", "…", "pending");
    controls.forEach((c) => (c.disabled = true));
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      pending.remove();
      if (!response.ok) throw new Error(data.error || response.statusText);
      if (data.messages.some((m) => m.picker)) lockPickers();
      if (data.messages.some((m) => m.card)) lockCards();
      kind = data.kind || kind;
      data.messages.forEach((m) => addMessage(m, isActive(m, data.phase, data.card_confirmed)));
      foundCount = data.found_count ?? foundCount;
      showTitle(data.chat_title);
      showPhase(data.phase, data.card_confirmed);
    } catch (error) {
      pending.remove();
      add("assistant", `Something went wrong: ${error.message}`, "error");
    } finally {
      controls.forEach((c) => (c.disabled = false));
    }
  }

  const view = JSON.parse(document.getElementById("view").textContent);
  let foundCount = view.found_count || 0;
  let kind = view.kind || "item";
  const lastView = view.messages.map((m) => Boolean(m.picker || m.card)).lastIndexOf(true);
  view.messages.forEach((m, i) =>
    addMessage(m, i === lastView && isActive(m, view.phase, view.card_confirmed)));
  showPhase(view.phase, view.card_confirmed);

  const kindButtons = [...kindPicker.querySelectorAll("button")];
  kindButtons.forEach((button) =>
    button.addEventListener("click", () =>
      post(script.dataset.kindUrl, { kind: button.dataset.kind }, button.querySelector("span").textContent, kindButtons),
    ),
  );
  const methodButtons = [...methodPicker.querySelectorAll("button:not([data-method=photo])")];
  methodButtons.forEach((button) =>
    button.addEventListener("click", () =>
      post(script.dataset.methodUrl, { method: button.dataset.method }, button.querySelector("span").textContent,
           methodButtons),
    ),
  );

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
    document.getElementById("delete-name").textContent = item.querySelector("a").title;
    document.getElementById("delete-found").hidden = count === 0;
    document.getElementById("delete-count").textContent = count === 1 ? "1 item" : `${count} items`;
    document.getElementById("delete-keep").hidden = count === 0;
    document.getElementById("delete-all").textContent = count ? "Delete chat and Found items" : "Delete chat";
    dialog.returnValue = "cancel";
    dialog.showModal();
  }
  const currentItem = document.querySelector(".chat-list li[data-current]");
  document.getElementById("delete-chat").addEventListener("click", () => confirmDelete(currentItem));
  document.querySelectorAll(".chat-delete").forEach((button) =>
    button.addEventListener("click", () => confirmDelete(button.closest("li"))),
  );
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
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      if (current) window.location.assign(data.redirect);
      else item.remove();
    } catch (error) {
      add("assistant", `Could not delete the chat: ${error.message}`, "error");
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    post(script.dataset.url, { text }, text, [form.querySelector("button")]);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
})();
