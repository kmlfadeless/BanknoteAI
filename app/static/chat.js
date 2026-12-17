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

  // Kind and method: only their buttons. Period: its buttons, and the text box for typing the years instead.
  function showPhase(phase) {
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
      data.messages.forEach((m) => add(m.role, m.text));
      foundCount = data.found_count ?? foundCount;
      showPhase(data.phase);
    } catch (error) {
      pending.remove();
      add("assistant", `Something went wrong: ${error.message}`, "error");
    } finally {
      controls.forEach((c) => (c.disabled = false));
    }
  }

  const view = JSON.parse(document.getElementById("view").textContent);
  let foundCount = view.found_count || 0;
  view.messages.forEach((m) => add(m.role, m.text));
  showPhase(view.phase);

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
