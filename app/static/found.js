// Found page: removes an item (the × next to it) or a whole entry ("Remove all"), sent as JSON. With several
// pages the page is reloaded after a removal: the following items move up (an emptied last page shows the one before:
// the server never returns a page beyond the last).
(() => {
  const script = document.currentScript;
  const paged = Number(document.querySelector(".found")?.dataset.pages || 1) > 1;

  async function remove(chatId, item) {
    const response = await fetch(script.dataset.removeUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: chatId, numista_id: (item && item.dataset.numista) || "",
                             item_id: (item && item.dataset.item) || "" }),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || response.statusText);
  }

  // After an item goes: "3 banknotes" -> "2 banknotes" -> "banknote"; "Remove all" only for several items.
  function refresh(entry) {
    const count = Number(entry.dataset.total);
    if (count < 1 || !entry.querySelector("[data-numista]")) {
      entry.remove();
    } else {
      const kind = entry.dataset.kind;
      entry.querySelector(".tag").textContent = count > 1 ? `${count} ${kind}s` : kind;
      if (count === 1) entry.querySelector("[data-remove-all]")?.remove();
    }
    if (!document.querySelector("[data-chat]")) document.getElementById("found-empty").hidden = false;
  }

  async function run(button, entry, item, question) {
    if (!window.confirm(question)) return;
    button.disabled = true;
    try {
      await remove(entry.dataset.chat, item);
      if (paged) return window.location.reload();
      if (item) {
        item.remove();
        entry.dataset.total = Number(entry.dataset.total) - 1;
      } else entry.querySelectorAll("[data-numista]").forEach((i) => i.remove());
      refresh(entry);
    } catch (error) {
      button.disabled = false;
      window.alert(`Could not remove it: ${error.message}`);
    }
  }

  document.querySelectorAll("[data-remove]").forEach((button) =>
    button.addEventListener("click", () => {
      const entry = button.closest("[data-chat]");
      const item = button.closest("[data-numista]");
      const several = Number(entry.dataset.total) > 1; // of the whole entry: the rest may be on another page
      // The last item of an entry is the whole entry: removed as such (a deleted chat's stub goes with it).
      run(button, entry, several ? item : null, "Remove this item from Found?");
    }),
  );
  document.querySelectorAll("[data-remove-all]").forEach((button) =>
    button.addEventListener("click", () =>
      run(button, button.closest("[data-chat]"), null, "Remove all of these from Found?")),
  );
})();
