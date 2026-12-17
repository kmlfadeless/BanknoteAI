// Found page: removes an item, or a whole entry, from the list (sent as JSON).
(() => {
  const script = document.currentScript;

  async function remove(chatId, numistaId) {
    const response = await fetch(script.dataset.removeUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat_id: chatId, numista_id: numistaId || "" }),
    });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || response.statusText);
  }

  document.querySelectorAll("[data-remove]").forEach((button) =>
    button.addEventListener("click", async () => {
      const entry = button.closest("[data-chat]");
      const item = button.closest("[data-numista]");
      const question = item ? "Remove this item from Found?" : "Remove this entry from Found?";
      if (!window.confirm(question)) return;
      button.disabled = true;
      try {
        await remove(entry.dataset.chat, item && item.dataset.numista);
        (item || entry).remove();
        if (item && !entry.querySelector("[data-numista]")) entry.remove();
        if (item && entry.querySelectorAll("[data-numista]").length === 1) {
          entry.querySelectorAll("[data-numista] [data-remove]").forEach((b) => b.remove());
        }
        if (!document.querySelector("[data-chat]")) document.getElementById("found-empty").hidden = false;
      } catch (error) {
        button.disabled = false;
        window.alert(`Could not remove it: ${error.message}`);
      }
    }),
  );
})();
