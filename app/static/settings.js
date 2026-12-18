// Search settings: every switch is saved at once; the page shows what is on after the server's checks.
(() => {
  const script = document.currentScript;
  const status = document.getElementById("settings-status");

  function apply(view) {
    const byName = Object.fromEntries(view.tools.map((t) => [t.name, t]));
    document.querySelectorAll("[data-tool]").forEach((box) => {
      const tool = byName[box.dataset.tool];
      if (!tool) return;
      box.checked = tool.chosen;
      const label = box.closest(".setting");
      label.classList.toggle("is-off", !tool.on);
      let note = label.querySelector("[data-needs]");
      if (tool.needs.length) {
        if (!note) {
          note = document.createElement("small");
          note.className = "setting-note";
          note.dataset.needs = "";
          label.querySelector("span").append(document.createElement("br"), note);
        }
        note.textContent = `Off: needs ${tool.needs.join(", ")}.`;
      } else if (note) {
        note.previousSibling?.remove();
        note.remove();
      }
    });
    document.querySelector("[data-local-only]").checked = view.local_only;
  }

  async function save(changes) {
    status.textContent = "Saving…";
    try {
      const response = await fetch(script.dataset.saveUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ changes }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      apply(data);
      status.textContent = "Saved. It applies from your next message.";
    } catch (error) {
      status.textContent = `Not saved: ${error.message}`;
    }
  }

  document.querySelectorAll("[data-tool]").forEach((box) =>
    box.addEventListener("change", () => save({ [box.dataset.tool]: box.checked })));
  document.querySelector("[data-local-only]").addEventListener("change", (event) =>
    save({ local_only: event.target.checked }));
  document.querySelectorAll("[data-model]").forEach((radio) =>
    radio.addEventListener("change", async () => {
      status.textContent = "Saving…";
      try {
        const response = await fetch(script.dataset.modelUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: radio.value }),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || response.statusText);
        status.textContent = "Saved. It applies from your next message.";
      } catch (error) {
        status.textContent = `Not saved: ${error.message}`;
      }
    }));
})();
