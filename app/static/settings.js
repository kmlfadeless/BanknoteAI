// Search settings: the AI model and "Save my photos", each saved at once.
(() => {
  const script = document.currentScript;
  const status = document.getElementById("settings-status");

  async function save(url, body) {
    status.textContent = "Saving…";
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      status.textContent = "Saved. It applies from your next message.";
      return true;
    } catch (error) {
      status.textContent = `Not saved: ${error.message}`;
      return false;
    }
  }

  document.querySelectorAll("[data-model]").forEach((radio) =>
    radio.addEventListener("change", () => save(script.dataset.modelUrl, { model: radio.value })));
  const photos = document.querySelector("[data-store-photos]");
  photos?.addEventListener("change", async () => {
    if (!(await save(script.dataset.photosUrl, { store: photos.checked }))) photos.checked = !photos.checked;
  });
})();
