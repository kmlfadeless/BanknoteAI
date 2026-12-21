// Settings: the AI model, "Save my photos" and the timezone, each saved at once.
(() => {
  const script = document.currentScript;
  const status = document.getElementById("settings-status");

  async function save(url, body, saved = "Saved. It applies from your next message.") {
    status.textContent = "Saving…";
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      status.textContent = saved;
      return true;
    } catch (error) {
      status.textContent = `Not saved: ${error.message}`;
      return false;
    }
  }

  document.querySelectorAll("[data-model]").forEach((radio) =>
    radio.addEventListener("change", () => save(script.dataset.modelUrl, { model: radio.value })));
  // The account actions: each confirmed in the dialog; the server also needs the confirmation word.
  const ACCOUNT = {
    clear: { title: "Clear all data in the account?", button: "Clear all data", url: script.dataset.clearUrl,
             text: "All your chats, your Found list, your saved photos, your usage records and your settings are " +
                   "deleted for good. You stay signed in." },
    remove: { title: "Remove your account?", button: "Remove my account", url: script.dataset.removeUrl,
              text: "Your account and all its data are deleted for good, and you are signed out. You can sign in " +
                    "again later as a new user." },
  };
  const dialog = document.getElementById("account-dialog");
  let action = null;
  document.querySelectorAll("[data-account]").forEach((button) =>
    button.addEventListener("click", () => {
      action = button.dataset.account;
      const { title, text, button: label } = ACCOUNT[action];
      document.getElementById("account-title").textContent = title;
      document.getElementById("account-text").textContent = text;
      document.getElementById("account-confirm").textContent = label;
      dialog.returnValue = "cancel";
      dialog.showModal();
    }),
  );
  dialog.addEventListener("close", async () => {
    const chosen = action;
    action = null;
    if (!chosen || dialog.returnValue !== "confirm") return;
    status.textContent = "Deleting…";
    try {
      const response = await fetch(ACCOUNT[chosen].url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm: chosen }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || response.statusText);
      window.location.assign(data.redirect);
    } catch (error) {
      status.textContent = `Not deleted: ${error.message}`;
    }
  });

  const timezone = document.querySelector("[data-timezone]");
  let zone = timezone?.value;
  timezone?.addEventListener("change", async () => {
    if (await save(script.dataset.timezoneUrl, { timezone: timezone.value }, "Saved. Times are shown in this timezone.")) {
      zone = timezone.value;
    } else {
      timezone.value = zone;
    }
  });
  // The profile country: where "Where to buy" searches shops (shared with the app).
  const country = document.querySelector("[data-country]");
  let code = country?.value;
  country?.addEventListener("change", async () => {
    if (await save(script.dataset.countryUrl, { country: country.value },
                   "Saved. Shop offers are searched in this country.")) {
      code = country.value;
    } else {
      country.value = code;
    }
  });

  const photos = document.querySelector("[data-store-photos]");
  photos?.addEventListener("change", async () => {
    if (!(await save(script.dataset.photosUrl, { store: photos.checked }))) photos.checked = !photos.checked;
  });
})();
