// My photos: each photo's Remove button, confirmed in the dialog. The menu link goes when none is left.
(() => {
  const dialog = document.getElementById("remove-dialog");
  let target = null;
  document.querySelectorAll("[data-remove]").forEach((button) =>
    button.addEventListener("click", () => {
      target = button.closest("li");
      dialog.returnValue = "cancel";
      dialog.showModal();
    }),
  );
  dialog.addEventListener("close", async () => {
    const item = target;
    target = null;
    if (!item || dialog.returnValue !== "remove") return;
    try {
      const response = await fetch(`/api/photos/${encodeURIComponent(item.dataset.photo)}/remove`, { method: "POST" });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || response.statusText);
      item.remove();
      if (data.left === 0) {
        document.getElementById("photos-empty").hidden = false;
        document.querySelector('.site-nav a[href$="/photos"]')?.remove();
      }
    } catch (error) {
      alert(`Could not remove the photo: ${error.message}`);
    }
  });
})();
