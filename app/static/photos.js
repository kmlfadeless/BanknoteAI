// My photos: each photo's Remove button, confirmed in the dialog. The menu link goes when none is left. With several
// pages the page is reloaded after a removal, so the next photo moves up (the server clamps an emptied last page).
(() => {
  const paged = Number(document.querySelector(".my-photos")?.dataset.pages || 1) > 1;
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
      if (paged && data.left > 0) return window.location.reload();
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
