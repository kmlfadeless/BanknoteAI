// The "Mobile app" page: the version and size of the APK the server offers (nginx serves /download/, not the app).
// Until the first release there is none: the button is then disabled and the QR code (wide screens) hidden.
(async () => {
  const button = document.getElementById("apk-download");
  const status = document.getElementById("apk-status");
  const qr = document.getElementById("apk-qr");
  if (!button || !status) return;
  const unavailable = () => {
    if (qr) qr.hidden = true;
    button.removeAttribute("href");
    button.setAttribute("aria-disabled", "true");
    button.classList.add("disabled");
    status.textContent = "The app is not available yet. Please come back soon.";
  };
  try {
    const [version, apk] = await Promise.all([
      fetch("/download/version.txt", { cache: "no-store" }),
      fetch("/download/banknoteai.apk", { method: "HEAD", cache: "no-store" }),
    ]);
    if (!version.ok || !apk.ok) return unavailable();
    const number = (await version.text()).trim();
    const bytes = Number(apk.headers.get("Content-Length"));
    const size = bytes > 0 ? ` · ${(bytes / 1048576).toFixed(1)} MB` : "";
    if (/^[0-9][0-9A-Za-z.+-]{0,30}$/.test(number)) {
      status.textContent = `Version ${number}${size} · Android 10 or newer, 64-bit phones.`;
    }
  } catch {
    // Offline or blocked: keep the link; the download itself shows what is wrong.
  }
})();
