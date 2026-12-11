// A-PAT auth logic. Point API_BASE at your FastAPI server.
const API_BASE = "http://localhost:8000/api";

const $ = (s, r = document) => r.querySelector(s);
const emailRe = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function setError(input, msg) {
  const field = input.closest(".field");
  field.classList.toggle("invalid", !!msg);
  field.querySelector(".error").textContent = msg || "";
}

function showAlert(msg, type = "error") {
  const el = $("#alert");
  el.className = `alert alert--${type} show`;
  el.textContent = msg;
}

// Show / hide password
const toggle = $("#togglePw");
if (toggle) {
  toggle.addEventListener("click", () => {
    const pw = $("#password");
    const show = pw.type === "password";
    pw.type = show ? "text" : "password";
    toggle.textContent = show ? "Hide" : "Show";
    toggle.setAttribute("aria-pressed", String(show));
  });
}

// Login
const form = $("#loginForm");
if (form) {
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    $("#alert").classList.remove("show");

    const email = $("#email"), password = $("#password");
    let ok = true;
    if (!emailRe.test(email.value.trim())) { setError(email, "Enter a valid email address."); ok = false; } else setError(email);
    if (password.value.length < 8) { setError(password, "Password must be at least 8 characters."); ok = false; } else setError(password);
    if (!ok) return;

    const btn = $("#submitBtn");
    btn.disabled = true; btn.textContent = "Signing in…";
    try {
      const res = await fetch(`${API_BASE}/auth/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: email.value.trim(), password: password.value })
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "Email or password is incorrect.");

      // JWT from FastAPI: { access_token, token_type }
      const store = $("#remember").checked ? localStorage : sessionStorage;
      store.setItem("apat_token", data.access_token);
      showAlert("Signed in. Redirecting…", "ok");
      setTimeout(() => (window.location.href = "dashboard.html"), 600);
    } catch (err) {
      const offline = err instanceof TypeError;
      showAlert(offline ? "Can't reach the server. Check that the API is running." : err.message);
    } finally {
      btn.disabled = false; btn.textContent = "Sign in";
    }
  });
}
