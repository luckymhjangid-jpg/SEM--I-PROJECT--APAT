// A-PAT registration logic. Point API_BASE at your FastAPI server.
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

function strength(pw) {
  let s = 0;
  if (pw.length >= 8) s++;
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) s++;
  if (/\d/.test(pw)) s++;
  if (/[^A-Za-z0-9]/.test(pw) && pw.length >= 10) s++;
  return pw ? Math.max(s, 1) : 0;
}

// Show / hide password
$("#togglePw").addEventListener("click", () => {
  const pw = $("#password"), btn = $("#togglePw");
  const show = pw.type === "password";
  pw.type = show ? "text" : "password";
  btn.textContent = show ? "Hide" : "Show";
  btn.setAttribute("aria-pressed", String(show));
});

// Strength meter
$("#password").addEventListener("input", (e) => {
  $("#strength").dataset.level = strength(e.target.value);
});

$("#registerForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#alert").classList.remove("show");

  const name = $("#fullName"), email = $("#email"), pw = $("#password"), confirm = $("#confirm"), terms = $("#terms");
  let ok = true;

  if (name.value.trim().length < 2) { setError(name, "Enter your full name."); ok = false; } else setError(name);
  if (!emailRe.test(email.value.trim())) { setError(email, "Enter a valid email address."); ok = false; } else setError(email);
  if (pw.value.length < 8) { setError(pw, "Use at least 8 characters."); ok = false; }
  else if (!/\d/.test(pw.value) || !/[A-Za-z]/.test(pw.value)) { setError(pw, "Include both letters and numbers."); ok = false; }
  else setError(pw);
  if (confirm.value !== pw.value) { setError(confirm, "Passwords don't match."); ok = false; } else setError(confirm);
  if (!terms.checked) { setError(terms, "Accept the terms to continue."); ok = false; } else setError(terms);
  if (!ok) return;

  const btn = $("#submitBtn");
  btn.disabled = true; btn.textContent = "Creating account…";
  try {
    const res = await fetch(`${API_BASE}/auth/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ full_name: name.value.trim(), email: email.value.trim(), password: pw.value })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Couldn't create the account. Try again.");

    showAlert("Account created. Redirecting to sign in…", "ok");
    setTimeout(() => (window.location.href = "login.html"), 900);
  } catch (err) {
    showAlert(err instanceof TypeError ? "Can't reach the server. Check that the API is running." : err.message);
  } finally {
    btn.disabled = false; btn.textContent = "Create account";
  }
});
