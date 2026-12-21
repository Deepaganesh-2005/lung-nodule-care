"use strict";

// Clear results left by the earlier portal on shared browsers.
try { localStorage.removeItem("analysisResult"); } catch {}
window.addEventListener("pageshow", event => {
  if (event.persisted) location.reload();
});

const token = document.querySelector('meta[name="csrf-token"]').content;
const authMessage = document.getElementById("authMessage");
function message(box, text, tone) {
  box.className = "alert alert-" + tone + " mt-3 mb-0";
  box.textContent = text;
  box.hidden = false;
}

function showForm(id) {
  document.querySelectorAll("[data-auth]").forEach(form => {
    form.hidden = form.id !== id;
    form.querySelector('input[type="password"]').value = "";
  });
  authMessage.hidden = true;
  document.getElementById(id).querySelector("input").focus();
}

document.querySelectorAll("[data-switch]").forEach(button => {
  button.addEventListener("click", () => showForm(button.dataset.switch));
});

async function submit(form, box, upload) {
  const button = form.querySelector("button");
  if (button.disabled) return;
  const fields = new FormData(form);
  const headers = {"X-CSRFToken": token};
  if (!upload) headers["Content-Type"] = "application/json";
  button.disabled = true;
  message(box, upload ? "Analyzing your scan and preparing the review. This can take a few minutes." : "Please wait…", "info");
  try {
    const response = await fetch(form.action, {
      method: "POST", headers,
      body: upload ? fields : JSON.stringify(Object.fromEntries(fields))
    });
    if (response.status === 413) throw new Error("The upload exceeds the 16 MB request limit.");
    if (response.status === 401 && upload) throw new Error("Your session expired. Sign in again.");
    const data = await response.json();
    if (!response.ok) throw new Error(data.message || data.error || "Request failed. Try again.");
    if (upload) {
      location.assign(data.result_url);
    } else if (form.id === "loginForm") {
      location.assign("/dashboard");
    } else {
      form.reset();
      showForm("loginForm");
      document.getElementById("loginMail").value = fields.get("email");
      document.getElementById("loginPassword").focus();
      message(box, "Account created. Sign in to continue.", "success");
    }
  } catch (err) {
    message(box, err instanceof SyntaxError || err instanceof TypeError
      ? "Cannot reach the portal. Reload this page and try again." : err.message, "warning");
  } finally {
    button.disabled = false;
  }
}

document.querySelectorAll("[data-auth], #analyzeForm").forEach(form => {
  form.addEventListener("submit", event => {
    event.preventDefault();
    const upload = form.id === "analyzeForm";
    submit(form, upload ? document.getElementById("uploadMessage") : authMessage, upload);
  });
});

document.querySelectorAll("form[data-pending]").forEach(form => {
  form.addEventListener("submit", () => {
    const button = form.querySelector("button");
    button.disabled = true;
    button.textContent = "Preparing review…";
  });
});
