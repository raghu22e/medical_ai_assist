(function () {
  async function submitForm(form, endpoint, buildPayload) {
    const errorEl = document.getElementById("form-error");
    const submitBtn = document.getElementById("submit-btn");
    errorEl.textContent = "";
    submitBtn.disabled = true;
    submitBtn.textContent = "Please wait...";

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify(buildPayload()),
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.success) {
        errorEl.textContent =
          (data.error && data.error.message) || `Request failed (${response.status}). Please try again.`;
        return;
      }
      window.location.href = data.redirect || "/chat";
    } catch (err) {
      errorEl.textContent = "Cannot reach the Flask server. Start the app with `python app.py` and try again.";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = form.id === "login-form" ? "Log in" : "Create account";
    }
  }

  const loginForm = document.getElementById("login-form");
  if (loginForm) {
    loginForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitForm(loginForm, "/api/auth/login", () => ({
        email: document.getElementById("email").value.trim(),
        password: document.getElementById("password").value,
      }));
    });
  }

  const signupForm = document.getElementById("signup-form");
  if (signupForm) {
    signupForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitForm(signupForm, "/api/auth/signup", () => ({
        email: document.getElementById("email").value.trim(),
        password: document.getElementById("password").value,
        confirm_password: document.getElementById("confirm_password").value,
      }));
    });
  }
})();
