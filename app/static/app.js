(function () {
  var form = document.getElementById("form");
  var result = document.getElementById("result");
  var go = document.getElementById("go");
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var data = new FormData(form);
    go.disabled = true;
    go.textContent = "Looking at the leaf…";
    fetch("/api/predict", { method: "POST", body: data })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        go.disabled = false;
        go.textContent = "Identify (offline)";
        if (!j.ok) { alert(j.error || "Something went wrong"); return; }
        result.classList.remove("hidden");
        document.getElementById("orig").src = j.image_url;
        document.getElementById("over").src = j.overlay_url;
        var p = j.prediction, s = j.severity, a = j.advisory, g = j.gate;
        document.getElementById("title").textContent =
          (a.name || p.label) + "  ·  " + s.severity_tier;
        document.getElementById("stats").textContent =
          "Confidence " + (p.confidence * 100).toFixed(1) + "%   ·   " +
          "lesion area " + s.severity_percent + "%   ·   " +
          (p.latency_ms ? ("latency " + p.latency_ms.toFixed(0) + " ms (" + p.backend + ")") : "");
        document.getElementById("advice").textContent = a.text || "";
        document.getElementById("disc").textContent = a.disclaimer || "";
        document.getElementById("device").textContent = j.device_note || "";
        var banner = document.getElementById("banner");
        if (g && g.escalate) {
          banner.hidden = false;
          banner.textContent = a.escalate_message || ("Please ask your nearest KVK. Reasons: " + (g.reasons || []).join(", "));
        } else {
          banner.hidden = true;
        }
        result.scrollIntoView({ behavior: "smooth", block: "start" });
      })
      .catch(function (e) {
        go.disabled = false;
        go.textContent = "Identify (offline)";
        alert("Could not run the model: " + e);
      });
  });
})();
