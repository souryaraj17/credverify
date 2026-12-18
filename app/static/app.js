/* CredVerify Portal Interactions (Deferred) */
(function () {
    "use strict";

    function formatINR(num, decimals) {
        return "\u20b9" + Number(num).toLocaleString("en-IN", {
            minimumFractionDigits: decimals,
            maximumFractionDigits: decimals
        });
    }

    function applyDataBarWidths() {
        var bars = document.querySelectorAll("[data-bar-width]");
        bars.forEach(function (el) {
            var val = parseFloat(el.getAttribute("data-bar-width"));
            if (!isNaN(val)) {
                var clamped = Math.max(0, Math.min(100, val));
                el.style.width = clamped.toFixed(1) + "%";
            }
        });
    }

    function initEmiSimulator() {
        var root = document.querySelector("[data-emi-simulator]");
        if (!root) return;

        var amountEl = document.getElementById("simAmount");
        var tenureEl = document.getElementById("simTenure");
        var prepayEl = document.getElementById("simPrepay");
        if (!amountEl || !tenureEl || !prepayEl) return;

        var amountLbl = document.getElementById("simAmountLabel");
        var tenureLbl = document.getElementById("simTenureLabel");
        var prepayLbl = document.getElementById("simPrepayLabel");
        var rateOut = document.getElementById("simRateOut");
        var emiOut = document.getElementById("simEmiOut");
        var interestOut = document.getElementById("simInterestOut");
        var totalOut = document.getElementById("simTotalOut");
        var savingsRow = document.getElementById("simSavingsRow");
        var appId = Number(root.getAttribute("data-application-id"));
        var debounceTimer = null;

        async function runSimulation() {
            var payload = {
                application_id: appId,
                amount: Number(amountEl.value),
                tenure_months: Number(tenureEl.value),
                monthly_prepayment: Number(prepayEl.value)
            };
            try {
                var resp = await fetch("/api/emi/simulate", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                if (!resp.ok) return;
                var data = await resp.json();
                rateOut.textContent = Number(data.annual_rate).toFixed(2) + "% p.a.";
                emiOut.textContent = formatINR(data.monthly_emi, 2);
                interestOut.textContent = formatINR(data.total_interest, 2);
                totalOut.textContent = formatINR(data.total_payment, 2);
                if (data.interest_saved > 0) {
                    savingsRow.textContent =
                        "Prepayment saves " + formatINR(data.interest_saved, 2) +
                        " in interest and reduces tenure by " + data.months_saved + " month(s).";
                    savingsRow.classList.remove("d-none");
                } else {
                    savingsRow.classList.add("d-none");
                }
            } catch (_err) {
                /* Keep last valid readout if request is interrupted */
            }
        }

        function onSlide() {
            amountLbl.textContent = formatINR(amountEl.value, 0);
            tenureLbl.textContent = tenureEl.value + " months";
            prepayLbl.textContent = formatINR(prepayEl.value, 0) + " / month";
            if (debounceTimer) clearTimeout(debounceTimer);
            debounceTimer = setTimeout(runSimulation, 120);
        }

        amountEl.addEventListener("input", onSlide);
        tenureEl.addEventListener("input", onSlide);
        prepayEl.addEventListener("input", onSlide);
    }

    function initLiveRefresh() {
        var toggle = document.getElementById("liveRefreshToggle");
        if (!toggle) return;

        var STORAGE_KEY = "credverify_live_refresh";
        var timerId = null;

        function syncTimer() {
            if (timerId) {
                clearInterval(timerId);
                timerId = null;
            }
            if (toggle.checked) {
                timerId = setInterval(function () {
                    window.location.reload();
                }, 30000);
            }
        }

        if (localStorage.getItem(STORAGE_KEY) === "true") {
            toggle.checked = true;
        }
        syncTimer();

        toggle.addEventListener("change", function () {
            localStorage.setItem(STORAGE_KEY, String(toggle.checked));
            syncTimer();
        });
    }

    function initPrefillSummary() {
        var btn = document.getElementById("prefillAiSummaryBtn");
        var reasonBox = document.getElementById("reason");
        if (!btn || !reasonBox) return;

        btn.addEventListener("click", function () {
            var summaryText = btn.getAttribute("data-prefill-text") || "";
            if (!summaryText) return;
            reasonBox.value = reasonBox.value.trim()
                ? reasonBox.value.trim() + " " + summaryText
                : summaryText;
            reasonBox.focus();
        });
    }

    function initAuditIntegrityVerify() {
        var btn = document.getElementById("verifyIntegrityBtn");
        var banner = document.getElementById("integrityBanner");
        if (!btn || !banner) return;

        btn.addEventListener("click", async function () {
            btn.disabled = true;
            btn.textContent = "Verifying...";
            try {
                var resp = await fetch("/admin/audit-log/verify", { credentials: "same-origin" });
                var data = await resp.json();
                banner.classList.remove("cv-alert-success", "cv-alert-danger");
                if (data.valid) {
                    banner.classList.add("cv-alert-success");
                    banner.innerHTML =
                        "<strong>Hash Chain Verified:</strong> All " +
                        data.total_entries +
                        " audit log entries match their SHA-256 chain digests.";
                } else {
                    banner.classList.add("cv-alert-danger");
                    banner.innerHTML =
                        "<strong>Integrity Failure Detected at Entry #" +
                        data.broken_at_id +
                        ".</strong> " +
                        (data.reason || "Hash chain mismatch detected.");
                }
            } catch (err) {
                banner.classList.remove("cv-alert-success");
                banner.classList.add("cv-alert-danger");
                banner.textContent = "Unable to verify audit log integrity: " + err;
            } finally {
                btn.disabled = false;
                btn.textContent = "Verify Integrity";
            }
        });
    }

    document.addEventListener("DOMContentLoaded", function () {
        applyDataBarWidths();
        initEmiSimulator();
        initLiveRefresh();
        initPrefillSummary();
        initAuditIntegrityVerify();
    });
})();
