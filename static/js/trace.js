(function () {
  const $ = (id) => document.getElementById(id);
  const SAMPLE_QUERY = "transparent pastel frame between rectangle and square";

  function stageStyle(step) {
    const m = String(step.model || "").toLowerCase();
    const v = String(step.verdict || "").toLowerCase();
    if (v.includes("block") || v.includes("fail") || v.includes("reject") || v.includes("deny")) {
      return { bg: "#fef2f2", border: "#fca5a5", color: "#991b1b", badgeBg: "#fee2e2", tier: "Blocked" };
    }
    if (
      m.includes("nova-lite") ||
      m.includes("vision") ||
      m.includes("tier-2") ||
      m.includes("vlm") ||
      (m.includes("gpt-4o") && !m.includes("gpt-4o-mini"))
    ) {
      return { bg: "#f5f3ff", border: "#c4b5fd", color: "#5b21b6", badgeBg: "#ede9fe", tier: "Tier-2 Vision" };
    }
    if (
      m.includes("nova-micro") ||
      m.includes("gpt-4o-mini") ||
      m.includes("openai:") ||
      m.includes("bedrock:") ||
      m.includes("isolated_guard_l2") ||
      m.includes("vllm") ||
      m.includes("slm") ||
      m.includes("tier-1")
    ) {
      return { bg: "#eff6ff", border: "#93c5fd", color: "#1d4ed8", badgeBg: "#dbeafe", tier: "Tier-1 SLM" };
    }
    return { bg: "#f0fdf4", border: "#86efac", color: "#166534", badgeBg: "#dcfce7", tier: "Tier-0 Deterministic" };
  }

  function syncUrlRun(runId) {
    if (!runId || !window.history || !window.history.replaceState) return;
    const url = new URL(window.location.href);
    url.searchParams.set("run", runId);
    window.history.replaceState({}, "", url.toString());
  }

  function ensureOptionSelected(runId, label) {
    const sel = $("recent-runs-select");
    if (!sel || !runId) return;
    const existing = Array.from(sel.options).find((o) => o.value === runId);
    if (!existing) {
      if (sel.options.length === 1 && !sel.options[0].value) {
        clear(sel);
      }
      sel.appendChild(el("option", { value: runId }, label || `${runId} · Direct trace`));
    }
    sel.value = runId;
  }

  function renderTimeline(steps) {
    const timeline = $("trace-timeline");
    if (!timeline) return;
    clear(timeline);
    if (!steps || !steps.length) {
      timeline.classList.add("hidden");
      return;
    }

    timeline.classList.remove("hidden");

    const legendItems = [
      ["Tier-0 Deterministic", "#f0fdf4", "#86efac", "#166534"],
      ["Tier-1 SLM", "#eff6ff", "#93c5fd", "#1d4ed8"],
      ["Tier-2 Vision", "#f5f3ff", "#c4b5fd", "#5b21b6"],
      ["Blocked", "#fef2f2", "#fca5a5", "#991b1b"],
    ];

    const legend = el(
      "div",
      { style: { display: "flex", gap: "6px", flexWrap: "wrap", alignItems: "center" } },
      legendItems.map(([label, bg, border, color]) =>
        el(
          "span",
          {
            style: {
              background: bg,
              border: `1px solid ${border}`,
              color,
              borderRadius: "999px",
              padding: "2px 9px",
              fontSize: "11px",
              fontWeight: "700",
            },
          },
          label
        )
      )
    );

    timeline.appendChild(
      el(
        "div",
        {
          style: {
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "10px",
            flexWrap: "wrap",
            marginBottom: "10px",
          },
        },
        [el("h2", { style: { margin: "0" } }, "Execution Stage Timeline"), legend]
      )
    );

    const strip = el("div", {
      style: {
        display: "flex",
        flexWrap: "wrap",
        alignItems: "stretch",
        gap: "8px",
      },
    });

    steps.forEach((s, idx) => {
      if (idx > 0) {
        strip.appendChild(
          el(
            "div",
            {
              "aria-hidden": "true",
              style: {
                display: "flex",
                alignItems: "center",
                color: "var(--ink-subtle)",
                fontWeight: "800",
                fontSize: "14px",
                padding: "0 1px",
              },
            },
            "→"
          )
        );
      }

      const st = stageStyle(s);
      const costNum = Number(s.cost_inr || 0);
      const costText = costNum > 0 ? `₹${costNum.toFixed(4)}` : "₹0";
      const verdictText = s.verdict || "ok";
      const modelText = s.model || "deterministic";

      const pill = el(
        "button",
        {
          type: "button",
          title: s.note ? `${s.name}: ${s.note}` : s.name,
          onClick: () => {
            const row = document.getElementById(`trace-step-row-${idx}`);
            if (row) {
              row.scrollIntoView({ behavior: "smooth", block: "center" });
              const det = row.querySelector("details");
              if (det) det.open = true;
            }
          },
          style: {
            appearance: "none",
            textAlign: "left",
            cursor: "pointer",
            background: st.bg,
            border: `1.5px solid ${st.border}`,
            color: st.color,
            borderRadius: "10px",
            padding: "8px 11px",
            minWidth: "152px",
            maxWidth: "240px",
            display: "flex",
            flexDirection: "column",
            gap: "3px",
          },
        },
        [
          el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" } }, [
            el("span", { class: "mono", style: { fontWeight: "800", fontSize: "12px" } }, `${idx + 1}. ${s.name}`),
            el(
              "span",
              {
                class: "mono",
                style: {
                  background: st.badgeBg,
                  padding: "1px 6px",
                  borderRadius: "999px",
                  fontSize: "10.5px",
                  fontWeight: "700",
                  whiteSpace: "nowrap",
                },
              },
              `${s.time_ms ?? 0} ms`
            ),
          ]),
          el("div", { class: "mono", style: { fontSize: "11px", opacity: "0.92", wordBreak: "break-word" } }, modelText),
          el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "6px", marginTop: "2px", fontSize: "10.5px", fontWeight: "700" } }, [
            el("span", { class: "mono" }, costText),
            el(
              "span",
              {
                class: "mono",
                style: {
                  background: "rgba(255,255,255,0.7)",
                  border: `1px solid ${st.border}`,
                  borderRadius: "999px",
                  padding: "1px 6px",
                },
              },
              verdictText
            ),
          ]),
        ]
      );

      strip.appendChild(pill);
    });

    timeline.appendChild(strip);
  }

  function renderEmptyState(errorMsg) {
    const stats = $("trace-stats");
    const timeline = $("trace-timeline");
    const box = $("trace-steps");
    clear(stats);
    if (timeline) {
      clear(timeline);
      timeline.classList.add("hidden");
    }
    clear(box);
    $("trace-meta").textContent = errorMsg ? `Trace service notice: ${errorMsg}` : "No execution traces recorded yet.";

    const statusLine = el("div", {
      id: "sample-trace-status",
      class: "mono hidden",
      style: { marginTop: "10px", fontSize: "12px" },
    });

    const sampleBtn = el(
      "button",
      {
        type: "button",
        id: "run-sample-trace-btn",
        class: "btn-primary",
        onClick: async () => {
          sampleBtn.disabled = true;
          sampleBtn.textContent = "Running sample trace...";
          statusLine.classList.remove("hidden");
          statusLine.style.color = "var(--ink-muted)";
          statusLine.textContent = `Running POST /api/v1/search for "${SAMPLE_QUERY}"...`;
          try {
            const res = await fetch("/api/v1/search", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ query: SAMPLE_QUERY }),
            });
            const text = await res.text();
            let data = null;
            try {
              data = text ? JSON.parse(text) : {};
            } catch {
              throw new Error(`Invalid JSON response (HTTP ${res.status})`);
            }
            if (!res.ok) {
              const msg = (data && (data.detail || data.message)) || `HTTP ${res.status}`;
              throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
            }
            const runId = data.run_id;
            if (!runId) {
              throw new Error("Search succeeded but did not return a run_id.");
            }
            await loadRecent();
            ensureOptionSelected(runId, `${runId} · ${data.status || "ok"} · ${SAMPLE_QUERY.slice(0, 40)}`);
            syncUrlRun(runId);
            await loadTrace(runId);
          } catch (err) {
            statusLine.style.color = "var(--danger)";
            statusLine.textContent = `Sample trace failed: ${err.message}`;
          } finally {
            sampleBtn.disabled = false;
            sampleBtn.textContent = "Run Sample Trace";
          }
        },
      },
      "Run Sample Trace"
    );

    box.appendChild(
      el(
        "div",
        {
          style: {
            textAlign: "center",
            padding: "28px 18px",
            maxWidth: "560px",
            margin: "0 auto",
          },
        },
        [
          el("h2", { style: { margin: "0 0 8px", fontSize: "18px", color: "var(--brand)" } }, errorMsg ? "Could not load recent traces" : "No execution traces recorded yet"),
          el(
            "p",
            { style: { margin: "0 0 18px", fontSize: "13.5px", color: "var(--ink-muted)" } },
            errorMsg
              ? `${errorMsg}. Trigger a fresh search to capture a live stage-by-stage execution trace.`
              : `Run a 1-click sample search ("${SAMPLE_QUERY}") to inspect the full pipeline timeline, per-stage latency, model tier, and deterministic audit details.`
          ),
          el("div", { style: { display: "flex", justifyContent: "center", gap: "10px", flexWrap: "wrap" } }, [
            sampleBtn,
            el("a", { href: "/", class: "btn-secondary" }, "Go to Search →"),
          ]),
          statusLine,
        ]
      )
    );
  }

  async function loadRecent() {
    const sel = $("recent-runs-select");
    clear(sel);
    try {
      const data = await PrismAPI.getRecentTraces();
      const runs = data.runs || [];
      if (!runs.length) {
        sel.appendChild(el("option", { value: "" }, "No traces recorded yet"));
        return { firstRunId: null, error: null };
      }
      runs.forEach((r) => {
        sel.appendChild(el("option", { value: r.run_id }, `${r.run_id} · ${r.status} · ${(r.query || "").slice(0, 40)}`));
      });
      return { firstRunId: runs[0].run_id, error: null };
    } catch (err) {
      sel.appendChild(el("option", { value: "" }, "API offline"));
      return { firstRunId: null, error: err.message || "API offline" };
    }
  }

  async function loadTrace(runId) {
    if (!runId) return;
    const stats = $("trace-stats");
    const timeline = $("trace-timeline");
    const box = $("trace-steps");
    clear(stats);
    if (timeline) {
      clear(timeline);
      timeline.classList.add("hidden");
    }
    clear(box);
    box.appendChild(el("div", { style: { color: "var(--ink-subtle)", fontSize: "13px" } }, `Loading trace ${runId}...`));
    try {
      const t = await PrismAPI.getTrace(runId);
      clear(box);
      $("trace-meta").textContent = `Run ${t.run_id} · Query: "${t.request?.query || "(photo)"}" · Status: ${t.status}`;

      const steps = t.steps || [];
      const cards = [
        ["Total Latency", `${t.total_time_ms ?? 0} ms`],
        ["Total Cost", `₹${Number(t.total_cost_inr || 0).toFixed(4)}`],
        ["Steps Executed", String(steps.length)],
        ["Prompt vs Raw Tokens", `${t.prompt_tokens ?? 0} / ${t.raw_catalog_tokens ?? 0}`],
      ];
      cards.forEach(([label, val]) => {
        stats.appendChild(el("div", { class: "stat-card" }, [el("div", { class: "label" }, label), el("div", { class: "val" }, val)]));
      });

      renderTimeline(steps);

      const tbl = el("table", { class: "data-table" });
      tbl.appendChild(
        el("thead", {}, [el("tr", {}, ["Step", "Model / Engine", "Latency (ms)", "Cost (₹)", "Verdict", "Details"].map((h) => el("th", {}, h)))])
      );
      const tb = el("tbody");
      steps.forEach((s, idx) => {
        const st = stageStyle(s);
        const details = el("details", {}, [
          el("summary", { style: { cursor: "pointer", fontWeight: "600" } }, s.note || "Inspect input/output"),
          el("div", { class: "code-block", style: { marginTop: "6px" } }, JSON.stringify({ input: s.input, output: s.output }, null, 2)),
        ]);
        tb.appendChild(
          el("tr", { id: `trace-step-row-${idx}` }, [
            el("td", { class: "mono", style: { fontWeight: "700" } }, s.name),
            el("td", { class: "mono" }, s.model || "deterministic"),
            el("td", { class: "mono" }, String(s.time_ms ?? 0)),
            el("td", { class: "mono" }, `₹${Number(s.cost_inr || 0).toFixed(5)}`),
            el("td", {}, [
              el(
                "span",
                {
                  class: "mono",
                  style: {
                    background: st.bg,
                    border: `1px solid ${st.border}`,
                    color: st.color,
                    borderRadius: "999px",
                    padding: "2px 8px",
                    fontSize: "11px",
                    fontWeight: "700",
                    display: "inline-block",
                  },
                },
                s.verdict || "ok"
              ),
            ]),
            el("td", {}, details),
          ])
        );
      });
      tbl.appendChild(tb);
      box.appendChild(tbl);
    } catch (err) {
      clear(box);
      box.appendChild(
        el("div", { class: "banner danger", style: { marginBottom: "0" } }, `Could not load trace ${runId}: ${err.message}`)
      );
    }
  }

  $("recent-runs-select").addEventListener("change", () => {
    const selected = $("recent-runs-select").value;
    if (selected) {
      syncUrlRun(selected);
      loadTrace(selected);
    }
  });

  $("load-trace-btn").addEventListener("click", () => {
    const selected = $("recent-runs-select").value;
    if (selected) {
      syncUrlRun(selected);
      loadTrace(selected);
    }
  });

  (async function init() {
    const params = new URLSearchParams(window.location.search);
    const paramRun = params.get("run") || params.get("run_id");
    const { firstRunId, error } = await loadRecent();
    const target = paramRun || firstRunId;
    if (target) {
      ensureOptionSelected(target, `${target} · Direct link`);
      await loadTrace(target);
    } else {
      renderEmptyState(error);
    }
  })();
})();
