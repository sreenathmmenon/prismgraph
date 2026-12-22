(function () {
  const $ = (id) => document.getElementById(id);

  async function fetchJson(url, options = {}) {
    const res = await fetch(url, options);
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(`Invalid JSON from ${url} (HTTP ${res.status})`);
    }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || `HTTP ${res.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  function showInlineStatus(containerId, message, tone = "ok") {
    const box = $(containerId);
    if (!box) return;
    clear(box);
    box.classList.remove("hidden");
    const styles =
      tone === "danger"
        ? { bg: "#fef2f2", border: "#fca5a5", color: "#991b1b" }
        : tone === "info"
        ? { bg: "#eff6ff", border: "#93c5fd", color: "#1d4ed8" }
        : { bg: "#f0fdf4", border: "#86efac", color: "#166534" };
    box.appendChild(
      el(
        "div",
        {
          class: "mono",
          style: {
            background: styles.bg,
            border: `1px solid ${styles.border}`,
            color: styles.color,
            borderRadius: "8px",
            padding: "7px 11px",
            fontSize: "12px",
            fontWeight: "600",
          },
        },
        message
      )
    );
  }

  function fmtTime(iso) {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch {
      return iso;
    }
  }

  function renderCurlSnippets(lastSearchCurl) {
    const origin = window.location.origin;
    const tagEl = $("tag-feed-curl");
    if (tagEl) {
      tagEl.textContent = `curl -s "${origin}/api/v1/catalog/tags?limit=3"`;
    }
    const searchEl = $("live-search-curl");
    if (searchEl) {
      const fallback = `curl -s -X POST ${origin}/api/v1/search -H "Content-Type: application/json" -d '{"query":"transparent pastel frame between square and rectangle"}'`;
      searchEl.textContent = lastSearchCurl
        ? String(lastSearchCurl).replace(/https?:\/\/localhost:\d+/g, origin)
        : fallback;
    }
  }

  function stepStyle(step) {
    const m = String(step.model || "").toLowerCase();
    const v = String(step.verdict || "").toLowerCase();
    if (v.includes("block")) return { bg: "#fef2f2", border: "#fca5a5", color: "#991b1b" };
    if (m.includes("nova-lite") || m.includes("vision") || m.includes("gpt-4o")) return { bg: "#f5f3ff", border: "#c4b5fd", color: "#5b21b6" };
    if (m.includes("nova-micro") || m.includes("bedrock:") || m.includes("isolated_guard_l2")) return { bg: "#eff6ff", border: "#93c5fd", color: "#1d4ed8" };
    return { bg: "#f0fdf4", border: "#86efac", color: "#166534" };
  }

  function renderFlows(flows) {
    const fList = $("staff-flows-list");
    const pills = $("flow-summary-pills");
    if (!fList) return;
    clear(fList);
    if (pills) clear(pills);

    if (!flows || !flows.length) {
      fList.appendChild(el("div", { style: { color: "var(--ink-subtle)", fontSize: "13px" } }, "No search calls recorded yet. Run any query on Search (/) to see its exact execution flow and latency here."));
      return;
    }

    if (pills) {
      const zeroLlm = flows.filter((f) => String(f.routing_tier || "").startsWith("Tier-0")).length;
      const avgMs = (flows.reduce((a, b) => a + Number(b.total_time_ms || 0), 0) / flows.length).toFixed(1);
      const totalCost = flows.reduce((a, b) => a + Number(b.total_cost_inr || 0), 0).toFixed(4);
      pills.appendChild(el("span", { class: "meta-badge" }, `${flows.length} recent calls`));
      pills.appendChild(el("span", { class: "meta-badge ok" }, `Tier-0 Zero-LLM: ${Math.round((zeroLlm / flows.length) * 100)}%`));
      pills.appendChild(el("span", { class: "meta-badge" }, `Avg: ${avgMs} ms`));
      pills.appendChild(el("span", { class: "meta-badge" }, `Spend: ₹${totalCost}`));
    }

    flows.forEach((f) => {
      const isBlocked = f.status === "blocked";
      const isTier0 = String(f.routing_tier || "").startsWith("Tier-0");
      const tierColor = isBlocked ? "#b91c1c" : isTier0 ? "#166534" : "#1d4ed8";

      const pipeline = el("div", { style: { display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px", margin: "8px 0" } });
      (f.steps || []).forEach((s, idx) => {
        if (idx > 0) {
          pipeline.appendChild(el("span", { style: { color: "var(--ink-subtle)", fontWeight: "700", fontSize: "12px" } }, "→"));
        }
        const st = stepStyle(s);
        pipeline.appendChild(
          el(
            "div",
            {
              title: s.note || "",
              style: {
                background: st.bg,
                border: `1px solid ${st.border}`,
                color: st.color,
                borderRadius: "6px",
                padding: "4px 8px",
                fontSize: "11.5px",
                lineHeight: "1.3",
              },
            },
            [
              el("div", { class: "mono", style: { fontWeight: "700" } }, `${s.name} · ${s.time_ms} ms`),
              el("div", { style: { fontSize: "10.5px", opacity: "0.9" } }, `${s.model}${s.cost_inr > 0 ? ` · ₹${Number(s.cost_inr).toFixed(4)}` : " · ₹0"} (${s.verdict})`),
            ]
          )
        );
      });

      const details = el("details", { style: { marginTop: "4px", fontSize: "11.5px" } }, [
        el("summary", { style: { cursor: "pointer", color: "var(--ink-muted)", fontWeight: "600" } }, `Stage notes${f.prompt_tokens && f.raw_catalog_tokens ? ` · Tokens: ${f.prompt_tokens} vs ${f.raw_catalog_tokens} raw` : ""}`),
        el(
          "div",
          { class: "code-block", style: { marginTop: "6px", fontSize: "11px" } },
          (f.steps || []).map((s, i) => `${i + 1}. [${s.time_ms} ms | ${s.model} | ${s.verdict}] ${s.name}: ${s.note}`).join("\n")
        ),
      ]);

      fList.appendChild(
        el(
          "div",
          {
            style: {
              border: "1px solid var(--border)",
              borderLeft: `4px solid ${tierColor}`,
              borderRadius: "8px",
              padding: "10px 12px",
              marginBottom: "8px",
              background: "var(--surface)",
            },
          },
          [
            el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px" } }, [
              el("div", { style: { display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" } }, [
                el("strong", { style: { fontSize: "13px", color: "var(--brand)" } }, `"${f.query}"`),
                el("span", { class: "mono", style: { fontSize: "11px", color: "var(--ink-subtle)" } }, `${f.run_id} · ${fmtTime(f.created_at)}`),
              ]),
              el("div", { style: { display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" } }, [
                el("span", { class: "meta-badge", style: { color: tierColor, fontWeight: "700" } }, f.routing_tier || "Tier-0"),
                el("span", { class: "meta-badge" }, `${f.total_time_ms} ms`),
                el("span", { class: "meta-badge" }, `₹${Number(f.total_cost_inr || 0).toFixed(4)}`),
                el("span", { class: "meta-badge" }, f.status),
                el("a", { href: `/trace.html?run=${encodeURIComponent(f.run_id)}`, style: { fontSize: "11.5px", fontWeight: "700" } }, "Full Trace →"),
              ]),
            ]),
            pipeline,
            details,
          ]
        )
      );
    });
  }

  let lastHealId = null;
  const healBtn = $("run-self-heal-demo-btn");
  const rbBtn = $("rollback-self-heal-btn");

  async function executeRollback(healId, triggerBtn) {
    if (!healId) return;
    const prevLabel = triggerBtn ? triggerBtn.textContent : "";
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Rolling back...";
    }
    try {
      const res = await fetchJson(`/api/v1/self-heal/${encodeURIComponent(healId)}/rollback`, { method: "POST" });
      const restoredCount =
        res.restored_count ?? (res.restored_skus || res.restored_product_ids || []).length;
      showInlineStatus(
        "self-heal-status",
        `Rolled back ${healId}: restored ${restoredCount} SKUs to exact before_tags snapshot.`,
        "ok"
      );
      if (lastHealId === healId) {
        lastHealId = null;
        if (rbBtn) rbBtn.classList.add("hidden");
      }
      await loadStaff();
    } catch (err) {
      showInlineStatus("self-heal-status", `Rollback failed for ${healId}: ${err.message}`, "danger");
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = prevLabel;
      }
    }
  }

  function renderSelfHealRuns(runs) {
    const runsBox = $("self-heal-runs-list");
    if (!runsBox) return;
    clear(runsBox);

    const activeRun = (runs || []).find((r) => r.status !== "rolled_back" && !r.rolled_back_at);
    if (activeRun) {
      lastHealId = activeRun.heal_id;
      if (rbBtn) {
        rbBtn.classList.remove("hidden");
        rbBtn.textContent = `1-Click Rollback (${activeRun.heal_id})`;
      }
    } else {
      lastHealId = null;
      if (rbBtn) {
        rbBtn.classList.add("hidden");
        rbBtn.textContent = "1-Click Rollback";
      }
    }

    if (!runs || !runs.length) {
      return;
    }

    runsBox.appendChild(
      el("div", { style: { fontSize: "11.5px", fontWeight: "700", color: "var(--ink-muted)", marginBottom: "6px", textTransform: "uppercase", letterSpacing: "0.04em" } }, "Recent Self-Heal Ledger Runs")
    );

    runs.forEach((r) => {
      const isRolledBack = r.status === "rolled_back" || Boolean(r.rolled_back_at);
      const isHealed = !isRolledBack && Number(r.after_hits || 0) > Number(r.before_hits || 0);
      const borderColor = isRolledBack ? "var(--ink-subtle)" : isHealed ? "var(--ok)" : "var(--warn)";
      const audit = r.audit || {};
      const publishedCount = (audit.published_patches || []).length;

      const rowActions = el("div", { style: { display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" } }, [
        el("span", { class: isHealed ? "meta-badge ok" : "meta-badge" }, `Status: ${r.status}`),
        el("span", { class: "meta-badge" }, `${r.before_hits ?? 0} → ${r.after_hits ?? 0} hits`),
        publishedCount ? el("span", { class: "meta-badge" }, `${publishedCount} published`) : null,
      ]);

      if (!isRolledBack) {
        const inlineRbBtn = el(
          "button",
          {
            type: "button",
            class: "btn-secondary",
            style: { fontSize: "11.5px", padding: "4px 10px" },
            onClick: () => executeRollback(r.heal_id, inlineRbBtn),
          },
          "Rollback"
        );
        rowActions.appendChild(inlineRbBtn);
      } else {
        rowActions.appendChild(
          el("span", { class: "mono", style: { fontSize: "11px", color: "var(--ink-subtle)" } }, `Rolled back ${fmtTime(r.rolled_back_at)}`)
        );
      }

      runsBox.appendChild(
        el(
          "div",
          {
            style: {
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "8px",
              border: "1px solid var(--border)",
              borderLeft: `4px solid ${borderColor}`,
              borderRadius: "8px",
              padding: "8px 11px",
              marginBottom: "6px",
              background: "var(--surface)",
            },
          },
          [
            el("div", { style: { display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" } }, [
              el("strong", { class: "mono", style: { fontSize: "12px", color: "var(--brand)" } }, r.heal_id),
              el("span", { style: { fontSize: "12.5px", color: "var(--ink)" } }, `"${r.query || ""}"`),
              el("span", { class: "mono", style: { fontSize: "11px", color: "var(--ink-subtle)" } }, fmtTime(r.created_at)),
            ]),
            rowActions,
          ]
        )
      );
    });
  }

  async function loadSelfHealRuns() {
    try {
      const data = await fetchJson("/api/v1/self-heal/runs?limit=5");
      renderSelfHealRuns(data.runs || []);
    } catch (err) {
      const runsBox = $("self-heal-runs-list");
      if (runsBox) {
        clear(runsBox);
        runsBox.appendChild(el("div", { style: { fontSize: "12px", color: "var(--ink-subtle)" } }, `Could not load self-heal runs: ${err.message}`));
      }
    }
  }

  async function loadStaff() {
    const qBox = $("staff-queue-list");
    const fBox = $("staff-failures-list");
    clear(qBox);
    clear(fBox);
    renderCurlSnippets(null);

    try {
      const data = await PrismAPI.getStaff();
      renderFlows(data.recent_flows || []);
      renderCurlSnippets(data.last_search_curl || null);

      const queue = data.queue || [];
      if (!queue.length) {
        qBox.appendChild(el("div", { style: { color: "var(--ink-subtle)" } }, "No items waiting in Review Queue."));
      } else {
        queue.forEach((item) => {
          let actionNode = el("div", { class: "mono", style: { color: "var(--ok)" } }, `Resolved: ${item.status}`);
          if (item.status === "pending") {
            const approveBtn = el("button", { type: "button", class: "btn-secondary" }, "Approve");
            const rejectBtn = el("button", { type: "button", class: "btn-danger" }, "Reject & Keep Blocked");
            const handleDecision = async (verdict, btn, busyLabel) => {
              const orig = btn.textContent;
              approveBtn.disabled = true;
              rejectBtn.disabled = true;
              btn.textContent = busyLabel;
              try {
                await PrismAPI.decideStaff(item.id, verdict, `staff-${item.id}-${verdict}`);
                showInlineStatus("queue-status", `Item ${item.id} marked ${verdict}.`, "ok");
                await loadStaff();
              } catch (err) {
                showInlineStatus("queue-status", `Failed to update ${item.id}: ${err.message}`, "danger");
                approveBtn.disabled = false;
                rejectBtn.disabled = false;
                btn.textContent = orig;
              }
            };
            approveBtn.addEventListener("click", () => handleDecision("approved", approveBtn, "Approving..."));
            rejectBtn.addEventListener("click", () => handleDecision("rejected", rejectBtn, "Rejecting..."));
            actionNode = el("div", { style: { display: "flex", gap: "8px", flexWrap: "wrap" } }, [approveBtn, rejectBtn]);
          }

          const card = el("div", { class: "panel", style: { marginBottom: "10px", borderLeft: "4px solid var(--warn)" } }, [
            el("div", { style: { display: "flex", justifyContent: "space-between", gap: "8px", alignItems: "center" } }, [
              el("strong", {}, `[${item.kind}] ${item.title || item.id}`),
              el("span", { class: "meta-badge" }, item.status),
            ]),
            el("p", { style: { margin: "6px 0", fontSize: "12.5px", color: "var(--ink-muted)" } }, item.reason || ""),
            item.evidence ? el("div", { class: "code-block", style: { marginBottom: "8px" } }, JSON.stringify(item.evidence, null, 2)) : null,
            actionNode,
          ]);
          qBox.appendChild(card);
        });
      }

      const failures = data.new_cases || [];
      if (!failures.length) {
        fBox.appendChild(el("div", { style: { color: "var(--ink-subtle)" } }, "No captured failure cases yet. Trigger a blocked/no-match/rejected run or run evals."));
      } else {
        failures.forEach((fc) => {
          let promoteNode = el("div", { class: "mono", style: { color: "var(--ok)" } }, `Included in evals/tune.jsonl (${fc.replay_status || "replayed"})`);
          if (!fc.promoted) {
            const promoteBtn = el("button", { type: "button", class: "btn-primary" }, "Promote to Eval & Replay");
            promoteBtn.addEventListener("click", async () => {
              promoteBtn.disabled = true;
              promoteBtn.textContent = "Promoting & replaying...";
              try {
                const res = await PrismAPI.promoteFailure(fc.id);
                showInlineStatus(
                  "failures-status",
                  `Promoted ${fc.id} to evals/tune.jsonl · Replay verdict: ${res.replay_status || "replayed"}`,
                  "ok"
                );
                await loadStaff();
              } catch (err) {
                showInlineStatus("failures-status", `Failed to promote ${fc.id}: ${err.message}`, "danger");
                promoteBtn.disabled = false;
                promoteBtn.textContent = "Promote to Eval & Replay";
              }
            });
            promoteNode = promoteBtn;
          }

          fBox.appendChild(
            el("div", { class: "panel", style: { marginBottom: "10px", borderLeft: "4px solid var(--accent)" } }, [
              el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center" } }, [
                el("strong", {}, `${fc.id} · ${fc.kind}`),
                el("span", { class: "meta-badge" }, fc.promoted ? "PROMOTED TO TUNE" : "DRAFT"),
              ]),
              el("p", { style: { margin: "5px 0", fontSize: "12.5px" } }, `Query: "${fc.query}"`),
              el("div", { class: "mono", style: { fontSize: "11.5px", color: "var(--ink-muted)", marginBottom: "8px" } }, `Broken condition / expected: ${fc.broken_condition}`),
              promoteNode,
            ])
          );
        });
      }
    } catch (err) {
      qBox.textContent = `Could not load /api/staff: ${err.message}`;
    }

    await loadSelfHealRuns();

    const tStrip = $("ops-telemetry-strip");
    const uBox = $("unmet-demand-box");
    if (tStrip) {
      clear(tStrip);
      try {
        const tm = await fetchJson("/api/v1/ops/telemetry");
        const cb = tm.circuit_state || tm.circuit_breaker || {};
        const sb = tm.state_backend || {};
        const caches = tm.cache_stats || tm.caches || {};
        const cNames = Object.keys(caches);
        const totalHits = cNames.reduce((a, k) => a + Number(caches[k].hits || 0), 0);
        const totalReq = cNames.reduce((a, k) => a + Number(caches[k].hits || 0) + Number(caches[k].misses || 0), 0);
        const hitPct = totalReq ? Math.round((totalHits / totalReq) * 100) : 0;
        tStrip.appendChild(el("span", { class: "meta-badge" }, `State: ${sb.active_backend || sb.backend || "sqlite_wal"}`));
        tStrip.appendChild(el("span", { class: "meta-badge" }, `Circuit Breaker: ${(cb.state || "closed").toUpperCase()}`));
        tStrip.appendChild(el("span", { class: "meta-badge" }, `L1 Cache Hit: ${hitPct}%`));
        tStrip.appendChild(el("span", { class: "meta-badge" }, `Spend vs Cap: ₹${Number(tm.total_spend_inr || 0).toFixed(4)} / ₹${tm.spend_cap_inr || 150}`));
        tStrip.appendChild(el("span", { class: "meta-badge" }, `Zero-Result Rate: ${tm.zero_result_rate_pct ?? 0}%`));
        if (uBox) {
          clear(uBox);
          const unmet = tm.unmet_visual_demand || [];
          if (unmet.length) {
            uBox.appendChild(el("strong", {}, "Top Unmet Visual Demand (0-match merchandising signal): "));
            uBox.appendChild(el("span", { class: "mono" }, unmet.slice(0, 5).map((u) => `"${u.query}" (${u.count}x)`).join(" · ")));
          } else {
            uBox.textContent = "Unmet Visual Demand: 0 dead-end visual queries recorded in this instance.";
          }
        }
      } catch (err) {
        tStrip.textContent = `Telemetry offline: ${err.message}`;
      }
    }

    const cBox = $("campaigns-list");
    if (cBox) {
      clear(cBox);
      try {
        const cr = await fetchJson("/api/v1/campaigns");
        const cmps = cr.campaigns || [];
        const wrap = el("div", { style: { display: "flex", flexWrap: "wrap", gap: "8px" } });
        cmps.forEach((c) => {
          wrap.appendChild(
            el("span", { class: "meta-badge", title: `Aliases: ${(c.aliases || []).join(", ")} -> ${c.rewrite_query || c.redirect_url}` }, `${c.title} (${(c.aliases || [])[0] || c.id})`)
          );
        });
        cBox.appendChild(wrap);
      } catch (err) {
        cBox.textContent = `Could not load campaigns: ${err.message}`;
      }
    }
  }

  const cmpForm = $("campaign-form");
  if (cmpForm) {
    cmpForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const submitBtn = $("campaign-submit-btn");
      const title = $("cmp-title").value.trim();
      const aliases = $("cmp-aliases").value.split(",").map((s) => s.trim()).filter(Boolean);
      const rewrite = $("cmp-rewrite").value.trim() || null;
      if (!title || !aliases.length) {
        showInlineStatus("campaign-status", "Title and at least one alias are required.", "danger");
        return;
      }
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = "Registering...";
      }
      try {
        await fetchJson("/api/v1/campaigns", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, aliases, rewrite_query: rewrite, mode: rewrite ? "curated_collection" : "redirect_only" }),
        });
        $("cmp-title").value = "";
        $("cmp-aliases").value = "";
        $("cmp-rewrite").value = "";
        showInlineStatus("campaign-status", `Registered live campaign "${title}" (${aliases.join(", ")}) in 0 ms.`, "ok");
        await loadStaff();
      } catch (err) {
        showInlineStatus("campaign-status", `Campaign registration failed: ${err.message}`, "danger");
      } finally {
        if (submitBtn) {
          submitBtn.disabled = false;
          submitBtn.textContent = "Register Live (0 ms)";
        }
      }
    });
  }

  const skuBtn = $("test-sku-event-btn");
  if (skuBtn) {
    skuBtn.addEventListener("click", async () => {
      const box = $("sku-event-result");
      box.classList.remove("hidden");
      box.textContent = "Dispatching sku.upserted event through Dual-Reader governance gate...";
      skuBtn.disabled = true;
      const origLabel = skuBtn.textContent;
      skuBtn.textContent = "Dispatching sku.upserted...";
      try {
        const res = await fetchJson("/api/v1/catalog/events/sku-upserted", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            product_id: "SKU-LIVE-DEMO-01",
            product_name: "Crystal Pastel Pink Full Rim Square Acetate Eyeglasses",
            brand_name: "Lenskart Air",
            frame_shape: "Square",
            frame_type: "Full Rim",
            frame_material: "Acetate",
            temple_material: "Acetate",
            frame_color: "Pink Transparent",
            frame_size: "Medium",
            lenskart_price: 1999,
          }),
        });
        box.textContent = JSON.stringify(res, null, 2);
        await loadStaff();
      } catch (err) {
        box.textContent = `Event failed: ${err.message}`;
      } finally {
        skuBtn.disabled = false;
        skuBtn.textContent = origLabel;
      }
    });
  }

  if (healBtn) {
    healBtn.addEventListener("click", async () => {
      const box = $("self-heal-output");
      const origLabel = healBtn.textContent;
      healBtn.disabled = true;
      healBtn.textContent = "Running 6-stage self-heal...";
      box.textContent = "Running 6-stage fault-injection self-heal (strip tags -> 0 hits -> inspect -> guard -> staging gate -> publish -> replay)...";
      try {
        const res = await fetchJson("/api/v1/self-heal/fault-demo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        const hr = res.heal_result || res;
        lastHealId = res.heal_id || hr.heal_id || null;
        if (rbBtn && lastHealId) rbBtn.classList.remove("hidden");
        clear(box);
        box.appendChild(
          el("div", { style: { display: "flex", gap: "8px", flexWrap: "wrap", marginBottom: "8px" } }, [
            el("span", { class: "meta-badge ok" }, `Status: ${hr.status}`),
            el("span", { class: "meta-badge" }, `Recovery: ${hr.before_hits} → ${hr.after_hits} verified frames`),
            el("span", { class: "meta-badge" }, `Published: ${(hr.published_patches || []).length}`),
            el("span", { class: "meta-badge" }, `Queued HITL: ${(hr.queued_for_hitl || []).length}`),
            el("span", { class: "meta-badge" }, `Guard Blocked: ${(hr.blocked_by_guard || []).length}`),
            el("span", { class: "meta-badge" }, `Staging Gate: ${hr.staging_gate?.passed ? "PASS" : "ABORTED"}`),
            el("span", { class: "meta-badge" }, `${hr.elapsed_ms} ms`),
          ])
        );
        box.appendChild(el("div", { class: "code-block", style: { fontSize: "11px" } }, JSON.stringify(res, null, 2)));
        showInlineStatus(
          "self-heal-status",
          `Self-heal ${lastHealId || "run"} completed: ${hr.before_hits ?? 0} → ${hr.after_hits ?? 0} verified frames.`,
          "ok"
        );
        await loadStaff();
      } catch (err) {
        box.textContent = `Self-heal failed: ${err.message}`;
        showInlineStatus("self-heal-status", `Self-heal failed: ${err.message}`, "danger");
      } finally {
        healBtn.disabled = false;
        healBtn.textContent = origLabel;
      }
    });
  }

  if (rbBtn) {
    rbBtn.addEventListener("click", () => executeRollback(lastHealId, rbBtn));
  }

  $("refresh-staff-btn").addEventListener("click", loadStaff);
  loadStaff();
})();
