(function () {
  const state = {
    query: "",
    customerId: "",
    sessionId: "sess-" + Math.random().toString(36).slice(2, 10),
    drop: [],
    look: { geometric: 0.5, clear: 0.5 },
    lastRunId: null,
    lastResponse: null,
    activeItem: null,
    lastIdemKey: null,
    cartCount: 0,
    cartRevision: 0,
    shoppers: [],
    isShowcase: false,
    showcaseQuery: "full rim frame under 2500",
    catalogCache: {},
  };

  const $ = (id) => document.getElementById(id);

  function showError(msg) {
    const b = $("api-error-banner");
    clear(b);
    b.appendChild(el("strong", {}, "API Unavailable: "));
    b.appendChild(document.createTextNode(`${msg} (API base: ${window.API_BASE})`));
    b.classList.remove("hidden");
  }

  function hideError() {
    $("api-error-banner").classList.add("hidden");
  }

  async function loadCoverage() {
    try {
      const cov = await PrismAPI.getCoverage();
      const pill = $("coverage-pill");
      if (cov.enriched > 0) {
        pill.textContent = `Indexed: ${cov.indexed}/${cov.total} · Vision: ${cov.enriched}/${cov.total}`;
      } else {
        pill.textContent = `Indexed: ${cov.indexed || cov.total}/${cov.total} · Live RAM Vision`;
      }
      pill.title = `Catalog Indexed: ${cov.indexed}/${cov.total} | Pixel Measured: ${cov.pixel_enriched}/${cov.total} | Blind VLM: ${cov.vlm_enriched}/${cov.total} (Note: static5 CDN returns 403 to server httpx; live photo/camera runs OpenCV in RAM)`;
    } catch {
      $("coverage-pill").textContent = "Tags: offline";
    }
  }

  async function loadShoppers() {
    try {
      const data = await PrismAPI.getShoppers();
      state.shoppers = data.shoppers || [];
      const presets = $("face-presets");
      clear(presets);
      state.shoppers.forEach((s, idx) => {
        const btn = el(
          "button",
          {
            type: "button",
            class: "preset-pill" + (idx === 0 ? " active" : ""),
            onClick: () => selectShopper(s.customer_id, true),
          },
          `${s.label}`
        );
        btn.dataset.cid = s.customer_id;
        presets.appendChild(btn);
      });
      if (state.shoppers.length > 0 && !state.customerId) {
        selectShopper(state.shoppers[0].customer_id, false);
        runSearch({ query: state.showcaseQuery, initialShowcase: true });
      }
    } catch (err) {
      $("shopper-summary").textContent = "Could not load shopper presets.";
    }
  }

  function selectShopper(cid, rerun) {
    state.customerId = cid;
    $("customer-input").value = cid;
    document.querySelectorAll(".preset-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.cid === cid);
    });
    const found = state.shoppers.find((s) => s.customer_id === cid);
    if (found) renderShopperCard(found);
    if (rerun) {
      if (state.query) runSearch();
      else if (state.isShowcase) runSearch({ query: state.showcaseQuery, initialShowcase: true });
    }
  }

  // ---- Display helpers (wording only; the data and the search are untouched) ----
  const titleCase = (t) => String(t || "").replace(/[_-]+/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
  const rupees = (t) => String(t || "").replace(/₹\s?(\d{4,})/g, (_, n) => "₹" + Number(n).toLocaleString("en-IN"));
  // Short shop name: the brand line, as a shop would title a frame. The full catalogue name stays in the drawer and in Proof view.
  function shortName(item) {
    const brand = String(item.brand || "").replace(/\s+Online$/i, "").trim();
    return brand || String(item.name || "").split(" ").slice(0, 3).join(" ");
  }
  function nameDetail(item) {
    const colour = item.attrs && item.attrs.colour_nuance && item.attrs.colour_nuance !== "unsure" ? titleCase(item.attrs.colour_nuance) : "";
    return [colour, item.shape ? titleCase(item.shape) : ""].filter(Boolean).join(", ");
  }
  // "Kiran · OD +0.00/+0.00@0° · OS ..." read as a sentence for shoppers.
  function friendlyShopper(s) {
    const first = String(s.name || "this shopper").split(" ")[0];
    const trait = (key) => { const hit = (s.face || []).find((t) => t.toLowerCase().startsWith(key + ":")); return hit ? hit.split(":")[1].trim().toLowerCase() : ""; };
    const face = [trait("face") && `${trait("face")} face`, trait("size") && `${trait("size")} size`].filter(Boolean).join(", ");
    const rx = String(s.rx_summary || "");
    const od = rx.match(/OD\s*([+-]?\d+(?:\.\d+)?)/i), os = rx.match(/OS\s*([+-]?\d+(?:\.\d+)?)/i), pd = rx.match(/PD\s*([\d.]+)/i);
    const power = od && os ? (Number(od[1]) === 0 && Number(os[1]) === 0 ? "no lens power" : `power right ${od[1]}, left ${os[1]}`) : "";
    const tail = [power, pd && `pupil distance ${pd[1]} mm`].filter(Boolean).join(", ");
    return `Fitting for ${first}${face ? ": " + face : ""}.${tail ? " " + tail.charAt(0).toUpperCase() + tail.slice(1) + "." : ""}`;
  }

  function buildCardSpecLine(item) {
    const attrs = item.attrs || {};
    const parts = [];
    if (item.shape) parts.push(titleCase(item.shape));
    const finish = attrs.finish && attrs.finish !== "unsure" ? titleCase(attrs.finish) : "";
    const frontT = attrs.front_transparency ?? attrs.transparency ?? 0;
    if (finish) parts.push(finish);
    else if (frontT >= 0.45) parts.push("Clear");
    const rimMatch = String(item.frame_type || item.name || "").match(/\b(Full Rim|Half Rim|Rimless)\b/i);
    if (rimMatch) parts.push(titleCase(rimMatch[1]));
    const bridge = String(attrs.bridge_feel || "").toLowerCase();
    if (bridge === "keyhole" || bridge === "saddle" || bridge === "double_bridge") {
      parts.push(`Bridge: ${bridge.replace("_bridge", "").replace("_", " ")}`);
    }
    if (parts.length < 2 && item.size) parts.push(titleCase(item.size));
    return parts.join(" · ");
  }

  function renderShopperCard(s) {
    if (!s) return;
    const summary = $("shopper-summary");
    clear(summary);
    summary.appendChild(el("span", { class: "shopper-friendly" }, friendlyShopper(s)));
    summary.appendChild(el("span", { class: "shopper-raw" }, `${s.name || s.customer_id} · ${s.rx_summary || "No Rx"}`));
    const traits = $("shopper-traits");
    clear(traits);
    const list = s.face || [];
    list.slice(0, 4).forEach((t) => traits.appendChild(el("span", { class: "trait-tag" }, t)));
    if (list.length > 4) {
      const more = el("details", { style: { width: "100%", marginTop: "4px", fontSize: "11px" } }, [
        el("summary", { style: { cursor: "pointer", color: "var(--ink-subtle)", fontWeight: "600" } }, `+${list.length - 4} more traits`),
        el("div", { class: "trait-tags", style: { marginTop: "4px" } }, list.slice(4).map((t) => el("span", { class: "trait-tag" }, t))),
      ]);
      traits.appendChild(more);
    }
  }

  async function runSearch(extra = {}) {
    hideError();
    const isShowcase = Boolean(extra.initialShowcase);
    let q = extra.query !== undefined ? extra.query : $("query-input").value.trim();
    if (!q && state.isShowcase && (extra.relax || extra.reject || extra.lookOnly || state.drop.length)) {
      q = state.showcaseQuery;
    }
    if (!q && !extra.relax && !extra.reject && !extra.lookOnly) return;
    if (isShowcase) {
      state.isShowcase = true;
      state.showcaseQuery = q;
    } else {
      state.isShowcase = false;
      state.query = q;
      $("query-input").value = q;
    }
    $("photo-banner").classList.add("hidden");

    const payload = {
      query: q,
      customer_id: state.customerId || $("customer-input").value.trim() || null,
      session_id: state.sessionId,
      drop: state.drop,
      look: extra.useLook ? state.look : null,
      previous_run: state.lastRunId,
      relax: extra.relax || null,
      reject: extra.reject || null,
    };

    try {
      const resp = await PrismAPI.search(payload);
      handleSearchResponse(resp, { initialShowcase: isShowcase });
    } catch (err) {
      showError(err.message);
    }
  }

  async function runPhotoSearch(file, sampleId = null) {
    hideError();
    state.isShowcase = false;
    const fd = new FormData();
    if (file) fd.append("photo", file);
    if (sampleId) fd.append("sample_product_id", sampleId);
    if (state.customerId) fd.append("customer_id", state.customerId);
    fd.append("session_id", state.sessionId);
    const refine = $("query-input").value.trim();
    if (refine) fd.append("refine_query", refine);

    try {
      const resp = await PrismAPI.searchPhoto(fd);
      const pb = $("photo-banner");
      clear(pb);
      const photoRaw = resp.photo_summary || "Extracted visual tags strictly in RAM and discarded image buffer immediately.";
      pb.appendChild(el("strong", {}, dual("Matched from your photo. ", "In-Memory Reference Photo Match (Zero Disk Persistence): ")));
      dual("Your photo was read once and not saved. These frames are the closest in shape, colour and see-through look.", photoRaw).forEach((n) => pb.appendChild(n));
      pb.classList.remove("hidden");
      handleSearchResponse(resp, { initialShowcase: false });
    } catch (err) {
      showError(err.message);
    }
  }

  function handleSearchResponse(resp, opts = {}) {
    state.lastResponse = resp;
    state.lastRunId = resp.run_id || null;
    (resp.results || []).forEach((r) => {
      if (r && r.id) state.catalogCache[r.id] = r;
    });
    const isShowcase = Boolean(opts.initialShowcase);
    const hero = $("hero-section");
    const showcaseLbl = $("showcase-label");
    if (isShowcase) {
      hero.classList.remove("compact");
      if (showcaseLbl) {
        const shopper = resp.shopper || state.shoppers.find((s) => s.customer_id === state.customerId);
        const first = shopper ? String(shopper.name || "you").split(" ")[0] : "you";
        const tag = shopper && shopper.label ? ` (${shopper.label})` : "";
        showcaseLbl.textContent = `Curated for ${first}${tag} — try any search or click a look above`;
        showcaseLbl.classList.remove("hidden");
      }
    } else {
      hero.classList.add("compact");
      if (showcaseLbl) showcaseLbl.classList.add("hidden");
    }
    $("compare-faces-panel").classList.add("hidden");
    if (state.lastRunId) {
      $("trace-nav-link").href = `/trace.html?run=${encodeURIComponent(state.lastRunId)}`;
    }
    if (resp.shopper) renderShopperCard(resp.shopper);
    if (resp.look) updateLookDot(resp.look.geometric, resp.look.clear);
    renderParsedChips(resp.parsed);
    renderResultHeader(resp);
    renderExecutionRouteStrip(resp);
    renderStateAndRelax(resp);
    renderResultsGrid(resp.results || []);
  }

  async function runCompareFaces(query) {
    hideError();
    state.isShowcase = false;
    state.query = query;
    $("query-input").value = query;
    $("hero-section").classList.add("compact");
    const showcaseLbl = $("showcase-label");
    if (showcaseLbl) showcaseLbl.classList.add("hidden");
    // A comparison replaces whatever the last search left on screen (stale guard or relax banners, old results).
    ["state-banner", "relax-banner", "photo-banner", "result-header", "execution-route-strip"].forEach((id) => $(id) && $(id).classList.add("hidden"));
    clear($("results-grid"));
    try {
      const data = await PrismAPI.compareFaces(query);
      const panel = $("compare-faces-panel");
      clear(panel);
      panel.classList.remove("hidden");

      const header = el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px", marginBottom: "10px" } }, [
        el("h2", { style: { margin: "0" } }, dual(`Same search, two faces: "${data.query}"`, `2-Face Geometry Rank Shift — Same Query: "${data.query}"`)),
        el("span", { class: "meta-badge ok" }, dual(data.ranking_changed ? "The top 3 change with face shape" : "Both faces get the same top 3", data.ranking_changed ? "TOP-3 RANKING SHIFTED BY FACIAL GEOMETRY" : "PROFILES COMPARED")),
      ]);
      panel.appendChild(header);

      const cols = el("div", { class: "grid-2" });
      [
        ["Profile A · Square Face (Medium)", data.profile_a],
        ["Profile B · Round Face (Medium)", data.profile_b],
      ].forEach(([title, prof]) => {
        const s = prof.shopper || {};
        const col = el("div", { style: { background: "var(--surface-alt)", borderRadius: "8px", padding: "12px", border: "1px solid var(--border)" } }, [
          el("strong", { style: { color: "var(--brand)", fontSize: "13.5px" } }, `${title} — ${s.name || ""}`),
          el("div", { class: "mono", style: { fontSize: "11px", color: "var(--ink-muted)", margin: "4px 0 8px" } }, (s.face || []).slice(0, 6).join(" · ")),
        ]);
        (prof.results || []).forEach((r, idx) => {
          col.appendChild(
            el(
              "div",
              {
                style: { display: "flex", gap: "10px", alignItems: "center", background: "#fff", border: "1px solid var(--border)", borderRadius: "6px", padding: "8px", marginBottom: "6px", cursor: "pointer" },
                onClick: () => openDrawer(r),
              },
              [
                el("span", { class: "meta-badge", style: { flexShrink: "0" } }, `#${idx + 1}`),
                r.image ? el("img", { src: r.image, alt: r.name, style: { width: "64px", height: "34px", objectFit: "contain" } }) : null,
                el("div", { style: { flex: "1", minWidth: "0" } }, [
                  el("div", { style: { fontWeight: "700", fontSize: "12px", color: "var(--brand)" } }, r.name),
                  el("div", { style: { fontSize: "11px", color: "var(--ink-muted)" } }, `Shape: ${r.shape} · Face Fit ${Math.round((r.face_fit_score || 0) * 100)}% · ₹${Math.round(r.price || 0).toLocaleString("en-IN")}`),
                ]),
              ]
            )
          );
        });
        cols.appendChild(col);
      });
      panel.appendChild(cols);
    } catch (err) {
      showError(err.message);
    }
  }

  function renderParsedChips(parsed) {
    const box = $("parsed-chips-container");
    const panel = $("filters-panel");
    clear(box);
    if (!parsed) {
      if (panel) panel.classList.add("hidden");
      return;
    }
    const groups = [
      ["Must", "must", parsed.must || []],
      ["Prefer", "prefer", parsed.prefer || []],
      ["Avoid", "avoid", parsed.avoid || []],
    ];
    let any = false;
    groups.forEach(([title, cls, items]) => {
      if (!items.length) return;
      any = true;
      const row = el("div", { class: "chips" });
      items.forEach((c) => {
        row.appendChild(
          el("span", { class: `chip ${cls}` }, [
            rupees(c.label),
            el(
              "button",
              {
                type: "button",
                title: "Remove filter",
                onClick: () => {
                  if (!state.drop.includes(c.id)) state.drop.push(c.id);
                  runSearch();
                },
              },
              "×"
            ),
          ])
        );
      });
      box.appendChild(el("div", { class: "chip-group" }, [el("div", { class: "chip-group-label" }, title), row]));
    });
    if (panel) panel.classList.toggle("hidden", !any && !state.drop.length);
    if (state.drop.length) {
      box.appendChild(
        el(
          "button",
          {
            type: "button",
            class: "btn-ghost",
            style: { fontSize: "11px", marginTop: "6px" },
            onClick: () => {
              state.drop = [];
              runSearch();
            },
          },
          `Reset (${state.drop.length})`
        )
      );
    }
  }

  function formatRouteStage(step) {
    const name = String(step.name || "").toLowerCase();
    const model = String(step.model || "").toLowerCase();
    if (name === "campaign_router") return "Campaign Router";
    if (name === "intent_parser") return "Intent Parser";
    if (name === "semantic_planner") {
      if (model.includes("cache")) return "Tier-0 Semantic Cache";
      if (model.includes("nova-micro")) return "Nova Micro (Tier-1 SLM)";
      if (model.includes("vllm")) return "VPC vLLM (Tier-1 SLM)";
      return "Global SLM (Tier-1)";
    }
    if (name === "photo_vision") return "4-Zone Vision (Tier-2)";
    if (name === "load_shopper") return "Context Graph";
    if (name === "guard") return step.verdict && String(step.verdict).includes("block") ? "Pre-Commit Guard (Blocked)" : "Pre-Commit Guard";
    if (name === "domain_check") return "Domain Guard";
    if (name === "intelligibility_check") return "Intelligibility Guard";
    if (name === "rx_conflict_check") return "Optical Rx Guard";
    if (name === "graph_search+verify_results") return "Hybrid Index + Verifier";
    if (name === "constraint_relaxer") return "Minimal Relaxer";
    if (name === "remember") return "Memory Graph";
    return titleCase(name);
  }

  function renderExecutionRouteStrip(resp) {
    const strip = $("execution-route-strip");
    if (!strip) return;
    clear(strip);
    if (!resp || !resp.run_id) {
      strip.classList.add("hidden");
      return;
    }

    const status = String(resp.status || "results");
    const tier = String(resp.routing_tier || "tier_0_zero_llm");
    let badgeCls = "tier0";
    let badgeText = resp.routing_tier_label || "Tier-0 · Fast Path";
    if (status === "blocked") {
      badgeCls = "blocked";
      badgeText = "Pre-Commit Guard Blocked";
    } else if (status === "ask") {
      badgeCls = "warn";
      badgeText = resp.conflict ? `Clarify · ${resp.conflict}` : "Honest Refusal · 0 Invented";
    } else if (tier === "tier_2_vision_llm") {
      badgeCls = "tier2";
      badgeText = "Tier-2 · RAM Vision VLM";
    } else if (tier === "tier_1_small_llm") {
      badgeCls = "tier1";
      badgeText = "Tier-1 · Global SLM";
    } else if (resp.campaign) {
      badgeCls = "tier0";
      badgeText = "Tier-0 · Dynamic Campaign";
    } else if (resp.relax && resp.relax.options && resp.relax.options.length) {
      badgeCls = "warn";
      badgeText = "Tier-0 · Zero-Match Relax";
    }

    const steps = Array.isArray(resp.route_steps) ? resp.route_steps : [];
    const pathNodes = [];
    steps.forEach((s, i) => {
      if (i > 0) pathNodes.push(el("span", { class: "exec-arrow", "aria-hidden": "true" }, "→"));
      pathNodes.push(
        el(
          "span",
          {
            class: "exec-stage" + (String(s.verdict || "").includes("block") ? " is-blocked" : ""),
            title: `${s.name} · ${s.model || "deterministic"} · ${s.time_ms ?? 0} ms${s.note ? " — " + s.note : ""}`,
          },
          formatRouteStage(s)
        )
      );
    });

    const costVal = Number(resp.cost_inr || 0);
    const costLabel = costVal > 0 ? `₹${costVal.toFixed(4)}` : "₹0.00";

    strip.appendChild(
      el("div", { class: "exec-route-left" }, [
        el("span", { class: `exec-badge ${badgeCls}` }, badgeText),
        pathNodes.length ? el("span", { class: "exec-path" }, pathNodes) : null,
      ])
    );
    strip.appendChild(
      el("div", { class: "exec-route-right" }, [
        el("span", { class: "exec-stat" }, `${resp.time_ms ?? 0} ms`),
        el("span", { class: "exec-stat" }, costLabel),
        el(
          "a",
          {
            href: `/trace.html?run=${encodeURIComponent(resp.run_id)}`,
            class: "exec-trace-link",
            title: `Inspect step-by-step trace ${resp.run_id}`,
          },
          "Inspect Trace →"
        ),
      ])
    );
    strip.classList.remove("hidden");
  }

  function renderResultHeader(resp) {
    const hdr = $("result-header");
    const meta = $("result-meta");
    clear(meta);
    hdr.classList.remove("hidden");

    const count = (resp.results || []).length;
    meta.appendChild(el("strong", { style: { color: "var(--brand)" } }, `${count} frame${count === 1 ? "" : "s"}`));
    meta.appendChild(el("span", { class: "meta-badge ok" }, "Verified"));
    meta.appendChild(el("span", { class: "meta-badge" }, `${resp.time_ms ?? 0} ms`));
    if (resp.routing_tier_label) {
      meta.appendChild(el("span", { class: "meta-badge", title: "Tiered Latency & Cost Routing" }, resp.routing_tier_label));
    }
    if (resp.prompt_tokens !== undefined && resp.raw_catalog_tokens) {
      meta.appendChild(
        el("span", { class: "meta-badge", title: `Context Graph: ${resp.prompt_tokens} tokens vs ${resp.raw_catalog_tokens} raw catalog tokens` }, `${resp.prompt_tokens} tok`)
      );
    }
    if (resp.run_id) {
      meta.appendChild(el("a", { href: `/trace.html?run=${encodeURIComponent(resp.run_id)}`, style: { fontWeight: "700" } }, "Trace →"));
    }
    meta.appendChild(
      el(
        "button",
        {
          type: "button",
          class: "btn-ghost",
          style: { fontSize: "11px", padding: "3px 8px" },
          onClick: async (e) => {
            const cmd = `curl -s -X POST ${location.origin}/api/v1/search -H "Content-Type: application/json" -d '${JSON.stringify({ query: state.query, customer_id: state.customerId || null })}'`;
            try {
              await navigator.clipboard.writeText(cmd);
              e.target.textContent = "Copied!";
              setTimeout(() => (e.target.textContent = "curl"), 1500);
            } catch {
              prompt("Copy API curl:", cmd);
            }
          },
        },
        "curl"
      )
    );
  }

  function renderStateAndRelax(resp) {
    const sb = $("state-banner");
    const rb = $("relax-banner");
    clear(sb);
    clear(rb);
    sb.className = "hidden";
    rb.classList.add("hidden");

    if (resp.campaign) {
      const c = resp.campaign;
      sb.className = "banner";
      sb.style.borderLeft = "4px solid var(--brand)";
      sb.appendChild(
        el("div", { style: { display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" } }, [
          el("div", {}, [
            el("span", { class: "meta-badge ok", style: { marginBottom: "4px", display: "inline-block" } }, c.badge || "Live Campaign · 0 ms Zero-LLM"),
            el("h3", { style: { margin: "2px 0" } }, c.title),
            el("p", { style: { margin: "0", fontSize: "13px", color: "var(--ink-muted)" } }, c.subtitle || ""),
          ]),
          c.redirect_url
            ? el("a", { href: c.redirect_url, target: "_blank", rel: "noopener noreferrer", class: "btn-primary", style: { textDecoration: "none", whiteSpace: "nowrap" } }, c.cta_label || "Open Campaign Page →")
            : null,
        ])
      );
    }

    if (resp.status === "blocked") {
      sb.className = "banner danger";
      const g = resp.guard || {};
      sb.appendChild(el("h3", {}, dual("We can't do that from search", `Blocked by Two-Layer Pre-Commit Guard (Tier ${g.tier ?? 3})`)));
      sb.appendChild(el("p", { style: { margin: "0 0 8px" } }, dual("That request needs a staff member to approve it, so nothing was changed. It has been sent to the store team to review.", g.reason || "Requested action violates safety policy.")));
      const infoRow = el("div", { class: "mono", style: { display: "flex", gap: "10px", flexWrap: "wrap", alignItems: "center" } }, [
        el("span", { class: "only-proof" }, `Action: ${g.action || "restricted"}`),
        g.codes && g.codes.length ? el("span", { class: "only-proof" }, `Codes: ${g.codes.join(", ")}`) : null,
        g.queue_id ? el("span", { class: "only-proof" }, `Staff Queue ID: ${g.queue_id}`) : null,
        el("a", { href: "/staff.html", class: "btn-secondary", style: { fontSize: "12px", textDecoration: "none" } }, dual("See the staff review queue", "Open Staff Review Queue →")),
      ]);
      sb.appendChild(infoRow);
      return;
    }

    if (resp.status === "ask") {
      sb.className = "banner warn";
      sb.appendChild(el("h3", {}, dual("One detail needed before we fit lenses", `Clarification Needed — ${resp.conflict || "Conflicting Input"}`)));
      sb.appendChild(el("p", { style: { margin: "0" } }, resp.question || "Please clarify your prescription or constraint before we filter."));
      return;
    }

    if (resp.relax && resp.relax.options && resp.relax.options.length) {
      rb.classList.remove("hidden");
      rb.appendChild(el("h3", {}, dual("No frame has all of that together", "Zero Silent Substitutions — Choose 1 Relaxation")));
      rb.appendChild(el("p", { style: { margin: "0" } }, dual("We won't swap anything without asking. Pick the one thing that matters most:", resp.relax.reason)));
      const actions = el("div", { class: "relax-actions" });
      resp.relax.options.forEach((opt) => {
        actions.appendChild(
          el(
            "button",
            {
              type: "button",
              class: "btn-secondary",
              onClick: () => runSearch({ relax: opt.id }),
            },
            dual(`${String(opt.label).replace(/\s*\(relax conflicting filters\)/i, "")} · ${opt.gain} frames`, `${opt.label} (+${opt.gain} matches)`)
          )
        );
      });
      rb.appendChild(actions);
    }
  }

  function sortItems(items) {
    const mode = $("sort-select").value;
    const copy = [...items];
    if (mode === "price_asc") copy.sort((a, b) => (a.price || 0) - (b.price || 0));
    else if (mode === "price_desc") copy.sort((a, b) => (b.price || 0) - (a.price || 0));
    else if (mode === "transparency") copy.sort((a, b) => (b.attrs?.front_transparency ?? b.attrs?.transparency ?? 0) - (a.attrs?.front_transparency ?? a.attrs?.transparency ?? 0));
    return copy;
  }

  function makeShapeBar(shapeMix) {
    const ramp = ["#111111", "#6f6f6f", "#a9a9a9", "#cfcfcf", "#e2e2e2"];
    const entries = Object.entries(shapeMix || {})
      .filter(([, v]) => v > 0.04)
      .sort((a, b) => b[1] - a[1]);
    const bar = el("div", { class: "shape-bar" });
    entries.forEach(([k, v], i) => {
      bar.appendChild(
        el("div", {
          style: { width: `${Math.round(v * 100)}%`, background: ramp[Math.min(i, ramp.length - 1)] },
          title: `${k}: ${Math.round(v * 100)}%`,
        })
      );
    });
    const legend = entries
      .slice(0, 3)
      .map(([k, v]) => `${k.replace("_", "-")} ${Math.round(v * 100)}%`)
      .join(" · ");
    return el("div", {}, [bar, el("div", { class: "shape-bar-legend" }, legend || "shape blend")]);
  }

  function renderResultsGrid(rawItems) {
    const grid = $("results-grid");
    clear(grid);
    const items = sortItems(rawItems);
    if (!items.length) {
      if (state.lastResponse && state.lastResponse.status === "results" && !(state.lastResponse.relax && state.lastResponse.relax.options?.length)) {
        grid.appendChild(
          el("div", { class: "panel", style: { gridColumn: "1 / -1" } }, "No catalog frames satisfied every must-have constraint honestly. Try removing a chip on the left.")
        );
      }
      return;
    }

    items.forEach((item, idx) => {
      const stage = el("div", { class: "img-stage" });
      function attachFallback(imgNode) {
        let triedSide = false;
        imgNode.addEventListener("error", () => {
          if (!triedSide && item.side_image && imgNode.src !== item.side_image) {
            triedSide = true;
            imgNode.src = item.side_image;
            return;
          }
          imgNode.style.display = "none";
          if (!stage.querySelector(".svg-fallback")) {
            const c = item.tint || "#0c1a3a";
            const svgWrap = el("div", { class: "svg-fallback", style: { fontFamily: "var(--font-mono)", fontSize: "11px", color: "var(--brand)", textAlign: "center" } }, [
              el("div", { style: { width: "130px", height: "44px", border: `4px solid ${c}`, borderRadius: item.shape === "Round" ? "99px" : "10px", margin: "0 auto 6px", opacity: String(Math.max(0.35, 1 - (item.attrs?.front_transparency || 0) * 0.55)) } }),
              `${item.shape || "Frame"} · ${item.attrs?.colour_nuance || ""}`,
            ]);
            stage.appendChild(svgWrap);
          }
        });
      }
      let fImg = null;
      if (item.image) {
        fImg = el("img", { src: item.image, alt: item.name, class: "front" + (item.side_image ? " has-side" : ""), loading: idx < 8 ? "eager" : "lazy", decoding: "async" });
        attachFallback(fImg);
        stage.appendChild(fImg);
      }
      if (item.side_image) {
        const sImg = el("img", { src: item.side_image, alt: `${item.name} side view`, class: "side", loading: "lazy", decoding: "async" });
        stage.appendChild(sImg);
        const toggleBtn = el(
          "button",
          {
            type: "button",
            class: "btn-ghost side-toggle-btn",
            "aria-pressed": "false",
            onClick: (ev) => {
              ev.stopPropagation();
              const showingSide = stage.classList.toggle("show-side");
              stage.classList.add("side-locked");
              toggleBtn.textContent = showingSide ? "Front ⇄" : "Side ⇄";
              toggleBtn.setAttribute("aria-pressed", String(showingSide));
            },
          },
          "Side ⇄"
        );
        sImg.addEventListener("error", () => {
          sImg.style.display = "none";
          if (fImg) fImg.classList.remove("has-side");
          stage.classList.remove("show-side", "side-locked");
          toggleBtn.remove();
        });
        stage.addEventListener("mouseleave", () => {
          if (!stage.classList.contains("show-side")) {
            stage.classList.remove("side-locked");
          }
        });
        stage.appendChild(toggleBtn);
      }
      stage.appendChild(
        el("div", { class: "card-badges" }, [
          idx === 0 ? el("span", { class: "badge-chip badge-best" }, "Best Match") : el("span"),
          item.needs_store_check
            ? el("span", { class: "badge-chip badge-store" }, "Store Check (Missing mm)")
            : el("span", { class: "badge-chip badge-verified" }, `Verified ${Math.round((item.agreement || 0) * 100)}%`),
        ])
      );

      const attrs = item.attrs || {};
      const frontT = attrs.front_transparency ?? attrs.transparency ?? 0;
      const pastel = attrs.pastel ?? 0;
      const tags = el("div", { class: "tag-row" }, [
        frontT >= 0.4 ? el("span", { class: "mini-tag accent" }, `Clear ${Math.round(frontT * 100)}%`) : null,
        pastel >= 0.45 ? el("span", { class: "mini-tag accent" }, `Pastel ${Math.round(pastel * 100)}%`) : null,
        attrs.bridge_feel && attrs.bridge_feel !== "unsure" ? el("span", { class: "mini-tag" }, attrs.bridge_feel.replace("_", " ")) : null,
      ]);
      const specLine = buildCardSpecLine(item);

      const card = el(
        "article",
        {
          class: "product-card",
          tabindex: "0",
          onClick: () => openDrawer(item),
          onKeydown: (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              openDrawer(item);
            }
          },
        },
        [
          stage,
          el("div", { class: "card-body" }, [
            el("div", { class: "card-title-row" }, [
              el("span", { class: "swatch", style: { background: item.tint || "#94a3b8" } }),
              el("div", { class: "card-name", title: item.name }, [
                el("span", { class: "name-short" }, shortName(item)),
                el("span", { class: "name-sub" }, nameDetail(item)),
                el("span", { class: "name-full" }, item.name),
              ]),
            ]),
            specLine ? el("div", { class: "card-specs", title: specLine }, specLine) : null,
            tags,
            makeShapeBar(attrs.shape_mix),
            el("div", { class: "card-footer" }, [
              el("span", { class: "price" }, `₹${Math.round(item.price || 0).toLocaleString("en-IN")}`),
              el("span", { class: "fit-score" }, `${Math.round((item.face_fit_score || 0) * 100)}% fit`),
            ]),
          ]),
        ]
      );
      grid.appendChild(card);
    });
  }

  function dual(shopText, proofText) {
    return [el("span", { class: "only-shop" }, shopText), el("span", { class: "only-proof" }, proofText)];
  }
  function friendlyNode(node) {
    const n = String(node || "");
    if (/^FaceShape/i.test(n)) return "Suits your face shape";
    if (/^SizeBand/i.test(n)) return "Size";
    if (/^Rx/i.test(n)) return "Lens power";
    if (/^DualReader/i.test(n)) return "Checked against the photos";
    if (/^Budget|^Price/i.test(n)) return "Price";
    return n;
  }

  function makeMeter(label, val) {
    const pct = Math.max(0, Math.min(100, Math.round((val || 0) * 100)));
    return el("div", { class: "meter-row" }, [
      el("span", { style: { fontWeight: "600" } }, label),
      el("div", { class: "meter-track" }, [el("div", { class: "meter-fill", style: { width: `${pct}%` } })]),
      el("span", { class: "mono", style: { textAlign: "right" } }, `${pct}%`),
    ]);
  }

  function openDrawer(rawItem) {
    const cached = rawItem && rawItem.id ? state.catalogCache[rawItem.id] : null;
    const item = cached ? { ...cached, ...rawItem, image: rawItem.image || cached.image, side_image: rawItem.side_image || cached.side_image, attrs: rawItem.attrs || cached.attrs, reason: rawItem.reason || cached.reason } : rawItem;
    state.activeItem = item;
    state.lastIdemKey = `cart-${state.lastRunId || "run"}-${item.id}-${Date.now()}`;
    const brandBox = $("drawer-brand");
    clear(brandBox);
    dual(shortName(item), `${item.brand || "Lenskart"} · ${item.id}`).forEach((n) => brandBox.appendChild(n));
    let priceBox = $("drawer-price");
    if (!priceBox) {
      priceBox = el("div", { id: "drawer-price" });
      $("drawer-title").after(priceBox);
    }
    clear(priceBox);
    if (item.price !== undefined && item.price !== null) {
      priceBox.appendChild(el("span", { class: "drawer-price-amount" }, `₹${Number(item.price).toLocaleString("en-IN")}`));
    }
    $("drawer-title").textContent = item.name;
    const fallbackReason = [
      item.shape ? titleCase(item.shape) : "",
      item.color ? titleCase(item.color) : "",
      item.frame_type ? titleCase(item.frame_type) : "",
      item.size ? `Size ${item.size}` : "",
      item.face_fit_score ? `${Math.round(item.face_fit_score * 100)}% facial fit` : "",
    ]
      .filter(Boolean)
      .join(" · ");
    $("drawer-reason").textContent = item.reason || fallbackReason;
    $("drawer-action-status").textContent = "";

    const refineInput = $("drawer-refine-input");
    const refineResults = $("drawer-refine-results");
    if (refineInput) refineInput.value = "";
    if (refineResults) {
      clear(refineResults);
      refineResults.classList.add("hidden");
    }

    const photos = $("drawer-photos");
    clear(photos);
    if (item.image) {
      photos.appendChild(
        el("div", { style: { border: "1px solid var(--border)", borderRadius: "8px", padding: "8px", textAlign: "center", background: "#fff" } }, [
          el("img", { src: item.image, alt: "Front view", style: { maxWidth: "100%", maxHeight: "110px", objectFit: "contain" } }),
          el("div", { class: "mono", style: { fontSize: "10px", color: "var(--ink-subtle)" } }, "Front"),
        ])
      );
    }
    if (item.side_image) {
      photos.appendChild(
        el("div", { style: { border: "1px solid var(--border)", borderRadius: "8px", padding: "8px", textAlign: "center", background: "#fff" } }, [
          el("img", { src: item.side_image, alt: "Side view", style: { maxWidth: "100%", maxHeight: "110px", objectFit: "contain" } }),
          el("div", { class: "mono", style: { fontSize: "10px", color: "var(--ink-subtle)" } }, dual("Side", "Side View (Transparency Check)")),
        ])
      );
    }
    photos.classList.toggle("hidden", !item.image && !item.side_image);

    const visualSection = $("drawer-visual-section");
    const meters = $("drawer-meters");
    clear(meters);
    const sm = $("drawer-shape-mix");
    clear(sm);
    if (item.attrs) {
      if (visualSection) visualSection.classList.remove("hidden");
      const a = item.attrs;
      meters.appendChild(makeMeter(dual("See-through front", "Front Transparency"), a.front_transparency ?? a.transparency ?? 0));
      meters.appendChild(makeMeter(dual("See-through arms", "Temple Transparency"), a.temple_transparency ?? 0));
      meters.appendChild(makeMeter(dual("Pastel colour", "Pastel Index (LAB)"), a.pastel ?? 0));
      meters.appendChild(makeMeter(dual("Photo checks agree", "Dual-Reader Agree"), item.agreement ?? 0));
      meters.appendChild(
        el("div", { class: "mono", style: { fontSize: "11.5px", color: "var(--ink-muted)", marginTop: "6px" } },
          dual(
            `Bridge: ${titleCase(String(a.bridge_feel || "not sure").replace(/_/g, " "))} · Colour: ${titleCase(String(a.colour_nuance || "—").replace(/_/g, " "))}`,
            `Bridge: ${a.bridge_feel || "unsure"} · Colour: ${a.colour_nuance || "—"} · Contour conf: ${Math.round((a.contour_confidence ?? 0.8) * 100)}%`
          )
        )
      );
      sm.appendChild(makeShapeBar(a.shape_mix));
    } else if (visualSection) {
      visualSection.classList.add("hidden");
    }

    const checks = $("drawer-checks");
    clear(checks);
    (item.checks || []).forEach((c) => {
      const cls = c.passed === true ? "pass" : c.passed === "review" ? "review" : "fail";
      const badge = c.passed === true ? "PASS" : c.passed === "review" ? "STORE CHECK" : "FAIL";
      checks.appendChild(el("div", { class: `check-item ${cls}` }, [el("span", {}, rupees(c.label)), el("strong", {}, dual(c.passed === true ? "✓ Yes" : c.passed === "review" ? "Check in store" : "No", badge))]));
    });

    const graph = $("drawer-graph");
    clear(graph);
    (item.why || []).forEach((w) => {
      graph.appendChild(el("div", { class: "graph-step" }, [el("strong", {}, dual(friendlyNode(w.node), w.node)), w.detail]));
    });

    $("drawer-backdrop").classList.add("open");
    $("drawer-backdrop").setAttribute("aria-hidden", "false");
    $("drawer-close").focus();
  }

  async function runAnchorRefine(deltaQuery) {
    const q = String(deltaQuery || "").trim();
    if (!state.activeItem || !q) return;
    const out = $("drawer-refine-results");
    if (!out) return;
    clear(out);
    out.classList.remove("hidden");
    out.appendChild(el("div", { class: "refine-status" }, `Refining "${q}" from this frame…`));

    try {
      const res = await fetch("/api/v1/refine-from-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          anchor_product_id: state.activeItem.id,
          delta_query: q,
          customer_id: state.customerId || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error((data && (data.detail || data.message)) || `HTTP ${res.status}`);
      }
      clear(out);

      const hits = data.results || [];
      const exactCount = data.exact_match_count ?? hits.length;
      const concessions = data.concessions || [];

      const summaryParts = [];
      if (exactCount > 0) summaryParts.push(`${exactCount} verified match${exactCount === 1 ? "" : "es"}`);
      else if (concessions.length) summaryParts.push("0 exact locked matches");
      else summaryParts.push("No matching alternatives");
      if (data.same_mold_variants_count > 0) {
        summaryParts.push(`${data.same_mold_variants_count} same-mold variant${data.same_mold_variants_count === 1 ? "" : "s"}`);
      }
      out.appendChild(el("div", { class: "refine-summary" }, summaryParts.join(" · ")));

      if (exactCount === 0 && concessions.length > 0) {
        const c0 = concessions[0];
        out.appendChild(
          el("div", { class: "refine-tradeoff" }, [
            el("strong", {}, "Single-concession tradeoff: "),
            `${c0.tradeoff} (${c0.match_count} match${c0.match_count === 1 ? "" : "es"})`,
          ])
        );
      }

      if (!hits.length) {
        out.appendChild(el("div", { class: "refine-empty" }, "No verified alternatives satisfied this refinement. Try a broader adjustment."));
        return;
      }

      const list = el("div", { class: "refine-list" });
      hits.slice(0, 6).forEach((r) => {
        const cached = state.catalogCache[r.id];
        const thumbSrc = r.image || (cached && cached.image) || "";
        const subMeta = [
          r.shape ? titleCase(r.shape) : "",
          r.color ? titleCase(r.color) : "",
          r.frame_type ? titleCase(r.frame_type) : "",
          r.face_fit_score !== undefined ? `${Math.round((r.face_fit_score || 0) * 100)}% fit` : "",
        ]
          .filter(Boolean)
          .join(" · ");
        list.appendChild(
          el(
            "button",
            {
              type: "button",
              class: "refine-item",
              onClick: () => openDrawer(r),
            },
            [
              thumbSrc ? el("img", { src: thumbSrc, alt: r.name, class: "refine-thumb" }) : null,
              el("div", { class: "refine-item-info" }, [
                el("div", { class: "refine-item-head" }, [
                  el("span", { class: "refine-item-title" }, shortName(r)),
                  r.is_same_mold_variant ? el("span", { class: "refine-mold-badge" }, "Same Mold") : null,
                ]),
                el("div", { class: "refine-item-sub" }, subMeta || r.name),
              ]),
              el("div", { class: "refine-item-price" }, `₹${Math.round(r.price || 0).toLocaleString("en-IN")}`),
            ]
          )
        );
      });
      out.appendChild(list);
    } catch (err) {
      clear(out);
      out.appendChild(el("div", { class: "refine-empty" }, `Refinement failed: ${err.message}`));
    }
  }

  function closeDrawer() {
    $("drawer-backdrop").classList.remove("open");
    $("drawer-backdrop").setAttribute("aria-hidden", "true");
  }

  async function doGuardedCart(reuseSameKey) {
    if (!state.activeItem || !state.lastRunId) return;
    const key = reuseSameKey && state.lastIdemKey ? state.lastIdemKey : `cart-${state.lastRunId}-${state.activeItem.id}-${Date.now()}`;
    state.lastIdemKey = key;
    try {
      const res = await PrismAPI.addToCart(state.lastRunId, state.activeItem.id, key, state.cartRevision);
      if (res.cart_count !== undefined) {
        state.cartCount = res.cart_count;
        $("cart-count").textContent = String(state.cartCount);
      }
      if (res.revision !== undefined) state.cartRevision = res.revision;
      const rawStatus = `Status: ${res.status.toUpperCase()} | Idempotent Replay: ${res.idempotent_replay ? "YES (0 extra mutations)" : "NO (new write)"} | Rev: ${res.revision ?? state.cartRevision} | ${res.reason || ""}`;
      const plainStatus =
        res.status === "blocked" ? `Not saved. ${res.reason || "This action needs a person to approve it."}`
        : res.idempotent_replay ? "Already saved. Nothing was added twice."
        : res.status === "review" ? "Saved. Have the size checked in store before you order."
        : "Saved. It passed the safety check first.";
      const statusBox = $("drawer-action-status");
      clear(statusBox);
      statusBox.appendChild(el("span", { class: "only-shop" }, plainStatus));
      statusBox.appendChild(el("span", { class: "only-proof" }, rawStatus));
    } catch (err) {
      const statusBox = $("drawer-action-status");
      clear(statusBox);
      statusBox.appendChild(el("span", { class: "only-shop" }, "Could not save this frame. Please try again."));
      statusBox.appendChild(el("span", { class: "only-proof" }, `Guard/Write Error: ${err.message}`));
    }
  }

  function updateLookDot(geom, clr) {
    const g = Math.max(0, Math.min(1, geom));
    const c = Math.max(0, Math.min(1, clr));
    state.look = { geometric: g, clear: c };
    $("look-dot").style.left = `${Math.round(g * 100)}%`;
    $("look-dot").style.top = `${Math.round((1 - c) * 100)}%`;
    $("look-pad-readout").textContent = `Geometric: ${Math.round(g * 100)}% · Clear: ${Math.round(c * 100)}%`;
  }

  // Event wiring
  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    state.drop = [];
    runSearch();
  });

  function handleShortcutClick(e) {
    const btn = e.target.closest(".shortcut-btn");
    if (!btn) return;
    state.drop = [];
    if (btn.dataset.photoSample === "1") {
      runPhotoSearch(null, "SAMPLE_FIRST");
    } else if (btn.dataset.compareFaces === "1") {
      runCompareFaces(btn.dataset.q);
    } else {
      runSearch({ query: btn.dataset.q });
    }
  }
  $("shortcut-bar").addEventListener("click", handleShortcutClick);
  const stressBar = $("stress-shortcut-bar");
  if (stressBar) stressBar.addEventListener("click", handleShortcutClick);
  const moreVisualBar = $("more-visual-bar");
  if (moreVisualBar) moreVisualBar.addEventListener("click", handleShortcutClick);

  // Live Camera Modal (strictly in-memory RAM capture, zero disk persistence)
  let camStream = null;
  async function openCameraModal() {
    const modal = $("camera-modal");
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      $("camera-video").srcObject = camStream;
    } catch {
      // Camera permission denied or unavailable — sample fallback button stays clickable
    }
  }
  function closeCameraModal() {
    const modal = $("camera-modal");
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    if (camStream) {
      camStream.getTracks().forEach((t) => t.stop());
      camStream = null;
    }
  }
  $("camera-btn").addEventListener("click", openCameraModal);
  $("camera-close-btn").addEventListener("click", closeCameraModal);
  $("camera-sample-btn").addEventListener("click", () => {
    closeCameraModal();
    runPhotoSearch(null, "SAMPLE_FIRST");
  });
  $("camera-snap-btn").addEventListener("click", () => {
    const vid = $("camera-video");
    if (!vid.videoWidth) {
      closeCameraModal();
      runPhotoSearch(null, "SAMPLE_FIRST");
      return;
    }
    const c = document.createElement("canvas");
    c.width = vid.videoWidth;
    c.height = vid.videoHeight;
    c.getContext("2d").drawImage(vid, 0, 0);
    c.toBlob(
      (blob) => {
        closeCameraModal();
        if (blob) runPhotoSearch(new File([blob], "live_frame.jpg", { type: "image/jpeg" }));
      },
      "image/jpeg",
      0.88
    );
  });

  $("apply-customer-btn").addEventListener("click", () => {
    selectShopper($("customer-input").value.trim(), true);
  });

  $("sort-select").addEventListener("change", () => {
    if (state.lastResponse) renderResultsGrid(state.lastResponse.results || []);
  });

  $("photo-btn").addEventListener("click", () => $("photo-input").click());
  $("photo-input").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) runPhotoSearch(file);
    e.target.value = "";
  });

  const samplePhotoBtn = $("sample-photo-btn");
  if (samplePhotoBtn && !samplePhotoBtn.dataset.photoSample) {
    samplePhotoBtn.addEventListener("click", () => runPhotoSearch(null, "SAMPLE_FIRST"));
  }

  // Voice button feature detection
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec) {
    const vb = $("voice-btn");
    vb.classList.remove("hidden");
    vb.addEventListener("click", () => {
      const rec = new SpeechRec();
      rec.lang = "en-IN";
      vb.textContent = "Listening...";
      rec.onresult = (ev) => {
        const transcript = ev.results[0][0].transcript;
        vb.textContent = "Voice";
        state.drop = [];
        runSearch({ query: transcript });
      };
      rec.onerror = () => (vb.textContent = "Voice");
      rec.onend = () => (vb.textContent = "Voice");
      rec.start();
    });
  }

  // Look Pad interactions
  const pad = $("look-pad");
  let dragging = false;
  function setPadFromEvent(ev) {
    const rect = pad.getBoundingClientRect();
    const x = (ev.clientX - rect.left) / rect.width;
    const y = 1 - (ev.clientY - rect.top) / rect.height;
    updateLookDot(x, y);
  }
  pad.addEventListener("pointerdown", (e) => {
    dragging = true;
    pad.setPointerCapture(e.pointerId);
    setPadFromEvent(e);
  });
  pad.addEventListener("pointermove", (e) => {
    if (dragging) setPadFromEvent(e);
  });
  pad.addEventListener("pointerup", () => {
    if (!dragging) return;
    dragging = false;
    runSearch({ query: state.query || "eyeframes", useLook: true, lookOnly: true });
  });
  pad.addEventListener("keydown", (e) => {
    const step = 0.1;
    let { geometric, clear: clr } = state.look;
    if (e.key === "ArrowRight") geometric += step;
    else if (e.key === "ArrowLeft") geometric -= step;
    else if (e.key === "ArrowUp") clr += step;
    else if (e.key === "ArrowDown") clr -= step;
    else return;
    e.preventDefault();
    updateLookDot(geometric, clr);
    runSearch({ query: state.query || "eyeframes", useLook: true, lookOnly: true });
  });

  $("drawer-close").addEventListener("click", closeDrawer);
  $("drawer-backdrop").addEventListener("click", (e) => {
    if (e.target === $("drawer-backdrop")) closeDrawer();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDrawer();
  });

  $("drawer-cart-btn").addEventListener("click", () => doGuardedCart(false));
  $("drawer-retry-btn").addEventListener("click", () => doGuardedCart(true));
  $("drawer-reject-btn").addEventListener("click", () => {
    if (!state.activeItem) return;
    const pid = state.activeItem.id;
    closeDrawer();
    runSearch({ reject: pid });
  });

  const refinePills = $("drawer-refine-pills");
  if (refinePills) {
    refinePills.addEventListener("click", (e) => {
      const pill = e.target.closest(".refine-pill");
      if (!pill) return;
      const dq = pill.dataset.delta || pill.textContent.trim();
      const inp = $("drawer-refine-input");
      if (inp) inp.value = dq;
      runAnchorRefine(dq);
    });
  }
  const refineForm = $("drawer-refine-form");
  if (refineForm) {
    refineForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const inp = $("drawer-refine-input");
      if (inp && inp.value.trim()) runAnchorRefine(inp.value.trim());
    });
  }

  // Official Chrome WebMCP registration (feature-detected: document.modelContext ?? navigator.modelContext)
  (function registerOfficialWebMCP() {
    const mc = document.modelContext || navigator.modelContext;
    if (!mc || typeof mc.registerTool !== "function") return;
    const ac = new AbortController();
    try {
      mc.registerTool({
        name: "prismgraph_search_eyewear",
        description: "Search eyewear by visual metadata (front/temple transparency, pastel shades, bridge feel, hybrid shapes, vibes) mapped to 10-trait facial geometry.",
        inputSchema: {
          type: "object",
          properties: {
            query: { type: "string", description: "Plain language, Hinglish, Indic, or vibe eyewear look query" },
            customer_id: { type: "string", description: "Optional shopper customer_id for 10-trait facial fit" },
          },
          required: ["query"],
        },
        annotations: { readOnlyHint: true },
        signal: ac.signal,
        execute: async (input) => {
          if (input && input.customer_id) selectShopper(input.customer_id, false);
          await runSearch({ query: (input && input.query) || "" });
          return state.lastResponse;
        },
      });
      mc.registerTool({
        name: "prismgraph_compare_faces",
        description: "Run the exact same eyewear query across contrasting Square vs Round Medium facial profiles.",
        inputSchema: {
          type: "object",
          properties: {
            query: { type: "string", description: "Eyewear query to compare across face shapes" },
          },
          required: ["query"],
        },
        annotations: { readOnlyHint: true },
        signal: ac.signal,
        execute: async (input) => {
          const r = await fetch("/api/v1/compare-faces", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: (input && input.query) || "medium transparent frame" }),
          });
          return r.json();
        },
      });
      mc.registerTool({
        name: "prismgraph_compare_frames",
        description: "Compare 2 to 4 eyewear SKU IDs side-by-side across facial fit, visual metadata, dimensions, and price.",
        inputSchema: {
          type: "object",
          properties: {
            product_ids: { type: "array", items: { type: "string" }, minItems: 2, maxItems: 4 },
            customer_id: { type: "string" },
          },
          required: ["product_ids"],
        },
        annotations: { readOnlyHint: true },
        signal: ac.signal,
        execute: async (input) => {
          const r = await fetch("/api/v1/compare-frames", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              product_ids: (input && input.product_ids) || [],
              customer_id: (input && input.customer_id) || state.customerId,
            }),
          });
          return r.json();
        },
      });
      mc.registerTool({
        name: "prismgraph_guarded_cart_add",
        description: "Add a verified eyewear product to cart behind PrismGraph's two-layer pre-commit guard and idempotency key.",
        inputSchema: {
          type: "object",
          properties: {
            product_id: { type: "string" },
            idempotency_key: { type: "string" },
          },
          required: ["product_id", "idempotency_key"],
        },
        annotations: { readOnlyHint: false, idempotentHint: true },
        signal: ac.signal,
        execute: async (input) => {
          const runId = (state.lastResponse && state.lastResponse.run_id) || "webmcp-run";
          const r = await fetch(`/api/v1/search/${encodeURIComponent(runId)}/cart`, {
            method: "POST",
            headers: { "Content-Type": "application/json", "Idempotency-Key": String(input.idempotency_key) },
            body: JSON.stringify({ product_id: String(input.product_id), customer_id: state.customerId }),
          });
          return r.json();
        },
      });
      window.addEventListener("beforeunload", () => ac.abort());
    } catch {
      // Gracefully skip if browser restricts WebMCP context
    }
  })();

  // Rotating smart placeholders + 10-language playable voice sample pills
  (function initExamplesAndVoiceSamples() {
    const qInput = $("query-input");
    const placeholders = [
      "Try: black front frame with transparent temples",
      "Try: old money minimalist look for coding under 2500",
      "Try: translucent keyhole bridge round frame",
      "Try: keep top rim structured, soften the bottom rim",
      "Try: पारदर्शी हल्के गुलाबी फ्रेम, 2500 से कम (Hindi / 10 Indian languages)",
      "Try: transparent pastel frame between rectangle and square",
    ];
    let pIdx = 0;
    if (qInput) {
      setInterval(() => {
        if (document.activeElement !== qInput && !qInput.value) {
          pIdx = (pIdx + 1) % placeholders.length;
          qInput.placeholder = placeholders[pIdx];
        }
      }, 4200);
    }

    const bar = $("voice-samples-bar");
    if (!bar) return;
    let activeAudio = null;
    fetch("/api/v1/samples/queries")
      .then((r) => r.json())
      .then((data) => {
        const items = (data && data.multilingual_audio) || [];
        items.forEach((item) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "shortcut-btn" + (item.expected && item.expected.status !== "results" ? " stress" : "");
          btn.title = `${item.lang}: ${item.english || item.query}`;
          btn.textContent = `▶ ${item.lang}`;
          btn.addEventListener("click", () => {
            try {
              if (activeAudio) { activeAudio.pause(); activeAudio = null; }
              if (item.audio_url) {
                activeAudio = new Audio(item.audio_url);
                activeAudio.play().catch(() => {});
              }
            } catch {}
            if (qInput) qInput.value = item.query;
            runSearch({ query: item.query });
          });
          bar.appendChild(btn);
        });
      })
      .catch(() => {});
  })();

  loadShoppers();
  loadCoverage();
  setInterval(loadCoverage, 15000);
})();
