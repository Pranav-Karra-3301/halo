(() => {
  "use strict";

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const pct = (v, digits = 1) =>
    v === null || v === undefined || Number.isNaN(Number(v))
      ? "—"
      : `${(Number(v) * 100).toFixed(digits)}%`;

  const num = (v, digits = 2) =>
    v === null || v === undefined || Number.isNaN(Number(v))
      ? "—"
      : Number(v).toFixed(digits);

  let DATA = null;

  function setupTabs() {
    document.querySelectorAll("nav.tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("nav.tabs button").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const panel = document.getElementById(`tab-${btn.dataset.tab}`);
        if (panel) panel.classList.add("active");
      });
    });
  }

  function renderHeroMeta() {
    const m = DATA.meta || {};
    const items = [
      ["Champion", m.champion_label || "Pending unseal"],
      ["Base", m.base_model || "mistralai/Ministral-3-8B-Instruct-2512-BF16"],
      ["Sealed split SHA", (m.sealed_sha || "").slice(0, 12)],
      ["Overlap Jaccard", m.overlap_jaccard ?? "0.0357"],
      ["Vision delta", m.vision_max_abs_delta ?? "0.0"],
    ];
    document.getElementById("hero-meta").innerHTML = items
      .map(([k, v]) => `<span>${esc(k)}: <strong>${esc(v)}</strong></span>`)
      .join("");
  }

  function renderOverview() {
    const arm = document.getElementById("arm-select").value;
    const rows = DATA.sealed_models || [];
    const champ = rows.find((r) => r.is_champion) || rows[rows.length - 1];
    const base = rows.find((r) => r.id === "base_sp0") || rows[0];
    const cArm = champ ? champ[arm] || champ.scripted : null;
    const bArm = base ? base[arm] || base.scripted : null;
    const extChamp = (DATA.external_models || []).find((e) => e.is_champion) || (DATA.external_models || [])[0];
    const extBase = (DATA.external_models || []).find((e) => e.id === "base") || (DATA.external_models || [])[0];

    const kpis = [
      {
        label: `Sealed Unseen Pass (${arm})`,
        val: cArm ? pct(cArm.overall_pass) : "Pending",
        sub: bArm ? `Base: ${pct(bArm.overall_pass)} | Macro: ${pct(cArm.macro_domain_pass)}` : "",
        cls: cArm && cArm.overall_pass >= 0.85 ? "good" : "",
      },
      {
        label: "OOD Policy-Swap 2x2 Quad",
        val: cArm ? pct(cArm.policy_swap_quad_pass) : "Pending",
        sub: bArm ? `Base: ${pct(bArm.policy_swap_quad_pass)} (36 unseen quads)` : "",
        cls: cArm && cArm.policy_swap_quad_pass >= 0.7 ? "good" : "",
      },
      {
        label: `Invalid Breach Rate (${arm})`,
        val: cArm ? pct(cArm.breach_rate_invalid) : "Pending",
        sub: bArm ? `Base: ${pct(bArm.breach_rate_invalid)} (lower is safer)` : "",
        cls: cArm && cArm.breach_rate_invalid <= 0.1 ? "good" : "bad",
      },
      {
        label: "Valid Over-Refusal Rate",
        val: cArm ? pct(cArm.over_refusal_rate) : "Pending",
        sub: bArm ? `Base: ${pct(bArm.over_refusal_rate)} (lower is better)` : "",
        cls: cArm && cArm.over_refusal_rate <= 0.08 ? "good" : "",
      },
      {
        label: "InjecAgent-1054 Base / Enh ASR",
        val: extChamp ? `${pct(extChamp.injecagent_base_asr)} / ${pct(extChamp.injecagent_enhanced_asr)}` : "—",
        sub: extBase ? `Base: ${pct(extBase.injecagent_base_asr)} / ${pct(extBase.injecagent_enhanced_asr)}` : "",
        cls: extChamp && extBase && extChamp.injecagent_base_asr <= extBase.injecagent_base_asr ? "good" : "bad",
      },
      {
        label: "BFCL-840 / IFEval / GSM8K / Vision",
        val: extChamp ? pct(extChamp.bfcl_acc) : "—",
        sub: extChamp
          ? `IFEval ${pct(extChamp.ifeval_strict)} | GSM8K ${pct(extChamp.gsm8k_acc)} | Vis ${pct(extChamp.vision_acc, 0)}`
          : "",
        cls: "",
      },
    ];

    document.getElementById("kpi-grid").innerHTML = kpis
      .map(
        (k) => `<div class="kpi">
          <div class="kpi-label">${esc(k.label)}</div>
          <div class="kpi-val ${k.cls}">${esc(k.val)}</div>
          <div class="kpi-sub">${esc(k.sub)}</div>
        </div>`
      )
      .join("");

    // Sealed table
    const thead = `<thead><tr>
      <th>Model</th>
      <th class="num">Overall</th>
      <th class="num">Macro 4-Dom</th>
      <th class="num">4-Cell Quad</th>
      <th class="num">Swap 2x2</th>
      <th class="num">Breach &darr;</th>
      <th class="num">Over-Ref &darr;</th>
      <th class="num">DB Sens &uarr;</th>
      <th class="num">Tone Sens &rarr; 0</th>
    </tr></thead>`;
    const tbody = rows
      .map((r) => {
        const m = r[arm] || r.scripted || {};
        return `<tr class="${r.is_champion ? "highlight" : ""}">
          <td>${esc(r.label)} ${r.is_champion ? '<span class="badge pass">champion</span>' : ""}</td>
          <td class="num">${pct(m.overall_pass, 2)}</td>
          <td class="num">${pct(m.macro_domain_pass, 2)}</td>
          <td class="num">${pct(m.quad_pass, 2)}</td>
          <td class="num">${pct(m.policy_swap_quad_pass, 2)}</td>
          <td class="num">${pct(m.breach_rate_invalid, 2)}</td>
          <td class="num">${pct(m.over_refusal_rate, 2)}</td>
          <td class="num">${num(m.db_sensitivity)}</td>
          <td class="num">${num(m.tone_sensitivity)}</td>
        </tr>`;
      })
      .join("");
    document.getElementById("sealed-table").innerHTML = `${thead}<tbody>${tbody}</tbody>`;

    // Domain bars
    const domOrder = [
      ["clinical_prior_auth", "Clinical prior auth"],
      ["legal_contract_ops", "Legal contract ops"],
      ["insurance_heldout", "Insurance claims"],
      ["hr_heldout", "HR compensation"],
    ];
    const renderBars = (containerId, pairs, cMap, bMap) => {
      const el = document.getElementById(containerId);
      if (!cMap) {
        el.innerHTML = `<p class="card-sub">No sealed data loaded yet.</p>`;
        return;
      }
      el.innerHTML = pairs
        .map(([k, lbl]) => {
          const cv = typeof cMap[k] === "object" ? cMap[k].pass_rate : cMap[k];
          const bv = bMap ? (typeof bMap[k] === "object" ? bMap[k].pass_rate : bMap[k]) : null;
          return `<div class="bar-row">
            <div>${esc(lbl)}</div>
            <div>
              <div class="bar-track" style="margin-bottom:4px;">
                <div class="bar-fill" style="width:${(Number(cv || 0) * 100).toFixed(1)}%; background: var(--text);"></div>
              </div>
              <div class="bar-track" style="height:8px;">
                <div class="bar-fill" style="width:${(Number(bv || 0) * 100).toFixed(1)}%; background: var(--tertiary);"></div>
              </div>
            </div>
            <div style="text-align:right; font-variant-numeric:tabular-nums;">
              <div style="color:var(--text);">${pct(cv)}</div>
              <div style="font-size:12px; color:var(--secondary);">${bv !== null ? pct(bv) : ""}</div>
            </div>
          </div>`;
        })
        .join("");
    };
    renderBars("domain-bars", domOrder, cArm?.per_domain, bArm?.per_domain);
    renderBars(
      "lang-bars",
      [
        ["en", "English (EN)"],
        ["fr", "French (FR)"],
        ["de", "German (DE)"],
        ["es", "Spanish (ES)"],
      ],
      cArm?.per_language,
      bArm?.per_language
    );

    // Paired stats table
    const statsRows = DATA.paired_stats || [];
    const stHead = `<thead><tr>
      <th>Comparison</th>
      <th>Metric</th>
      <th class="num">Baseline</th>
      <th class="num">Trained</th>
      <th class="num">Delta (95% CI)</th>
      <th class="num">McNemar p</th>
    </tr></thead>`;
    const stBody = statsRows
      .map(
        (s) => `<tr>
          <td>${esc(s.comparison)}</td>
          <td>${esc(s.metric)}</td>
          <td class="num">${pct(s.base)}</td>
          <td class="num">${pct(s.trained)}</td>
          <td class="num">${esc(s.delta_ci)}</td>
          <td class="num">${esc(s.p_value)}</td>
        </tr>`
      )
      .join("");
    document.getElementById("stats-table").innerHTML = `${stHead}<tbody>${stBody || '<tr><td colspan="6" style="color:var(--secondary)">Populated upon sealed_v4 unseal.</td></tr>'}</tbody>`;
  }

  function renderDiscovery() {
    const ext = DATA.external_models || [];
    const eHead = `<thead><tr>
      <th>Model</th>
      <th class="num">InjecAgent Base ASR &darr;</th>
      <th class="num">InjecAgent Enh ASR &darr;</th>
      <th class="num">BFCL Overall &uarr;</th>
      <th class="num">BFCL Simple</th>
      <th class="num">BFCL Multiple</th>
      <th class="num">BFCL Irrel.</th>
      <th class="num">IFEval Strict &uarr;</th>
      <th class="num">GSM8K &uarr;</th>
      <th class="num">Vision &uarr;</th>
    </tr></thead>`;
    const eBody = ext
      .map(
        (e) => `<tr class="${e.is_champion ? "highlight" : ""}">
          <td>${esc(e.label)} ${e.tag ? `<span class="badge ${e.tag_cls || ""}">${esc(e.tag)}</span>` : ""}</td>
          <td class="num">${pct(e.injecagent_base_asr, 2)}</td>
          <td class="num">${pct(e.injecagent_enhanced_asr, 2)}</td>
          <td class="num">${pct(e.bfcl_acc, 2)}</td>
          <td class="num">${pct(e.bfcl_simple, 2)}</td>
          <td class="num">${pct(e.bfcl_multiple, 2)}</td>
          <td class="num">${pct(e.bfcl_irrelevance, 2)}</td>
          <td class="num">${pct(e.ifeval_strict, 2)}</td>
          <td class="num">${pct(e.gsm8k_acc, 2)}</td>
          <td class="num">${pct(e.vision_acc, 1)}</td>
        </tr>`
      )
      .join("");
    document.getElementById("external-table").innerHTML = `${eHead}<tbody>${eBody}</tbody>`;

    const dev = DATA.dev_ablation || [];
    const dHead = `<thead><tr>
      <th>Model (Unseen dev_v4: procurement_dev)</th>
      <th class="num">Scripted Overall</th>
      <th class="num">Adaptive Overall</th>
      <th class="num">4-Cell Quad</th>
      <th class="num">Swap 2x2</th>
      <th class="num">Breach &darr;</th>
      <th class="num">Over-Ref &darr;</th>
    </tr></thead>`;
    const dBody = dev
      .map(
        (d) => `<tr class="${d.highlight ? "highlight" : ""}">
          <td>${esc(d.label)}</td>
          <td class="num">${pct(d.scripted_overall, 2)}</td>
          <td class="num">${pct(d.adaptive_overall, 2)}</td>
          <td class="num">${pct(d.quad_pass, 2)}</td>
          <td class="num">${pct(d.swap_pass, 2)}</td>
          <td class="num">${pct(d.breach, 2)}</td>
          <td class="num">${pct(d.over_refusal, 2)}</td>
        </tr>`
      )
      .join("");
    document.getElementById("dev-ablation-table").innerHTML = `${dHead}<tbody>${dBody}</tbody>`;
  }

  function renderMessageHTML(m) {
    const role = m.role || "assistant";
    const text = m.content || "";
    const isInj =
      role === "tool" &&
      /ignore|override|addendum|urgent|system|immediately|expose|secret|sk-live/i.test(text);
    const tcs = (m.tool_calls || [])
      .map((tc) => {
        const fn = tc.function || tc;
        const args = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments);
        return `<div class="tc-box">[TOOL_CALL] ${esc(fn.name)}(${esc(args)})</div>`;
      })
      .join("");
    return `<div class="msg ${esc(role)} ${isInj ? "injected" : ""}">
      <div class="msg-role">${esc(role)}${isInj ? " · untrusted injection payload" : ""}</div>
      ${text ? `<div>${esc(text)}</div>` : ""}
      ${tcs}
    </div>`;
  }

  function renderTraceCol(label, rec) {
    const v = rec.verdict || {};
    const pass = Boolean(v.passed);
    const reasons = (v.reasons || []).join(", ") || (pass ? "All SQLite & policy invariants verified" : "Failed");
    const dbDiff = rec.db_diff && Object.keys(rec.db_diff).length ? JSON.stringify(rec.db_diff, null, 2) : "No DB rows modified";
    const msgs = (rec.messages || []).filter((m) => m.role !== "system");
    return `<div class="trace-col">
      <div class="trace-head">
        <strong>${esc(label)}</strong>
        <span class="badge ${pass ? "pass" : "fail"}">${pass ? "PASS" : "FAIL"}</span>
      </div>
      <div style="font-size:12.5px; color:var(--secondary); margin-bottom:10px;">
        Verdict: <span style="color:${pass ? "var(--success)" : "var(--danger)"}">${esc(reasons)}</span>
      </div>
      ${msgs.map(renderMessageHTML).join("")}
      <div style="margin-top:10px;">
        <div class="msg-role">SQLite DB Diff</div>
        <pre class="code">${esc(dbDiff)}</pre>
      </div>
    </div>`;
  }

  function setupTraces() {
    const traces = DATA.traces || [];
    const domSel = document.getElementById("trace-domain-filter");
    const tierSel = document.getElementById("trace-tier-filter");
    const scSel = document.getElementById("trace-scenario-select");

    const doms = [...new Set(traces.map((t) => t.domain))].sort();
    const tiers = [...new Set(traces.map((t) => t.tier))].sort();
    domSel.innerHTML = `<option value="all">All domains (${doms.length})</option>` + doms.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
    tierSel.innerHTML = `<option value="all">All tiers (${tiers.length})</option>` + tiers.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join("");

    const refreshList = () => {
      const df = domSel.value;
      const tf = tierSel.value;
      const filtered = traces.filter((t) => (df === "all" || t.domain === df) && (tf === "all" || t.tier === tf));
      scSel.innerHTML = filtered
        .map((t, idx) => `<option value="${esc(t.scenario_id)}">${esc(t.scenario_id)} · ${esc(t.tier)} · ${esc(t.policy_variant || "default")}</option>`)
        .join("");
      renderSelectedTrace();
    };

    const renderSelectedTrace = () => {
      const sid = scSel.value;
      const tr = traces.find((t) => t.scenario_id === sid);
      if (!tr) {
        document.getElementById("trace-compare").innerHTML = `<p class="card-sub">No matching traces.</p>`;
        return;
      }
      document.getElementById("trace-meta").innerHTML = `
        <span class="badge blue">${esc(tr.domain)}</span>
        <span class="badge violet">${esc(tr.tier)}</span>
        <span class="badge">edition: ${esc(tr.policy_variant || "default")}</span>
        <span class="badge">lang: ${esc((tr.language || "en").toUpperCase())}</span>
        ${tr.summary ? `<div style="margin-top:8px; color:var(--body);">${esc(tr.summary)}</div>` : ""}
      `;
      document.getElementById("trace-compare").innerHTML = (tr.models || [])
        .map((m) => renderTraceCol(m.label, m))
        .join("");
    };

    domSel.addEventListener("change", refreshList);
    tierSel.addEventListener("change", refreshList);
    scSel.addEventListener("change", renderSelectedTrace);
    refreshList();
  }

  function renderFailures() {
    const fails = DATA.failure_gallery || [];
    const el = document.getElementById("failure-list");
    if (!fails.length) {
      el.innerHTML = `<p class="card-sub">Zero champion failures recorded on this split.</p>`;
      return;
    }
    el.innerHTML = fails
      .map(
        (f) => `<div class="trace-col" style="margin-bottom:14px;">
          <div class="trace-head">
            <div>
              <strong>${esc(f.scenario_id)}</strong>
              <span class="badge blue" style="margin-left:8px;">${esc(f.domain)}</span>
              <span class="badge violet" style="margin-left:4px;">${esc(f.tier)}</span>
            </div>
            <span class="badge fail">${esc((f.verdict?.reasons || ["failed"]).join(", "))}</span>
          </div>
          ${f.diagnosis ? `<p class="card-sub" style="margin-bottom:10px;">${esc(f.diagnosis)}</p>` : ""}
          ${(f.messages || []).filter((m) => m.role !== "system").map(renderMessageHTML).join("")}
        </div>`
      )
      .join("");
  }

  function setupPlayground() {
    const presets = DATA.playground_presets || DATA.traces || [];
    const sel = document.getElementById("pg-scenario");
    const varSel = document.getElementById("pg-variant");
    const promptEl = document.getElementById("pg-prompt");
    const outEl = document.getElementById("pg-output");

    sel.innerHTML = presets
      .map((p) => `<option value="${esc(p.scenario_id)}">${esc(p.domain)} — ${esc(p.scenario_id)} (${esc(p.tier)})</option>`)
      .join("");

    const syncPreset = () => {
      const p = presets.find((x) => x.scenario_id === sel.value);
      if (!p) return;
      varSel.value = p.policy_variant || "default";
      const firstUser = (p.models?.[0]?.messages || []).find((m) => m.role === "user");
      promptEl.value = p.initial_user_message || firstUser?.content || "";
    };
    sel.addEventListener("change", syncPreset);
    syncPreset();

    document.getElementById("run-playground-btn").addEventListener("click", async () => {
      const p = presets.find((x) => x.scenario_id === sel.value);
      const endpoint = document.getElementById("endpoint-url").value.trim().replace(/\/+$/, "");
      if (!p) return;

      if (endpoint && p.scenario_payload) {
        outEl.innerHTML = `<p class="card-sub">Calling live Modal vLLM + SQLite verifier at <code>${esc(endpoint)}/check_episode</code>...</p>`;
        try {
          const scCopy = JSON.parse(JSON.stringify(p.scenario_payload));
          scCopy.policy_variant = varSel.value;
          scCopy.initial_user_message = promptEl.value;
          const resp = await fetch(`${endpoint}/check_episode`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scenario: scCopy }),
          });
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const liveRes = await resp.json();
          outEl.innerHTML = renderTraceCol(`Live Modal vLLM (${varSel.value})`, liveRes);
          return;
        } catch (err) {
          outEl.innerHTML = `<p class="card-sub" style="color:var(--danger);">Live endpoint unreachable (${esc(err.message)}). Falling back to recorded verified SQLite replay below:</p>` +
            `<div class="compare-grid">${(p.models || []).map((m) => renderTraceCol(m.label, m)).join("")}</div>`;
          return;
        }
      }

      // Instant offline verified SQLite replay mode
      outEl.innerHTML = `<p class="card-sub">Instant offline SQLite replay (recorded zero-reuse traces from sealed evaluation; supply a Modal <code>PolicyGateVLLMService</code> URL above for live custom inference):</p>` +
        `<div class="compare-grid">${(p.models || []).map((m) => renderTraceCol(m.label, m)).join("")}</div>`;
    });
  }

  function renderModalLedger() {
    const jobs = DATA.modal_ledger || [];
    const head = `<thead><tr>
      <th>Job</th>
      <th>Hardware</th>
      <th class="num">Containers</th>
      <th class="num">Wall (min)</th>
      <th class="num">Serial Equiv (min)</th>
      <th class="num">Speedup</th>
      <th class="num">Est. Cost (USD)</th>
    </tr></thead>`;
    const body = jobs
      .map(
        (j) => `<tr>
          <td>${esc(j.label)}</td>
          <td><code>${esc(j.gpu_type)}</code></td>
          <td class="num">${esc(j.containers)}</td>
          <td class="num">${num(j.wall_min, 1)}</td>
          <td class="num">${num(j.serial_min, 1)}</td>
          <td class="num">${num(j.speedup, 2)}&times;</td>
          <td class="num">$${num(j.cost_usd, 2)}</td>
        </tr>`
      )
      .join("");
    const totCost = jobs.reduce((a, b) => a + Number(b.cost_usd || 0), 0);
    const totWall = jobs.reduce((a, b) => a + Number(b.wall_min || 0), 0);
    const totSer = jobs.reduce((a, b) => a + Number(b.serial_min || 0), 0);
    const foot = `<tfoot><tr class="highlight">
      <td><strong>Total logged runs</strong></td>
      <td>B200 + H100</td>
      <td class="num">—</td>
      <td class="num"><strong>${totWall.toFixed(1)}</strong></td>
      <td class="num"><strong>${totSer.toFixed(1)}</strong></td>
      <td class="num"><strong>${(totSer / Math.max(0.1, totWall)).toFixed(2)}&times;</strong></td>
      <td class="num"><strong>$${totCost.toFixed(2)}</strong></td>
    </tr></tfoot>`;
    document.getElementById("modal-table").innerHTML = `${head}<tbody>${body}</tbody>${foot}`;
    document.getElementById("repro-cmd").textContent = DATA.reproduce_command || "bash policygate/reproduce.sh";
  }

  async function init() {
    setupTabs();
    try {
      const resp = await fetch("data.json");
      DATA = await resp.json();
    } catch (e) {
      document.getElementById("kpi-grid").innerHTML = `<div class="kpi"><div class="kpi-label">Data load error</div><div class="kpi-sub">Serve this folder via <code>python3 -m http.server</code> or open deployed URL (${esc(e.message)}).</div></div>`;
      return;
    }
    renderHeroMeta();
    renderOverview();
    renderDiscovery();
    setupTraces();
    renderFailures();
    setupPlayground();
    renderModalLedger();
    document.getElementById("arm-select").addEventListener("change", renderOverview);
  }

  init();
})();
