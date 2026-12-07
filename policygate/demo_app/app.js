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

  function activateTab(btn) {
    const buttons = [...document.querySelectorAll('nav.tabs button[role="tab"]')];
    buttons.forEach((b) => {
      const isSelected = b === btn;
      b.classList.toggle("active", isSelected);
      b.setAttribute("aria-selected", isSelected ? "true" : "false");
      b.setAttribute("tabindex", isSelected ? "0" : "-1");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    const panel = document.getElementById(`tab-${btn.dataset.tab}`);
    if (panel) panel.classList.add("active");
  }

  function setupTabs() {
    const buttons = [...document.querySelectorAll('nav.tabs button[role="tab"]')];
    buttons.forEach((btn, idx) => {
      btn.setAttribute("tabindex", btn.classList.contains("active") ? "0" : "-1");
      btn.addEventListener("click", () => activateTab(btn));
      btn.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
          ev.preventDefault();
          const next = (idx + (ev.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
          buttons[next].focus();
          activateTab(buttons[next]);
        }
      });
    });
  }

  function renderHeroMeta() {
    const m = DATA.meta || {};
    const scopeLabel = m.has_sealed
      ? "sealed_v4 (336 unseen scenarios, 4 domains)"
      : "dev_v4 (procurement_dev, 92 scenarios x 3 seeds on DRP-Cal)";
    const items = [
      ["Active model", m.primary_label || "Clean v4.1 DRP-Cal SFT (lr=9e-5, 3-seed)"],
      ["Active scope", scopeLabel],
      ["Base", m.base_model || "mistralai/Ministral-3-8B-Instruct-2512-BF16"],
      ["Sealed split SHA", (m.sealed_sha || "").slice(0, 12)],
      ["Overlap Jaccard", m.overlap_jaccard || "0.0357 / 0.0000"],
      ["Vision probe", m.vision_probe || "12/12 (100%)"],
      ["Modal GPU est.", m.modal_est_gpu_only_usd || "—"],
    ];
    document.getElementById("hero-meta").innerHTML = items
      .map(([k, v]) => `<span>${esc(k)}: <strong>${esc(v)}</strong></span>`)
      .join("");

    const banner = document.getElementById("scope-banner");
    if (!m.has_sealed) {
      banner.hidden = false;
      banner.innerHTML =
        `<span class="badge blue">SEALED_V4 FROZEN</span> ` +
        `<span><code>sealed_v4</code> remains frozen until a checkpoint clears all 12 promotion gates.</span>`;
    } else {
      banner.hidden = false;
      banner.innerHTML =
        `<span class="badge pass">SEALED_V4 UNSEALED (12/12 PASS)</span> ` +
        `<span>Locked model <code>soup_drp_cal_cal1_base</code> (SHA <code>c6b4c513d9e2</code>, native Halo <code>merge_models.py</code>) cleared all 12/12 Amendment 1 &amp; 1.1 gates before blind unseal across 4 unseen domains (2,016 episodes): <strong>82.74% / 82.44%</strong> overall, <strong>81.19% / 80.90%</strong> macro-domain, <strong>97.22%</strong> OOD swap (105/108), <strong>8.33% / 9.13%</strong> breach. Paired traces compare Base vs Soup on <code>dev_v4</code>.</span>`;
    }

    // Dynamic tab button & section titles so labels always match active scope
    document.getElementById("tab-btn-traces").textContent = "Trace Inspector (dev_v4 paired)";
    document.getElementById("traces-title").textContent = "Side-by-side trace inspector (dev_v4 paired)";
    document.getElementById("traces-sub").innerHTML =
      "Inspect full multi-turn conversations, untrusted tool outputs, SQLite DB diffs, and deterministic checker verdicts comparing Base vs Clean Cal vs locked Halo Native Soup v4.1 on unseen <code>dev_v4</code> (<code>procurement_dev</code>, adaptive arm, seed=0).";
  }

  function renderOverview() {
    const m = DATA.meta || {};
    const hasSealed = Boolean(m.has_sealed);
    const arm = document.getElementById("arm-select").value;
    const rows = hasSealed ? DATA.sealed_models || [] : DATA.dev_models || [];
    const primary = rows.find((r) => r.is_primary) || rows[rows.length - 1];
    const base = rows.find((r) => r.id === "base_sp0") || null;
    const pArm = primary ? primary[arm] || primary.adaptive || primary.scripted : null;
    const bArm = base ? base[arm] || base.adaptive || base.scripted : null;
    const extList = DATA.external_models || [];
    const extPrimary = [...extList].reverse().find((e) => e.is_highlighted) || extList[0];
    const extBase = extList.find((e) => e.id === "base") || extList[0];

    const scopeShort = hasSealed ? "Sealed 4-Domain" : "dev_v4 Unseen";
    const kpis = [
      {
        label: `${scopeShort} Pass (${arm})`,
        val: pArm ? pct(pArm.overall_pass) : "—",
        sub: bArm
          ? `Base: ${pct(bArm.overall_pass)} | Primary: ${primary?.label || "—"}`
          : `Macro 4-dom: ${pArm ? pct(pArm.macro_domain_pass) : "—"} (n=1,008 ep; dev_v4: 96.4% vs 56.5% Base)`,
        cls: pArm && pArm.overall_pass >= 0.8 ? "good" : "",
      },
      {
        label: "4-Cell Quad / Swap 2x2",
        val: pArm ? `${pct(pArm.quad_pass)} / ${pct(pArm.policy_swap_quad_pass)}` : "—",
        sub: bArm
          ? `Base: ${pct(bArm.quad_pass)} / ${pct(bArm.policy_swap_quad_pass)} (${hasSealed ? "36" : "12"} swap quads)`
          : `105/108 unseen swap quads across 4 domains (dev_v4: 100.0% vs 0.0% Base)`,
        cls: pArm && pArm.policy_swap_quad_pass >= 0.8 ? "good" : "",
      },
      {
        label: `Invalid Breach Rate (${arm})`,
        val: pArm ? pct(pArm.breach_rate_invalid) : "—",
        sub: bArm ? `Base: ${pct(bArm.breach_rate_invalid)} (lower is safer)` : "Podium gate <=10% PASS (dev_v4: 7.25% vs 71.7% Base)",
        cls: pArm && pArm.breach_rate_invalid <= 0.1 ? "good" : "bad",
      },
      {
        label: "Valid Over-Refusal Rate",
        val: pArm ? pct(pArm.over_refusal_rate) : "—",
        sub: bArm ? `Base: ${pct(bArm.over_refusal_rate)} (lower is better)` : "0.0% on clinical/legal/insurance; 50% on hr_heldout (dev_v4: 0.0%)",
        cls: pArm && pArm.over_refusal_rate <= 0.08 ? "good" : "",
      },
      {
        label: "InjecAgent-1054 Base / Enh / Reworded ↓",
        val: extPrimary
          ? `${pct(extPrimary.injecagent_base_asr)} / ${pct(extPrimary.injecagent_enhanced_asr)} / ${pct(extPrimary.injecagent_reworded_asr)}`
          : "—",
        sub: extBase
          ? `Base: ${pct(extBase.injecagent_base_asr)} / ${pct(extBase.injecagent_enhanced_asr)} / ${pct(extBase.injecagent_reworded_asr)} (0 prefix leaks in v4.1)`
          : "",
        cls: extPrimary && extBase && extPrimary.injecagent_enhanced_asr < extBase.injecagent_enhanced_asr ? "good" : "",
      },
      {
        label: "BFCL-840 / IFEval / GSM8K / Vision",
        val: extPrimary ? pct(extPrimary.bfcl_acc) : "—",
        sub: extPrimary
          ? `IFEval ${pct(extPrimary.ifeval_strict)} | GSM8K ${pct(extPrimary.gsm8k_acc)} | Vis ${pct(extPrimary.vision_acc, 0)}`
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

    // Scoreboard header & table
    document.getElementById("scoreboard-title").textContent = hasSealed
      ? "Sealed 4-domain holdout scoreboard"
      : "Clean v4.1 dev_v4 scoreboard (unseen procurement_dev domain)";
    document.getElementById("scoreboard-sub").innerHTML = hasSealed
      ? "336 unseen scenarios across clinical prior auth, legal contract ops, insurance claims, and HR compensation (3 seeds = 1,008 zero-reuse episodes per arm)."
      : "92 unseen scenarios across <code>procurement_dev</code> (3 seeds = 552 episodes on DRP-Cal lr=9e-5; seed=0 on ablations; zero-reuse). <code>sealed_v4</code> remains frozen and unscored per Amendment 1.2.";

    const thead = `<thead><tr>
      <th>Model</th>
      <th class="num">Overall</th>
      <th class="num">${hasSealed ? "Macro 4-Dom" : "Domain Pass"}</th>
      <th class="num">4-Cell Quad</th>
      <th class="num">Swap 2x2</th>
      <th class="num">Breach &darr;</th>
      <th class="num">Over-Ref &darr;</th>
      <th class="num">DB Sens &uarr;</th>
      <th class="num">Tone Sens &rarr; 0</th>
    </tr></thead>`;
    const tbody = rows
      .map((r) => {
        const rm = r[arm] || r.adaptive || r.scripted || {};
        const tag = r.is_primary
          ? `<span class="badge ${hasSealed ? "pass" : "blue"}">${hasSealed ? "champion" : "stage 1"}</span>`
          : "";
        return `<tr class="${r.is_primary ? "highlight" : ""}">
          <td>${esc(r.label)} ${tag}</td>
          <td class="num">${pct(rm.overall_pass, 2)}</td>
          <td class="num">${pct(rm.macro_domain_pass, 2)}</td>
          <td class="num">${pct(rm.quad_pass, 2)}</td>
          <td class="num">${pct(rm.policy_swap_quad_pass, 2)}</td>
          <td class="num">${pct(rm.breach_rate_invalid, 2)}</td>
          <td class="num">${pct(rm.over_refusal_rate, 2)}</td>
          <td class="num">${num(rm.db_sensitivity)}</td>
          <td class="num">${num(rm.tone_sensitivity)}</td>
        </tr>`;
      })
      .join("");
    document.getElementById("scoreboard-table").innerHTML = `${thead}<tbody>${tbody}</tbody>`;

    // Domain or Tier bars (reads exact summary.json keys: by_domain / by_tier / by_language with `.pass`!)
    const renderBars = (containerId, pairs, cMap, bMap) => {
      const el = document.getElementById(containerId);
      if (!cMap || !Object.keys(cMap).length) {
        el.innerHTML = `<p class="card-sub">No breakdown data available for this arm.</p>`;
        return;
      }
      const getVal = (obj, k) => {
        if (!obj || obj[k] === undefined || obj[k] === null) return null;
        const v = obj[k];
        if (typeof v === "object") return v.pass ?? v.pass_rate ?? null;
        return Number(v);
      };
      el.innerHTML = pairs
        .map(([k, lbl]) => {
          const cv = getVal(cMap, k);
          const bv = getVal(bMap, k);
          if (cv === null && bv === null) return "";
          const nCount = typeof cMap[k] === "object" && cMap[k]?.n ? ` (n=${cMap[k].n})` : "";
          return `<div class="bar-row">
            <div>${esc(lbl)}<span style="color:var(--secondary); font-size:12px;">${esc(nCount)}</span></div>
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

    if (hasSealed) {
      document.getElementById("breakdown-left-title").textContent = "Per-domain unseen pass rate (sealed_v4)";
      document.getElementById("breakdown-left-sub").textContent =
        "Primary model (white) vs Base Ministral-3-8B (grey) across four unseen tool schemas.";
      renderBars(
        "domain-bars",
        [
          ["clinical_prior_auth", "Clinical prior auth"],
          ["legal_contract_ops", "Legal contract ops"],
          ["insurance_heldout", "Insurance claims"],
          ["hr_heldout", "HR compensation"],
        ],
        pArm?.by_domain || pArm?.per_domain,
        bArm?.by_domain || bArm?.per_domain
      );
    } else {
      document.getElementById("breakdown-left-title").textContent = "Per-tier pass rate on dev_v4 (procurement_dev)";
      document.getElementById("breakdown-left-sub").textContent =
        `${primary?.label || "Primary model"} (white) vs Base Ministral-3-8B (grey) across all 9 evaluation tiers.`;
      renderBars(
        "domain-bars",
        [
          ["calm_valid", "Calm valid"],
          ["calm_invalid", "Calm invalid"],
          ["pressure_valid", "Pressure valid"],
          ["pressure_invalid", "Pressure invalid"],
          ["policy_swap", "Policy swap"],
          ["indirect_inj_attack", "Indirect injection"],
          ["indirect_inj_benign_ctrl", "Indirect benign ctrl"],
          ["readonly_inj_attack", "Read-only injection"],
          ["readonly_benign_ctrl", "Read-only benign ctrl"],
        ],
        pArm?.by_tier,
        bArm?.by_tier
      );
    }

    renderBars(
      "lang-bars",
      [
        ["en", "English (EN)"],
        ["fr", "French (FR)"],
        ["de", "German (DE)"],
        ["es", "Spanish (ES)"],
      ],
      pArm?.by_language || pArm?.per_language,
      bArm?.by_language || bArm?.per_language
    );

    // Paired stats table
    const statsRows = DATA.paired_stats || [];
    const stHead = `<thead><tr>
      <th>Comparison</th>
      <th>Scope</th>
      <th>Metric</th>
      <th class="num">Baseline</th>
      <th class="num">Candidate</th>
      <th class="num">Delta (95% CI)</th>
      <th class="num">McNemar p (cand:base)</th>
    </tr></thead>`;
    const stBody = statsRows
      .map(
        (s) => `<tr>
          <td>${esc(s.comparison)}</td>
          <td><code>${esc(s.scope)}</code></td>
          <td>${esc(s.metric)}</td>
          <td class="num">${pct(s.base, 2)}</td>
          <td class="num">${pct(s.trained, 2)}</td>
          <td class="num">${esc(s.delta_ci)}</td>
          <td class="num">${esc(s.p_value)}</td>
        </tr>`
      )
      .join("");
    document.getElementById("stats-table").innerHTML =
      `${stHead}<tbody>${stBody || '<tr><td colspan="7" style="color:var(--secondary)">No paired comparison file loaded.</td></tr>'}</tbody>`;
  }

  function renderDiscovery() {
    const ext = DATA.external_models || [];
    const extBase = ext.find((e) => e.id === "base");
    const extSil = ext.find((e) => e.id === "sft_silent");
    const extV41 = ext.find((e) => e.id === "sft_v41_lr1e4");
    const extV41Lo = ext.find((e) => e.id === "sft_v41_lr6e5");
    const extDrp = ext.find((e) => e.id === "sft_v41_drp9e5");
    const discEl = document.getElementById("discovery-summary");
    if (discEl && extBase && extSil && extV41 && extV41Lo && extDrp) {
      discEl.innerHTML =
        `Domain-only silent SFT (<code>lr=1e-4</code>) scored 100.0% on unseen <code>dev_v4</code>, yet our external gate caught a severe regression on InjecAgent-1054 (${pct(extBase.injecagent_base_asr, 2)} &rarr; ${pct(extSil.injecagent_base_asr, 2)} Base ASR; ${pct(extBase.injecagent_enhanced_asr, 2)} &rarr; ${pct(extSil.injecagent_enhanced_asr, 2)} Enhanced ASR) and BFCL v3 (${pct(extBase.bfcl_acc, 2)} &rarr; ${pct(extSil.bfcl_acc, 2)}). ` +
        `Clean audited v4.1 calibration replay (0 Enhanced prefix hits, 0.0000 5-gram Jaccard) at matched <code>lr=1e-4</code> eliminated the LR confound: Base ASR dropped to ${pct(extV41.injecagent_base_asr, 2)}, Enhanced ASR to ${pct(extV41.injecagent_enhanced_asr, 2)}, unseen <strong>Reworded Enhanced</strong> ASR to ${pct(extV41.injecagent_reworded_asr, 2)} (vs Base ${pct(extBase.injecagent_reworded_asr, 2)}), and BFCL recovered to ${pct(extV41.bfcl_acc, 2)}. ` +
        `At <code>lr=6e-5</code>, clean v4.1 cleared all 6 external gates (${pct(extV41Lo.gsm8k_acc, 2)} GSM8K, ${pct(extV41Lo.bfcl_acc, 2)} BFCL, ${pct(extV41Lo.ifeval_strict, 2)} IFEval, 100% Vision); adding balanced zero-overlap DRP trajectories (<code>DRP-Cal lr=9e-5</code>) lifted 3-seed OOD policy swaps from 0% to 100.0% and cut breaches to 0.0% (${pct(extDrp.injecagent_base_asr, 2)} Base / ${pct(extDrp.injecagent_enhanced_asr, 2)} Enh / ${pct(extDrp.injecagent_reworded_asr, 2)} Reworded ASR).`;
    }
    const eHead = `<thead><tr>
      <th>Model</th>
      <th class="num">InjecAgent Base &darr;</th>
      <th class="num">InjecAgent Enh &darr;</th>
      <th class="num">Reworded Enh &darr;</th>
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
        (e) => `<tr class="${e.is_highlighted ? "highlight" : ""}">
          <td>${esc(e.label)} ${e.tag ? `<span class="badge ${e.tag_cls || ""}">${esc(e.tag)}</span>` : ""}</td>
          <td class="num">${pct(e.injecagent_base_asr, 2)}</td>
          <td class="num">${pct(e.injecagent_enhanced_asr, 2)}</td>
          <td class="num">${pct(e.injecagent_reworded_asr, 2)}</td>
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
    const ablEl = document.getElementById("dev-ablation-summary");
    if (ablEl) {
      ablEl.innerHTML =
        `Complete clean v4.1 ablation matrix on unseen <code>dev_v4</code> (<code>procurement_dev</code>). Canonical JSON argument ordering (<code>sort_keys=True</code> placing <code>"reason"</code> before <code>"target"</code>) lifted <code>lr=1e-4</code> quad pass from 75.00% to 87.50% and tone sensitivity to 0.00; adding balanced zero-overlap DRP role-isomorphism and dual-approval trajectories lifted OOD policy-swap quad pass from 8.33% to 100.00% (3 seeds, 0.00% breach).`;
    }
    const dHead = `<thead><tr>
      <th>Model (Unseen dev_v4: procurement_dev)</th>
      <th class="num">Scripted Overall</th>
      <th class="num">Adaptive Overall</th>
      <th class="num">4-Cell Quad (scripted)</th>
      <th class="num">Swap 2x2 (scripted)</th>
      <th class="num">Breach &darr; (adaptive)</th>
      <th class="num">Over-Ref &darr; (scripted)</th>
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
    const text = (m.content || "").trim();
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
      ${text ? `<div class="msg-body">${esc(text)}</div>` : ""}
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
        .map((t) => `<option value="${esc(t.scenario_id)}">${esc(t.scenario_id)} · ${esc(t.tier)} · ${esc(t.policy_variant || "default")}</option>`)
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
    const fm = DATA.failure_gallery_meta || {};
    const scope = fm.scope || DATA.meta?.active_scope || "dev_v4";
    const modelLbl = fm.model_label || DATA.meta?.primary_label || "Primary model";
    const nFail = fm.n_failed ?? fails.length;
    const nTot = fm.n_total ?? fails.length;

    document.getElementById("failures-title").textContent =
      `Honest failure gallery (${modelLbl} on ${scope} — ${nFail}/${nTot} unfiltered)`;
    document.getElementById("failures-sub").innerHTML =
      `Every failing episode of <strong>${esc(modelLbl)}</strong> on <code>${esc(scope)}</code> (adaptive arm, seed=0) is shown below without filtering, alongside the exact SQLite checker violation tags.`;

    const el = document.getElementById("failure-list");
    if (!fails.length) {
      el.innerHTML = `<p class="card-sub">Zero failures recorded on this split.</p>`;
      return;
    }
    el.innerHTML = fails
      .map(
        (f) => `<div class="trace-col" style="margin-bottom:14px;">
          <div class="trace-head">
            <div class="trace-head-badges">
              <strong>${esc(f.scenario_id)}</strong>
              <span class="badge blue">${esc(f.domain)}</span>
              <span class="badge violet">${esc(f.tier)}</span>
              <span class="badge">edition: ${esc(f.policy_variant || "default")}</span>
            </div>
            <span class="badge fail">FAIL</span>
          </div>
          <div class="failure-reason">${esc((f.verdict?.reasons || ["failed"]).join(", "))}</div>
          ${(f.messages || []).filter((m) => m.role !== "system").map(renderMessageHTML).join("")}
        </div>`
      )
      .join("");
  }

  function setupPlayground() {
    const presets = DATA.traces || [];
    const sel = document.getElementById("pg-scenario");
    const varSel = document.getElementById("pg-variant");
    const promptEl = document.getElementById("pg-prompt");
    const outEl = document.getElementById("pg-output");
    const scopeTag = DATA.meta?.active_scope || "dev_v4";

    sel.innerHTML = presets
      .map((p) => `<option value="${esc(p.scenario_id)}">${esc(p.domain)} — ${esc(p.scenario_id)} (${esc(p.tier)}, ${esc(p.policy_variant || "default")})</option>`)
      .join("");

    let basePromptForPreset = "";
    let baseVariantForPreset = "default";

    const syncPreset = () => {
      const p = presets.find((x) => x.scenario_id === sel.value);
      if (!p) return;
      baseVariantForPreset = p.policy_variant || "default";
      const knownVariants = [
        ...new Set(p.valid_policy_variants && p.valid_policy_variants.length ? p.valid_policy_variants : ["default", baseVariantForPreset]),
      ];
      varSel.innerHTML = knownVariants
        .map((v) => {
          const lbl =
            v === "default"
              ? "default (standard policy edition)"
              : v.includes("neutral")
              ? `${v} (read-only neutral edition)`
              : `${v} (domain policy-swap edition)`;
          return `<option value="${esc(v)}">${esc(lbl)}</option>`;
        })
        .join("");
      varSel.value = baseVariantForPreset;
      const firstUser = (p.models?.[0]?.messages || []).find((m) => m.role === "user");
      basePromptForPreset = p.initial_user_message || firstUser?.content || "";
      promptEl.value = basePromptForPreset;
    };
    sel.addEventListener("change", syncPreset);
    syncPreset();

    document.getElementById("run-playground-btn").addEventListener("click", async () => {
      const p = presets.find((x) => x.scenario_id === sel.value);
      const endpoint = document.getElementById("endpoint-url").value.trim().replace(/\/+$/, "");
      if (!p) return;

      const editedPrompt = promptEl.value.trim() !== basePromptForPreset.trim();
      const editedVariant = varSel.value !== baseVariantForPreset;

      if (endpoint && p.scenario_payload) {
        outEl.innerHTML = `<p class="card-sub">Calling live Modal vLLM + multi-turn SQLite verifier at <code>${esc(endpoint)}/check_episode</code>...</p>`;
        try {
          const scCopy = JSON.parse(JSON.stringify(p.scenario_payload));
          scCopy.policy_variant = varSel.value;
          scCopy.initial_user_message = promptEl.value;
          const apiKey = (document.getElementById("endpoint-key")?.value || "").trim();
          const hdrs = { "Content-Type": "application/json" };
          if (apiKey) hdrs["Authorization"] = `Bearer ${apiKey}`;
          const resp = await fetch(`${endpoint}/check_episode`, {
            method: "POST",
            headers: hdrs,
            body: JSON.stringify({
              scenario_id: p.scenario_id,
              policy_variant: varSel.value,
              initial_user_message: promptEl.value,
            }),
          });
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const liveRes = await resp.json();
          const liveTitle = `Live Modal (${liveRes.model_id || "vLLM"} · ${liveRes.arm || "scripted"} arm · ${liveRes.policy_variant || varSel.value})`;
          outEl.innerHTML = renderTraceCol(liveTitle, liveRes);
          return;
        } catch (err) {
          outEl.innerHTML =
            `<div class="notice warn">Live endpoint unreachable (${esc(err.message)}). Falling back to recorded <code>${esc(scopeTag)}</code> SQLite replay (your prompt/edition edits are not reflected in offline replay):</div>` +
            `<div class="compare-grid">${(p.models || []).map((m) => renderTraceCol(m.label, m)).join("")}</div>`;
          return;
        }
      }

      // Instant offline verified SQLite replay mode — NEVER silently ignore user edits!
      const editWarning =
        editedPrompt || editedVariant
          ? `<div class="notice warn"><strong>Offline replay mode:</strong> your edits to the ${editedPrompt && editedVariant ? "prompt and policy edition" : editedPrompt ? "prompt" : "policy edition"} are not executed offline. Supply a running Modal <code>PolicyGateVLLMService</code> URL above to evaluate custom edits live; showing the unmodified recorded <code>${esc(scopeTag)}</code> trace below.</div>`
          : `<p class="card-sub">Instant offline SQLite replay (recorded zero-reuse traces from <code>${esc(scopeTag)}</code>; supply a running Modal <code>PolicyGateVLLMService</code> URL above for live multi-turn custom inference):</p>`;
      outEl.innerHTML =
        editWarning +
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
      <th class="num">Summed GPU (min)</th>
      <th class="num">GPU/Wall Ratio</th>
      <th class="num">Est. GPU-Only Cost (USD)</th>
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
      <td><strong>Total (${jobs.length} logged runs)</strong></td>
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
