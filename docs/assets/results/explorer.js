/* Results explorer for the documentation site.
 *
 * Loads a summed cube of one complete-test run (built by scripts/report_results/build_explorer_data.py:
 * meta.json plus one .bin file per detector) and filters it in the browser. Every cell holds sums and
 * counts, so a filter adds cells and gets the same means a pass over the rounds would: the means of
 * summary.csv (each round's value, averaged over the rounds where it exists).
 *
 * Markup: <div class="rx" data-src="URL of the folder with meta.json/" data-name="test2"></div>
 * No dependencies. Labels from the data are inserted with textContent only.
 */
(function () {
  "use strict";

  // Categorical slots, dark steps (dataviz reference palette), by detector: newest model first.
  const SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
  const SVG = "http://www.w3.org/2000/svg";
  const FIELDS = ["rounds", "detected", "false_alarm", "lead_3s", "recall", "fpr", "delay", "lead", "conf_drone",
    "conf_no_drone", "recall_n", "fpr_n", "delay_n", "lead_n", "conf_drone_n", "conf_no_drone_n"];
  const METRICS = [
    { id: "detected", label: "Drone rounds detected", unit: "%", num: "detected", den: "rounds",
      help: "Share of drone rounds with an alarm from a window that is at least half drone, no later than impact." },
    { id: "lead_3s", label: "Detected at least 3 s before impact", unit: "%", num: "lead_3s", den: "rounds", impact: true,
      help: "Share of drone rounds whose first alarm came 3 s or more before impact." },
    { id: "lead", label: "Time before impact (TBI)", unit: "s", num: "lead", den: "lead_n", impact: true,
      help: "Mean time from the first alarm to impact, over the drone rounds that were detected." },
    { id: "false_alarm", label: "Drone rounds with a false alarm", unit: "%", num: "false_alarm", den: "rounds",
      help: "Share of drone rounds with at least one alarm in a no-drone window: before the drone, or more than 1 s after it ends." },
    { id: "recall", label: "Window recall", unit: "%", num: "recall", den: "recall_n",
      help: "Share of a round's drone windows that alarm, averaged over the rounds." },
    { id: "fpr", label: "Window false-positive rate", unit: "%", num: "fpr", den: "fpr_n",
      help: "Share of a round's no-drone windows that alarm, averaged over the rounds." },
    { id: "conf_drone", label: "Mean confidence on drone windows", unit: "%", num: "conf_drone", den: "conf_drone_n",
      help: "The detector's mean output on drone windows, averaged over the rounds (higher is better)." },
    { id: "conf_no_drone", label: "Mean confidence on no-drone windows", unit: "%", num: "conf_no_drone", den: "conf_no_drone_n",
      help: "The detector's mean output on no-drone windows, averaged over the rounds (lower is better)." },
    { id: "delay", label: "Delay to the first alarm", unit: "s", num: "delay", den: "delay_n",
      help: "Mean time from the drone's start to its first alarm, over the drone rounds that were detected." },
  ];
  const LINE_ABOVE = 4;      // more numeric values than this: a line, not columns

  // ------------------------------------------------------------------ small helpers

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const svgEl = (tag, attrs) => {
    const e = document.createElementNS(SVG, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  };
  const short = (det) => det.split(" ")[0];
  const scroller = (table) => { const d = el("div", "rx-scroll"); d.appendChild(table); return d; };
  const fmtInt = (n) => Math.round(n).toLocaleString("en-GB");
  function fmt(v, unit) {
    if (v === null || v === undefined || !isFinite(v)) return "–";
    if (unit === "%") {
      const p = v * 100;
      return (p !== 0 && Math.abs(p) < 10 ? p.toFixed(2) : p.toFixed(1)) + " %";
    }
    return v.toFixed(2) + " s";
  }
  function valueLabel(dim, v, i) {
    if (dim.labels && i !== undefined) return dim.labels[i];        // a display name set when the data was built
    if (dim.layer || dim.id === "drone_level_db") return v === "off" ? "off" : v + " dB";
    if (dim.id === "speed_kmh") return v + " km/h";
    if (dim.id === "pitch") return "×" + v;
    if (dim.id === "start_s") return v + " s";
    return v.replace(/\.wav$/i, "");
  }
  const numericDim = (dim) => dim.values.every((v) => v !== "" && isFinite(Number(v)));

  function niceStep(x) {
    const p = Math.pow(10, Math.floor(Math.log10(x)));
    const f = x / p;
    return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
  }
  function decimals(s) {            // the decimals a tick step needs: 0.25 -> 2, 5 -> 0
    for (let d = 0; d < 6; d++) if (Math.abs(Math.round(s * 10 ** d) - s * 10 ** d) < 1e-6) return d;
    return 6;
  }

  // ------------------------------------------------------------------ the explorer

  class Explorer {
    constructor(root, src) {
      this.root = root;
      this.sets = root.dataset.sets ? JSON.parse(root.dataset.sets) : null;   // [{name, src}]: a data-set switch
      this.src = (src || (this.sets ? this.sets[0].src : root.dataset.src)).replace(/\/?$/, "/");
      this.name = root.dataset.name || "results";
      if (this.sets) {
        const s = this.sets.find((x) => x.src.replace(/\/?$/, "/") === this.src);
        if (s) this.name += "_" + s.name.replace(/\W+/g, "_");
      }
      this.cubes = {};
      this.loading = {};
      root.textContent = "";
      this.status = el("p", "rx-status", "Loading the results…");
      root.appendChild(this.status);
      fetch(this.src + "meta.json")
        .then((r) => { if (!r.ok) throw new Error(r.status + " " + r.statusText); return r.json(); })
        .then((meta) => this.init(meta))
        .catch((e) => { this.status.textContent = "The results could not be loaded (" + e.message + ")."; });
    }

    init(meta) {
      this.meta = meta;
      this.N = meta.cells;
      this.impact = meta.source.kind === "modified";
      this.metrics = METRICS.filter((m) => this.impact || !m.impact);
      const n = meta.detectors.length;
      this.color = {};
      meta.detectors.forEach((d, i) => { this.color[d.name] = SLOTS[(n - 1 - i) % SLOTS.length]; });
      this.order = meta.detectors.map((d) => d.name).reverse();      // newest first, as the colours
      this.selected = new Set(this.order.slice(0, Math.min(Number(this.root.dataset.load || 2), n)));
      this.allow = meta.dims.map((d) => new Set(d.values.map((_, i) => i)));
      let xi = meta.dims.findIndex((d) => d.id === this.root.dataset.x);          // the page can pick the first axis
      if (xi < 0) xi = meta.dims.findIndex((d) => d.id === "speed_kmh");
      this.x = xi >= 0 ? xi : 0;
      const lays = [...meta.layout, ...((meta.no_drone && meta.no_drone.layout) || [])];
      this.bytes = Math.max(...lays.map((L) => L.offset + (L.type === "u16" ? 2 : 1) *
        (meta.layout.includes(L) ? meta.cells : meta.no_drone.cells)));
      this.metric = "detected";
      this.idx = this.cellIndex();
      this.build();
      this.selected.forEach((d) => this.load(d));
      this.render();
    }

    cellIndex() {
      const sizes = this.meta.dims.map((d) => d.values.length);
      const idx = sizes.map(() => new Uint8Array(this.N));
      for (let j = 0; j < this.N; j++) {
        let r = j;
        for (let d = sizes.length - 1; d >= 0; d--) { idx[d][j] = r % sizes[d]; r = Math.floor(r / sizes[d]); }
      }
      return idx;
    }

    load(det) {
      if (this.cubes[det] || this.loading[det]) return;
      const info = this.meta.detectors.find((d) => d.name === det);
      this.loading[det] = fetch(this.src + info.file)
        .then((r) => { if (!r.ok) throw new Error(r.status + " " + r.statusText); return r.arrayBuffer(); })
        .then((buf) => {
          const view = (L, n) => ({ arr: L.type === "u16" ? new Uint16Array(buf, L.offset, n) : new Uint8Array(buf, L.offset, n),
            scale: L.scale });
          const cube = { nd: {} };
          for (const L of this.meta.layout) cube[L.field] = view(L, this.N);
          const nd = this.meta.no_drone;
          for (const L of (nd && nd.layout) || []) cube.nd[L.field] = view(L, nd.cells);
          this.cubes[det] = cube;
          this.render();
        })
        .catch((e) => { this.status.textContent = det + " could not be loaded (" + e.message + ")."; });
    }

    // -------------------------------------------------------------- controls

    build() {
      const m = this.meta, root = this.root;
      root.textContent = "";
      const top = el("div", "rx-top");
      const lm = el("label", "rx-field");
      lm.appendChild(el("span", "rx-field-label", "Show"));
      const sm = el("select");
      this.metrics.forEach((x) => { const o = el("option", null, x.label); o.value = x.id; sm.appendChild(o); });
      sm.value = this.metric;
      sm.addEventListener("change", () => { this.metric = sm.value; this.render(); });
      lm.appendChild(sm);
      const lx = el("label", "rx-field");
      lx.appendChild(el("span", "rx-field-label", "against"));
      const sx = el("select");
      m.dims.forEach((d, i) => { const o = el("option", null, d.label); o.value = String(i); sx.appendChild(o); });
      sx.value = String(this.x);
      sx.addEventListener("change", () => { this.x = Number(sx.value); this.render(); });
      lx.appendChild(sx);
      top.append(lm, lx);
      this.help = el("p", "rx-help");               // the graph's own controls go above the graph, below

      const filters = el("div", "rx-filters");
      if (this.sets) {                                 // switching rebuilds the explorer on the other data set
        filters.appendChild(this.chipRow("Data set", this.sets.map((s) => ({ label: s.name, key: s.src.replace(/\/?$/, "/") })),
          (k) => k === this.src, (k) => {
            if (k === this.src) return;
            this.ro.disconnect();
            this.dead = true;
            new Explorer(this.root, k);
          }));
      }
      filters.appendChild(this.chipRow("Detectors", this.order.map((d) => ({ label: short(d), title: d, color: this.color[d], key: d })),
        (k) => this.selected.has(k), (k) => {
          if (this.selected.has(k)) this.selected.delete(k); else { this.selected.add(k); this.load(k); }
          this.render();
        }));
      this.rangeSel = {};
      m.dims.forEach((d, di) => {
        if (numericDim(d) && d.values.length > 6) filters.appendChild(this.rangeRow(d, di));
        else filters.appendChild(this.chipRow(d.label, d.values.map((v, i) => ({ label: valueLabel(d, v, i), key: i })),
          (k) => this.allow[di].has(k), (k) => {
            if (this.allow[di].has(k)) this.allow[di].delete(k); else this.allow[di].add(k);
            this.render();
          }, d.values.length > 8 ? (on) => {
            this.allow[di] = new Set(on ? d.values.map((_, i) => i) : []);
            this.render();
          } : null));
      });
      const btns = el("div", "rx-buttons");
      const reset = el("button", "rx-btn", "Reset filters");
      reset.type = "button";
      reset.addEventListener("click", () => {
        this.allow = m.dims.map((d) => new Set(d.values.map((_, i) => i)));
        this.build(); this.render();
      });
      const quiet = el("button", "rx-btn", "No distractors");
      quiet.type = "button";
      quiet.addEventListener("click", () => {
        m.dims.forEach((d, di) => { if (d.layer && d.values.includes("off")) this.allow[di] = new Set([d.values.indexOf("off")]); });
        this.build(); this.render();
      });
      btns.append(reset, quiet);
      filters.appendChild(btns);
      root.appendChild(filters);

      this.status = el("p", "rx-status");
      root.appendChild(this.status);
      root.appendChild(el("h3", "rx-h", "At these settings"));
      this.summary = el("div", "rx-summary");
      root.appendChild(this.summary);
      this.chartHead = el("h3", "rx-h");
      root.append(this.chartHead, top, this.help);
      this.legend = el("div", "rx-legend");
      this.chartBox = el("div", "rx-chart");
      this.tip = el("div", "rx-tip");
      this.tip.hidden = true;
      this.chartBox.appendChild(this.tip);
      root.append(this.legend, this.chartBox);
      const det = el("details", "rx-tableview");
      det.appendChild(el("summary", null, "Table view and download"));
      this.table = el("div");
      det.appendChild(this.table);
      const dl = el("button", "rx-btn", "Download CSV (every metric)");
      dl.type = "button";
      dl.addEventListener("click", () => this.download());
      det.appendChild(dl);
      root.appendChild(det);
      this.conditions = el("p", "rx-conditions");
      root.appendChild(this.conditions);
      if (this.ro) this.ro.disconnect();
      let lastW = 0;
      this.ro = new ResizeObserver(() => {
        const w = this.chartBox.clientWidth;
        if (w !== lastW && this.lastChart) { lastW = w; this.drawChart(this.lastChart); }
      });
      this.ro.observe(this.chartBox);
    }

    chipRow(label, items, isOn, toggle, bulk) {
      const row = el("div", "rx-row");
      row.appendChild(el("span", "rx-row-label", label));
      const chips = el("div", "rx-chips");
      const syncs = [];
      if (bulk) {                                      // a long row: pick all or none in one click
        [["All", true], ["None", false]].forEach(([t, on]) => {
          const b = el("button", "rx-btn rx-btn-small", t);
          b.type = "button";
          b.addEventListener("click", () => { bulk(on); syncs.forEach((s) => s()); });
          chips.appendChild(b);
        });
      }
      items.forEach((it) => {
        const b = el("button", "rx-chip");
        b.type = "button";
        if (it.color) { const sw = el("span", "rx-swatch"); sw.style.background = it.color; b.appendChild(sw); }
        b.appendChild(document.createTextNode(it.label));
        if (it.title) b.title = it.title;
        const sync = () => b.setAttribute("aria-pressed", isOn(it.key) ? "true" : "false");
        syncs.push(sync);
        b.addEventListener("click", () => { toggle(it.key); sync(); });
        sync();
        chips.appendChild(b);
      });
      row.appendChild(chips);
      return row;
    }

    rangeRow(d, di) {
      const row = el("div", "rx-row");
      row.appendChild(el("span", "rx-row-label", d.label));
      const box = el("div", "rx-chips");
      const mk = (pick) => {
        const s = el("select");
        d.values.forEach((v, i) => { const o = el("option", null, valueLabel(d, v, i)); o.value = String(i); s.appendChild(o); });
        s.value = String(pick);
        return s;
      };
      const on = [...this.allow[di]].sort((a, b) => a - b);
      const lo = mk(on.length ? on[0] : 0), hi = mk(on.length ? on[on.length - 1] : d.values.length - 1);
      const apply = () => {
        let a = Number(lo.value), b = Number(hi.value);
        if (a > b) [a, b] = [b, a];
        this.allow[di] = new Set(d.values.map((_, i) => i).filter((i) => i >= a && i <= b));
        this.render();
      };
      lo.addEventListener("change", apply);
      hi.addEventListener("change", apply);
      box.append(el("span", "rx-muted", "from"), lo, el("span", "rx-muted", "to"), hi);
      row.appendChild(box);
      return row;
    }

    // -------------------------------------------------------------- numbers

    mask() {
      const m = new Uint8Array(this.N).fill(1);
      this.meta.dims.forEach((d, di) => {
        if (this.allow[di].size === d.values.length) return;
        const ok = new Uint8Array(d.values.length);
        this.allow[di].forEach((i) => { ok[i] = 1; });
        const ix = this.idx[di];
        for (let j = 0; j < this.N; j++) if (!ok[ix[j]]) m[j] = 0;
      });
      return m;
    }

    aggregate(det, mask, group, nGroups) {
      const cube = this.cubes[det], consts = this.meta.constants, out = {};
      for (const f of FIELDS) {
        const s = new Float64Array(nGroups);
        if (consts[f] !== undefined) {
          const c = consts[f];
          for (let j = 0; j < this.N; j++) if (mask[j]) s[group ? group[j] : 0] += c;
        } else if (cube[f]) {
          const a = cube[f].arr;
          for (let j = 0; j < this.N; j++) if (mask[j]) s[group ? group[j] : 0] += a[j];
          for (let g = 0; g < nGroups; g++) s[g] /= cube[f].scale;
        }
        out[f] = s;
      }
      return out;
    }

    value(sums, metric, g) {
      const m = METRICS.find((x) => x.id === metric);
      const den = sums[m.den][g];
      return den > 0 ? sums[m.num][g] / den : null;
    }

    noDrone(det) {
      // the no-drone rounds: one cell per combination of the layers, stored after the drone cells
      const nd = this.meta.no_drone, cube = this.cubes[det];
      const di = nd.dims.map((id) => this.meta.dims.findIndex((d) => d.id === id));
      const sizes = di.map((i) => this.meta.dims[i].values.length);
      const tot = { rounds: 0, false_alarm: 0, fpr: 0, fpr_n: 0, conf_no_drone: 0, conf_no_drone_n: 0 };
      for (let j = 0; j < nd.cells; j++) {
        let r = j, ok = true;
        for (let k = sizes.length - 1; k >= 0 && ok; k--) {
          ok = this.allow[di[k]].has(r % sizes[k]);
          r = Math.floor(r / sizes[k]);
        }
        if (!ok) continue;
        for (const f in tot) {
          if (nd.constants[f] !== undefined) tot[f] += nd.constants[f];
          else if (cube.nd[f]) tot[f] += cube.nd[f].arr[j] / cube.nd[f].scale;
        }
      }
      return tot;
    }

    // -------------------------------------------------------------- drawing

    render() {
      if (!this.summary) return;
      const dets = this.order.filter((d) => this.selected.has(d));
      const ready = dets.filter((d) => this.cubes[d]);
      const metric = this.metrics.find((m) => m.id === this.metric);
      this.help.textContent = metric.help;
      const dim = this.meta.dims[this.x];
      this.chartHead.textContent = metric.label + " against " + dim.label.replace(/^./, (c) => c.toLowerCase());
      const waiting = dets.filter((d) => !this.cubes[d]);
      this.status.textContent = dets.length === 0 ? "Pick at least one detector."
        : waiting.length ? `Loading ${waiting.map(short).join(", ")} (${(waiting.length * this.bytes / 1e6).toFixed(1)} MB)…` : "";
      const mask = this.mask();
      const totals = {}, groups = {};
      ready.forEach((d) => {
        totals[d] = this.aggregate(d, mask, null, 1);
        groups[d] = this.aggregate(d, mask, this.idx[this.x], dim.values.length);
      });
      this.renderSummary(ready, totals);
      const xs = dim.values.map((v, i) => ({ i, label: valueLabel(dim, v, i) })).filter((x) => this.allow[this.x].has(x.i));
      // a distractor with many levels is a line over its levels, with "off" as a dotted reference (as the GUI)
      const offI = dim.layer ? dim.values.indexOf("off") : -1;
      const levels = xs.filter((x) => x.i !== offI);
      const layerLine = offI >= 0 && levels.length > LINE_ABOVE;
      const plotXs = layerLine ? levels : xs;
      const series = ready.map((d) => ({
        det: d, color: this.color[d],
        ys: plotXs.map((x) => this.value(groups[d], metric.id, x.i)),
        ns: plotXs.map((x) => groups[d].rounds[x.i]),
        ref: layerLine && this.allow[this.x].has(offI) ? this.value(groups[d], metric.id, offI) : null,
      }));
      const line = layerLine || (numericDim(dim) && xs.length > LINE_ABOVE);
      this.lastChart = { series, xs: plotXs, metric, dim, line };
      this.drawChart(this.lastChart);
      this.renderTable(ready, groups, xs, metric, dim);
      this.groups = groups;
      this.xs = xs;
      this.renderConditions();
    }

    renderSummary(dets, totals) {
      this.summary.textContent = "";
      if (!dets.length) return;
      const cols = [["Drone rounds", null], ["Detected", "detected"], ...(this.impact ? [["≥ 3 s before impact", "lead_3s"],
        ["Mean TBI", "lead"]] : [["Mean delay", "delay"]]), ["With a false alarm", "false_alarm"], ["Window recall", "recall"],
        ["Window FPR", "fpr"]];
      const t = el("table", "rx-table");
      const hr = el("tr");
      hr.appendChild(el("th", null, "Detector"));
      cols.forEach(([h]) => hr.appendChild(el("th", "rx-num", h)));
      t.appendChild(el("thead")).appendChild(hr);
      const tb = el("tbody");
      dets.forEach((d) => {
        const tr = el("tr");
        const th = el("td");
        const sw = el("span", "rx-swatch");
        sw.style.background = this.color[d];
        th.append(sw, document.createTextNode(short(d)));
        th.title = d;
        tr.appendChild(th);
        cols.forEach(([, id]) => {
          const m = METRICS.find((x) => x.id === id);
          tr.appendChild(el("td", "rx-num", id ? fmt(this.value(totals[d], id, 0), m.unit) : fmtInt(totals[d].rounds[0])));
        });
        tb.appendChild(tr);
      });
      t.appendChild(tb);
      this.summary.appendChild(scroller(t));

      const nd = this.meta.no_drone;
      if (nd && nd.layout) {
        const t2 = el("table", "rx-table");
        const h2 = el("tr");
        ["Detector", "No-drone rounds", "With a false alarm", "Window FPR", "Mean confidence"].forEach((h, i) =>
          h2.appendChild(el("th", i ? "rx-num" : null, h)));
        t2.appendChild(el("thead")).appendChild(h2);
        const b2 = el("tbody");
        dets.forEach((d) => {
          const x = this.noDrone(d), tr = el("tr");
          const th = el("td");
          const sw = el("span", "rx-swatch");
          sw.style.background = this.color[d];
          th.append(sw, document.createTextNode(short(d)));
          tr.appendChild(th);
          tr.appendChild(el("td", "rx-num", fmtInt(x.rounds)));
          tr.appendChild(el("td", "rx-num", x.rounds ? fmt(x.false_alarm / x.rounds, "%") : "–"));
          tr.appendChild(el("td", "rx-num", x.fpr_n ? fmt(x.fpr / x.fpr_n, "%") : "–"));
          tr.appendChild(el("td", "rx-num", x.conf_no_drone_n ? fmt(x.conf_no_drone / x.conf_no_drone_n, "%") : "–"));
          b2.appendChild(tr);
        });
        t2.appendChild(b2);
        const few = nd.cells < 1000;
        const cap = el("p", "rx-muted", "Rounds without a drone. Only the background filters apply to them" +
          (few ? ", and there are few, so read their figures with care." : "."));
        this.summary.append(cap, scroller(t2));
      }
    }

    drawChart({ series, xs, metric, dim, line }) {
      const box = this.chartBox;
      [...box.querySelectorAll("svg, .rx-empty")].forEach((n) => n.remove());
      this.tip.hidden = true;
      this.legend.textContent = "";
      const refs = series.map((s) => s.ref).filter((v) => v !== null && v !== undefined);
      const all = [...series.flatMap((s) => s.ys).filter((v) => v !== null), ...refs];
      if (!series.length || !xs.length || !all.length) {
        box.appendChild(el("p", "rx-empty", series.length ? "No rounds match these filters." : ""));
        return;
      }
      if (series.length > 1) {
        series.forEach((s) => {
          const it = el("span", "rx-legend-item");
          const key = el("span", line ? "rx-key-line" : "rx-key-rect");
          key.style.background = s.color;
          it.append(key, document.createTextNode(short(s.det)));
          it.title = s.det;
          this.legend.appendChild(it);
        });
      }
      if (refs.length) {
        const it = el("span", "rx-legend-item rx-muted");
        it.append(el("span", "rx-key-dots"), document.createTextNode("without this distractor"));
        this.legend.appendChild(it);
      }
      const W = Math.max(320, box.clientWidth), PH = 244;
      const mg = { l: 56, r: line ? 64 : 12, t: 12, b: 44 };
      const pw = W - mg.l - mg.r;
      // x labels: names lose the prefix they all share; crowded labels are tilted instead of thinned
      let labels = xs.map((x) => x.label);
      if (!numericDim(dim) && !dim.layer && labels.length > 2) {
        let p = labels[0];
        labels.forEach((l) => { while (!l.startsWith(p)) p = p.slice(0, -1); });
        p = p.slice(0, p.lastIndexOf("_") + 1);
        if (p) labels = labels.map((l) => l.slice(p.length));
      }
      const bandW = pw / xs.length, longest = Math.max(...labels.map((l) => l.length)) * 6.5;
      const tilt = longest > bandW * 0.9 && bandW >= 9;
      if (tilt) mg.b = 34 + Math.min(longest, 130) * 0.66;
      const H = mg.t + PH + mg.b, ph = PH;
      // columns grow from 0; a line's axis fits its data (with a floor on the span, so noise is not blown up)
      const mn = Math.min(...all), mx = metric.unit === "%" ? Math.min(1, Math.max(...all)) : Math.max(...all);
      let lo = 0, top, step;
      if (line) {
        const span = Math.max(mx - mn, metric.unit === "%" ? 0.05 : 0.5);
        step = niceStep((span * 1.1) / 5);
        lo = Math.max(0, Math.floor((mn - span * 0.05) / step) * step);
        top = Math.ceil((mx + span * 0.05) / step) * step;
      } else {
        step = niceStep((mx > 0 ? mx * 1.05 : 0.1) / 5);
        top = Math.max(step, Math.ceil((mx * 1.05) / step) * step);
      }
      if (metric.unit === "%" && top > 1) top = 1;
      if (top <= lo) top = lo + step;
      if (lo > 0) {
        this.legend.appendChild(el("span", "rx-muted rx-axis-note",
          "The vertical axis starts at " + (metric.unit === "%" ? +(lo * 100).toFixed(2) + " %" : +lo.toFixed(2) + " s") + ", not 0."));
      }
      const y = (v) => mg.t + ph - ((v - lo) / (top - lo)) * ph;
      const band = pw / xs.length;
      const cx = (i) => mg.l + band * (i + 0.5);
      const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0",
        "aria-label": `${metric.label} against ${dim.label}. The values are in the table view below.` });
      const grid = svgEl("g", { class: "rx-grid" });
      const tickDec = decimals(metric.unit === "%" ? step * 100 : step);
      for (let k = 0; lo + k * step <= top + step / 2; k++) {
        const v = lo + k * step;
        const yy = Math.round(y(v)) + 0.5;
        grid.appendChild(svgEl("line", { x1: mg.l, x2: W - mg.r, y1: yy, y2: yy, class: k === 0 ? "rx-axis" : "rx-gridline" }));
        const t = svgEl("text", { x: mg.l - 8, y: yy + 4, class: "rx-tick", "text-anchor": "end" });
        t.textContent = metric.unit === "%" ? (v * 100).toFixed(tickDec) + " %" : v.toFixed(tickDec) + " s";
        grid.appendChild(t);
      }
      const every = tilt ? Math.max(1, Math.ceil(13 / band)) : Math.max(1, Math.ceil(Math.max(44, longest + 8) / band));
      xs.forEach((x, i) => {
        if (i % every) return;
        const ty = mg.t + ph + (tilt ? 10 : 18);
        const t = svgEl("text", tilt
          ? { x: cx(i) + 3, y: ty, class: "rx-tick", "text-anchor": "end", transform: `rotate(-40 ${cx(i) + 3} ${ty})` }
          : { x: cx(i), y: ty, class: "rx-tick", "text-anchor": "middle" });
        t.textContent = labels[i];
        grid.appendChild(t);
      });
      const xl = svgEl("text", { x: mg.l + pw / 2, y: H - 6, class: "rx-axis-title", "text-anchor": "middle" });
      xl.textContent = dim.label;
      grid.appendChild(xl);
      svg.appendChild(grid);

      const hl = svgEl("rect", { class: "rx-hover-band", y: mg.t, height: ph, width: band, x: -999 });
      const cross = svgEl("line", { class: "rx-cross", y1: mg.t, y2: mg.t + ph, x1: -999, x2: -999 });
      svg.append(hl, cross);

      const marks = svgEl("g");
      series.forEach((s) => {                          // "without this distractor": dotted, in the series colour
        if (s.ref === null || s.ref === undefined) return;
        const yy = y(s.ref);
        marks.appendChild(svgEl("line", { x1: mg.l, x2: W - mg.r, y1: yy, y2: yy, class: "rx-ref", stroke: s.color }));
      });
      if (line) {
        series.forEach((s) => {
          let d = "", pen = false;
          s.ys.forEach((v, i) => {
            if (v === null) { pen = false; return; }
            d += (pen ? "L" : "M") + cx(i).toFixed(1) + "," + y(v).toFixed(1);
            pen = true;
          });
          marks.appendChild(svgEl("path", { d, class: "rx-line", stroke: s.color }));
          s.ys.forEach((v, i) => {
            if (v !== null) marks.appendChild(svgEl("circle", { cx: cx(i), cy: y(v), r: 4, fill: s.color, class: "rx-dot" }));
          });
        });
        // direct labels at the line ends, only when they sit well apart (else the legend carries identity)
        const ends = series.map((s) => {
          let i = s.ys.length - 1;
          while (i >= 0 && s.ys[i] === null) i--;
          return i < 0 ? null : { s, i, yy: y(s.ys[i]) };
        }).filter(Boolean).sort((a, b) => a.yy - b.yy);
        const apart = ends.every((e, k) => k === 0 || e.yy - ends[k - 1].yy >= 14);
        if (series.length <= 4 && apart) {
          ends.forEach((e) => {
            const t = svgEl("text", { x: cx(e.i) + 9, y: e.yy + 4, class: "rx-endlabel" });
            t.textContent = short(e.s.det);
            marks.appendChild(t);
          });
        }
      } else {
        const ns = series.length, gap = 2;
        const bw = Math.max(3, Math.min(24, (band * 0.72 - (ns - 1) * gap) / ns));
        const total = ns * bw + (ns - 1) * gap;
        series.forEach((s, k) => {
          s.ys.forEach((v, i) => {
            if (v === null) return;
            const x0 = cx(i) - total / 2 + k * (bw + gap), y0 = y(v), h = mg.t + ph - y0;
            if (h <= 0) return;
            const r = Math.min(4, bw / 2, h);
            const d = `M${x0},${y0 + h}V${y0 + r}A${r},${r} 0 0 1 ${x0 + r},${y0}H${x0 + bw - r}A${r},${r} 0 0 1 ${x0 + bw},${y0 + r}V${y0 + h}Z`;
            marks.appendChild(svgEl("path", { d, fill: s.color, class: "rx-bar" }));
          });
        });
      }
      svg.appendChild(marks);

      const hit = svgEl("rect", { x: mg.l, y: mg.t, width: pw, height: ph, fill: "transparent" });
      svg.appendChild(hit);
      let cur = -1;
      const show = (i) => {
        if (i < 0 || i >= xs.length) return;
        cur = i;
        if (line) { cross.setAttribute("x1", cx(i)); cross.setAttribute("x2", cx(i)); }
        else { hl.setAttribute("x", mg.l + band * i); }
        this.tooltip(series, xs, metric, i, cx(i), W);
      };
      const hide = () => { cur = -1; this.tip.hidden = true; cross.setAttribute("x1", -999); cross.setAttribute("x2", -999); hl.setAttribute("x", -999); };
      hit.addEventListener("pointermove", (e) => {
        const r = svg.getBoundingClientRect();
        show(Math.floor((e.clientX - r.left - mg.l) / band));
      });
      hit.addEventListener("pointerleave", hide);
      svg.addEventListener("focus", () => show(cur < 0 ? 0 : cur));
      svg.addEventListener("blur", hide);
      svg.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") { show(Math.min(xs.length - 1, cur + 1)); e.preventDefault(); }
        if (e.key === "ArrowLeft") { show(Math.max(0, cur - 1)); e.preventDefault(); }
      });
      box.insertBefore(svg, this.tip);
    }

    tooltip(series, xs, metric, i, x, W) {
      const tip = this.tip;
      tip.textContent = "";
      tip.appendChild(el("div", "rx-tip-head", xs[i].label));
      series.forEach((s) => {
        const row = el("div", "rx-tip-row");
        const key = el("span", "rx-key-line");
        key.style.background = s.color;
        row.append(key, el("strong", null, fmt(s.ys[i], metric.unit)), el("span", "rx-muted", short(s.det) +
          (s.ref !== null && s.ref !== undefined ? ` (off: ${fmt(s.ref, metric.unit)})` : "")));
        tip.appendChild(row);
      });
      if (series.length) tip.appendChild(el("div", "rx-muted", fmtInt(series[0].ns[i]) + " drone rounds"));
      tip.hidden = false;
      const w = tip.offsetWidth;
      tip.style.left = Math.min(Math.max(0, x + 12), W - w - 4) + "px";
      tip.style.top = "8px";
    }

    renderTable(dets, groups, xs, metric, dim) {
      this.table.textContent = "";
      if (!dets.length || !xs.length) return;
      const t = el("table", "rx-table");
      const hr = el("tr");
      hr.appendChild(el("th", null, dim.label));
      dets.forEach((d) => { const th = el("th", "rx-num", short(d)); th.title = d; hr.appendChild(th); });
      hr.appendChild(el("th", "rx-num", "Drone rounds"));
      t.appendChild(el("thead")).appendChild(hr);
      const tb = el("tbody");
      xs.forEach((x) => {
        const tr = el("tr");
        tr.appendChild(el("td", null, x.label));
        dets.forEach((d) => tr.appendChild(el("td", "rx-num", fmt(this.value(groups[d], metric.id, x.i), metric.unit))));
        tr.appendChild(el("td", "rx-num", fmtInt(groups[dets[0]].rounds[x.i])));
        tb.appendChild(tr);
      });
      t.appendChild(tb);
      this.table.appendChild(el("p", "rx-muted", metric.label + ", by " + dim.label.toLowerCase() + "."));
      this.table.appendChild(scroller(t));
    }

    download() {
      const dets = this.order.filter((d) => this.selected.has(d) && this.cubes[d]);
      if (!dets.length || !this.xs) return;
      const dim = this.meta.dims[this.x];
      const q = (s) => /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      const lines = [[dim.id, "detector", "drone_rounds", ...this.metrics.map((m) => m.id)].join(",")];
      this.xs.forEach((x) => dets.forEach((d) => {
        lines.push([q(x.label), q(d), this.groups[d].rounds[x.i],
          ...this.metrics.map((m) => { const v = this.value(this.groups[d], m.id, x.i); return v === null ? "" : v.toPrecision(6); })].join(","));
      }));
      const filt = this.meta.dims.map((d, di) => {
        const on = d.values.filter((_, i) => this.allow[di].has(i));
        return on.length === d.values.length ? null : d.id + "=" + on.join("|");
      }).filter(Boolean);
      lines.unshift("# " + this.meta.source.run + "; filters: " + (filt.join("; ") || "none") +
        "; means over rounds as in summary.csv; percentages as fractions, times in seconds");
      const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv" });
      const a = el("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${this.name}_by_${dim.id.replace(/\W+/g, "_")}.csv`;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
    }

    renderConditions() {
      const m = this.meta, c = m.conditions;
      const consts = Object.entries(c.constant || {}).map(([k, v]) => {
        const label = k === "drone_level_db" ? "drone level" : k;
        return `${label} ${v} dB SPL`;
      });
      const thr = m.detectors.map((d) => `${short(d.name)} ${d.threshold.toFixed(4)}`).join(", ");
      const ap = c.approach || {};
      const effects = [ap.doppler && "Doppler shift", ap.ground && "a ground reflection", ap.outdoor_reverb && "outdoor reverb",
        ap.reverb && "room reverb"].filter(Boolean);
      const flight = this.impact
        ? `Each drone flies straight at the microphone, ${ap.closest_m || 1} m from it at impact` +
          (effects.length ? `, with ${effects.join(", ").replace(/, ([^,]*)$/, " and $1")}. ` : ". ")
        : "";
      this.conditions.textContent =
        `Conditions: ${fmtInt(m.source.plan_rounds)} rounds per detector (run ${m.source.run}). ` +
        `Windows of ${c.window_s} s with a ${c.hop_s * 1000} ms hop, rounds of ${c.round_s} s. ` + flight +
        `Pooled over: ${c.pooled.map((p) => p === "start_s" ? "the drone's start time" : p).join(", ") || "nothing"}. ` +
        (consts.length ? `The same in every round: ${consts.join(", ")}. ` : "") +
        `Thresholds: ${thr} (each model's frozen threshold, set on its own validation data). ` +
        `Means are taken per round and then averaged over the rounds, as in summary.csv.`;
    }
  }

  function start() {
    document.querySelectorAll(".rx[data-src], .rx[data-sets]").forEach((root) => new Explorer(root));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
