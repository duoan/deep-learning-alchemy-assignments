const metricOrder = new Intl.Collator(undefined, { numeric: true });

export function createMetricPicker(container, onChange) {
  container.innerHTML = `
    <input type="search" aria-label="Search metrics" placeholder="Search metrics" autocomplete="off">
    <div class="metric-comparison-options" role="group" aria-label="Metrics to compare"></div>
    <p role="status"></p>
  `;
  const search = container.querySelector("input");
  const options = container.querySelector(".metric-comparison-options");
  const status = container.querySelector("[role=status]");
  const checkboxes = new Map();
  let metrics = [];
  let signature = "";
  let selected = new Set();

  function renderOptions() {
    const terms = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    checkboxes.clear();
    const choices = document.createDocumentFragment();
    for (const metric of metrics) {
      if (!terms.every((term) => metric.toLowerCase().includes(term))) continue;
      const label = document.createElement("label");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = selected.has(metric);
      checkbox.addEventListener("change", () => onChange(metric, checkbox.checked));
      checkboxes.set(metric, checkbox);
      label.append(checkbox, metric);
      choices.append(label);
    }
    if (!checkboxes.size) choices.append("No matching metrics.");
    options.replaceChildren(choices);
  }

  search.addEventListener("input", renderOptions);
  return (available, selection) => {
    selected = new Set(selection);
    const nextSignature = JSON.stringify(available);
    if (signature !== nextSignature) {
      signature = nextSignature;
      metrics = [...available].sort(metricOrder.compare);
      renderOptions();
    } else {
      for (const [metric, checkbox] of checkboxes) {
        checkbox.checked = selected.has(metric);
      }
    }
    const text = selected.size < 2
      ? "Select at least two metrics to compare."
      : `${selected.size} metrics selected`;
    if (status.textContent !== text) status.textContent = text;
  };
}

export function buildMetricComparison(metrics, xColumn, multipleRuns, getPlotResult, buildColorMap) {
  const data = [];
  const seriesKeys = new Set();
  const groups = new Map();
  let min = Infinity;
  let max = -Infinity;
  for (const metric of metrics) {
    const { data: rows, yExtent } = getPlotResult(metric);
    if (yExtent) {
      min = Math.min(min, yExtent[0]);
      max = Math.max(max, yExtent[1]);
    }
    for (const row of rows) {
      const x = row[xColumn];
      const value = row[metric];
      if (!Number.isFinite(x) || !Number.isFinite(value)) continue;
      const series = JSON.stringify([metric, row.series_key]);
      const data_type = row.data_type || "original";
      const label = multipleRuns ? `${metric} · ${row.run}` : metric;
      const point = { x, value, series, label, data_type, singlePoint: false };
      const key = JSON.stringify([series, data_type]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(point);
      seriesKeys.add(series);
      data.push(point);
    }
  }
  for (const points of groups.values()) {
    if (points.length === 1) points[0].singlePoint = true;
  }
  return {
    data,
    colorMap: buildColorMap([...seriesKeys]),
    yExtent: min <= max ? [min, max] : undefined,
  };
}
