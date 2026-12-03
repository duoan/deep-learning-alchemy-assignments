const gridSelector = ".metrics-page .plot-grid";
const plotSelector = ".plot-container[data-metric]";
const expanded = new Map();
const nameOrder = new Intl.Collator(undefined, { numeric: true });

function metricPath(metric) {
  const parts = metric.split("/");
  if (parts.length > 3 && parts[0] === "logging" && parts[1] === "rms") {
    // PyTorch uses dots to separate modules returned by named_modules().
    parts.splice(2, 1, ...parts[2].split("."));
  }
  return parts;
}

function createBranch(path) {
  return { path, count: 0, plots: [], children: new Map(), button: null };
}

function isExpanded(branch) {
  const key = branch.path.join("/");
  return expanded.get(key) ?? key === "logging/rms/global";
}

function updateVisibility(branch, visible) {
  if (branch.button) {
    branch.button.hidden = !visible;
    const open = isExpanded(branch);
    branch.button.setAttribute("aria-expanded", String(open));
    visible = visible && open;
  }
  for (const plot of branch.plots) {
    plot.toggleAttribute("data-metric-branch-hidden", !visible);
  }
  for (const child of branch.children.values()) {
    updateVisibility(child, visible);
  }
}

function renderTree(grid, branch) {
  // Keep charts in their original DOM positions for Trackio's renderer.
  // Grid order supplies the visual order and collapsed charts use no space.
  const headers = document.createDocumentFragment();
  let order = 0;

  function renderBranch(node, depth) {
    for (const plot of node.plots) {
      plot.style.setProperty("--metric-tree-order", ++order);
    }
    const children = [...node.children.entries()].sort(([a], [b]) => nameOrder.compare(a, b));
    for (const [name, child] of children) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "metric-branch-toggle";
      button.textContent = `${name} (${child.count})`;
      button.style.setProperty("--metric-tree-order", ++order);
      button.style.setProperty("--metric-tree-depth", depth);
      button.addEventListener("click", () => {
        expanded.set(child.path.join("/"), !isExpanded(child));
        updateVisibility(branch, true);
      });
      child.button = button;
      headers.append(button);
      renderBranch(child, depth + 1);
    }
  }

  renderBranch(branch, 0);
  updateVisibility(branch, true);
  grid.prepend(headers);
}

function groupPlots(grid) {
  const section = grid.closest(".accordion-body");
  if (!section) return; // The user hid Trackio's section headers.
  const depth = section.parentElement.closest(".accordion-body") ? 2 : 1;
  const charts = [...grid.querySelectorAll(`:scope > ${plotSelector}`)];
  const tree = createBranch([]);
  for (const plot of charts) {
    const path = metricPath(plot.dataset.metric);
    let node = tree;
    for (let index = depth; index < path.length - 1; index++) {
      const part = path[index];
      if (!node.children.has(part)) {
        node.children.set(part, createBranch(path.slice(0, index + 1)));
      }
      node = node.children.get(part);
      node.count++;
    }
    node.plots.push(plot);
  }

  for (const header of grid.querySelectorAll(":scope > .metric-branch-toggle")) {
    header.remove();
  }
  grid.classList.toggle("metric-tree-grid", tree.children.size > 0);
  if (tree.children.size > 0) {
    renderTree(grid, tree);
  } else {
    for (const plot of charts) {
      plot.removeAttribute("data-metric-branch-hidden");
      plot.style.removeProperty("--metric-tree-order");
    }
  }
}

const app = document.getElementById("app");
const observer = new MutationObserver((changes) => {
  const dirty = new Set();
  for (const change of changes) {
    const target = change.target;
    if (change.type === "attributes") {
      if (target.matches(plotSelector) && target.parentElement?.matches(gridSelector)) {
        dirty.add(target.parentElement);
      }
      continue;
    }
    if (target instanceof Element && target.closest(plotSelector)) continue;
    const nodes = [...change.addedNodes, ...change.removedNodes];
    for (const node of nodes) {
      if (!(node instanceof Element)) continue;
      if (target instanceof Element && target.matches(gridSelector) && node.matches(plotSelector)) {
        dirty.add(target);
      }
      if (!node.isConnected) continue;
      if (node.matches(gridSelector)) dirty.add(node);
      for (const grid of node.querySelectorAll(gridSelector)) dirty.add(grid);
    }
  }
  for (const grid of dirty) groupPlots(grid);
});

for (const grid of app.querySelectorAll(gridSelector)) groupPlots(grid);
observer.observe(app, { childList: true, subtree: true, attributeFilter: ["data-metric"] });
