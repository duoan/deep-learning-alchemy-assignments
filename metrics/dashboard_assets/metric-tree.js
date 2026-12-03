const nameOrder = new Intl.Collator(undefined, { numeric: true });
const expanded = new Map();
const gridSelector = ".plot-grid";
const chartSelector = ".plot-container[data-metric]";
const buttonSelector = ".metric-branch-toggle";

function metricPath(metric) {
  const parts = metric.split("/");
  if (parts.length > 3 && parts[0] === "logging" && parts[1] === "rms") {
    // PyTorch uses dots to separate modules returned by named_modules().
    parts.splice(2, 1, ...parts[2].split("."));
  }
  return parts;
}

function isExpanded(path) {
  const key = path.join("/");
  return expanded.get(key) ?? key === "logging/rms/global";
}

function createBranch(path) {
  return { path, count: 0, metrics: [], children: new Map() };
}

function buildBranch(metrics) {
  const tree = createBranch([]);
  for (const metric of metrics) {
    const path = metricPath(metric);
    let node = tree;
    for (let index = 2; index < path.length - 1; index++) {
      const part = path[index];
      if (!node.children.has(part)) {
        node.children.set(part, createBranch(path.slice(0, index + 1)));
      }
      node = node.children.get(part);
      node.count++;
    }
    node.metrics.push(metric);
  }
  return tree;
}

function groupKey(grid) {
  const section = grid.closest(".accordion");
  const parent = section?.parentElement.closest(".accordion");
  if (!parent) return null;
  const label = (accordion) =>
    accordion.querySelector(":scope > .accordion-header .accordion-label")
      ?.textContent.replace(/ \(\d+\)$/, "");
  return JSON.stringify([label(parent), label(section)]);
}

function renderControls(grid, tree, invalidate) {
  const fragment = document.createDocumentFragment();
  const order = new Map();
  const buttons = [];
  let position = 0;

  function visit(node, depth, ancestors) {
    for (const metric of node.metrics) {
      order.set(metric, ++position);
    }
    const children = [...node.children.entries()].sort(([a], [b]) => nameOrder.compare(a, b));
    for (const [name, child] of children) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "metric-branch-toggle";
      button.textContent = `${name} (${child.count})`;
      button.style.setProperty("--metric-tree-order", ++position);
      button.style.setProperty("--metric-tree-depth", depth);
      button.addEventListener("click", () => {
        expanded.set(child.path.join("/"), !isExpanded(child.path));
        updateButtons();
        invalidate();
      });
      buttons.push({ button, path: child.path, ancestors });
      fragment.append(button);
      visit(child, depth + 1, [...ancestors, child.path]);
    }
  }

  function updateButtons() {
    for (const { button, path, ancestors } of buttons) {
      button.hidden = !ancestors.every(isExpanded);
      button.setAttribute("aria-expanded", String(isExpanded(path)));
    }
  }

  visit(tree, 0, []);
  updateButtons();
  grid.prepend(fragment);
  return order;
}

export function createMetricTree(invalidate) {
  const grids = new WeakMap();
  let branches = new Map();
  let signature = "";
  let page = null;
  let scheduled = false;

  function syncGrids() {
    scheduled = false;
    if (!page) return;
    for (const grid of page.querySelectorAll(gridSelector)) {
      const tree = branches.get(groupKey(grid));
      let rendered = grids.get(grid);
      if (!tree && !rendered) continue;
      if (rendered?.tree !== tree) {
        for (const button of grid.querySelectorAll(`:scope > ${buttonSelector}`)) {
          button.remove();
        }
        rendered = { tree, order: tree ? renderControls(grid, tree, invalidate) : new Map() };
        grids.set(grid, rendered);
      }
      // Keep charts in place so Trackio still owns their lifecycle and state.
      for (const plot of grid.querySelectorAll(`:scope > ${chartSelector}`)) {
        const position = rendered.order.get(plot.dataset.metric);
        if (position !== undefined) {
          plot.style.setProperty("--metric-tree-order", position);
        } else {
          plot.style.removeProperty("--metric-tree-order");
        }
      }
    }
  }

  function scheduleSync() {
    if (!scheduled && page) {
      scheduled = true;
      queueMicrotask(syncGrids);
    }
  }

  function affectsGrid(change) {
    if (change.type === "attributes") return change.target.matches(chartSelector);
    if (!(change.target instanceof Element)) return false;
    if (change.target.closest(chartSelector)) return false;
    if (change.target.matches(gridSelector)) {
      return [...change.addedNodes, ...change.removedNodes].some(
        (node) => node instanceof Element && node.matches(chartSelector),
      );
    }
    return [...change.addedNodes].some(
      (node) => node instanceof Element && (node.matches(gridSelector) || node.querySelector(gridSelector)),
    );
  }

  return {
    setGroups(groups, showHeaders) {
      const entries = showHeaders
        ? Object.entries(groups).flatMap(([group, { subgroups }]) =>
            Object.entries(subgroups).map(([name, metrics]) => [[group, name], metrics]),
          )
        : [];
      const nextSignature = JSON.stringify(entries);
      if (signature !== nextSignature) {
        signature = nextSignature;
        branches = new Map();
        for (const [key, metrics] of entries) {
          const tree = buildBranch(metrics);
          if (tree.children.size) branches.set(JSON.stringify(key), tree);
        }
        scheduleSync();
      }
      return groups;
    },

    visibleMetrics(metrics, showHeaders) {
      if (!showHeaders) return metrics;
      return metrics.filter((metric) => {
        const path = metricPath(metric);
        for (let end = 3; end < path.length; end++) {
          if (!isExpanded(path.slice(0, end))) return false;
        }
        return true;
      });
    },

    mount(element) {
      page = element;
      const observer = new MutationObserver((changes) => {
        if (changes.some(affectsGrid)) scheduleSync();
      });
      observer.observe(element, {
        childList: true,
        subtree: true,
        attributeFilter: ["data-metric"],
      });
      scheduleSync();
      return () => {
        observer.disconnect();
        page = null;
      };
    },
  };
}
