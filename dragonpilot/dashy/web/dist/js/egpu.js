(function () {
  "use strict";
  const tr = (text) => (window.tr ? window.tr(text) : text);
  const pollMs = 1000;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function button(text, action, primary) {
    const node = element("button", `btn btn-sm ${primary ? "btn-primary" : "btn-ghost"}`, tr(text));
    node.addEventListener("click", action);
    return node;
  }

  function stateText(data) {
    if (!data.enabled) return tr("Disabled; using small model");
    if (data.failed) return tr("Failed; small-model fallback for this drive");
    if (data.running) return tr("Big model active");
    if (data.loading) return tr("Loading big model");
    if (!data.present) return tr("eGPU not connected");
    return tr("eGPU connected; ready for next drive");
  }

  function modelState(model) {
    if (model.active) return tr("READY / SELECTED");
    if (model.compiled) return tr("READY");
    if (model.downloaded) return tr("DOWNLOADED / COMPILE");
    return tr("DOWNLOAD");
  }

  const overlay = window.PanelOverlay;
  if (!overlay) return;

  overlay._loadEgpuTab = async function () {
    if (!this._contentContainer) return;
    this._contentWrapper.className = "flex-1 overflow-y-auto p-3";
    this._contentContainer.className = "max-w-2xl mx-auto w-full";
    this._contentContainer.replaceChildren();

    const title = element("div", "hud-section-title mb-3", tr("eGPU BIG MODEL"));
    const root = element("div", "flex flex-col gap-3");
    this._contentContainer.append(title, root);

    let disposed = false;
    let shown = "";
    const refresh = async () => {
      if (disposed || !root.isConnected) return;
      try {
        const data = await window.Api.get("/api/egpu");
        const key = JSON.stringify(data);
        if (key !== shown) {
          shown = key;
          draw(data);
        }
      } catch (error) {
        root.textContent = `${tr("Failed to load eGPU status")}: ${error.message || error}`;
      }
      setTimeout(refresh, pollMs);
    };

    async function action(body) {
      await window.Api.post("/api/egpu", body);
      shown = "";
    }

    function draw(data) {
      const nodes = [];
      const summary = element("div", "card bg-base-200 p-3 flex flex-col gap-2");
      summary.appendChild(element("div", "font-semibold", stateText(data)));
      const active = data.active || {};
      summary.appendChild(element("div", "text-sm opacity-70",
        `${tr("Big Model")}: ${active.display_name || tr("No big model")}`));
      const progress = data.progress || {};
      if (progress.state && progress.state !== "idle") {
        const text = [progress.name || "", tr(progress.state), progress.progress != null ? `${progress.progress}%` : "",
          progress.error || progress.detail || ""]
          .filter(Boolean).join(" · ");
        summary.appendChild(element("div", "text-sm", text));
      }
      const summaryButtons = element("div", "flex flex-wrap gap-2");
      const enable = button(data.enabled ? "Disable eGPU Big Models" : "Enable eGPU Big Models",
        () => action({ action: "enabled", value: !data.enabled }), true);
      enable.disabled = !data.offroad;
      summaryButtons.appendChild(enable);
      const cancel = button("Cancel", () => action({ action: "cancel" }));
      cancel.disabled = !data.busy;
      summaryButtons.appendChild(cancel);
      const refreshList = button("Refresh Model List", () => action({ action: "refresh" }));
      refreshList.disabled = !data.offroad;
      summaryButtons.appendChild(refreshList);
      const clear = button("Clear Model Cache", async () => {
        if (confirm(tr("Delete downloaded and compiled models except the active model?"))) {
          await action({ action: "clear" });
        }
      });
      clear.disabled = !data.offroad || data.busy;
      summaryButtons.appendChild(clear);
      summary.appendChild(summaryButtons);
      nodes.push(summary);

      const models = data.models || [];
      if (!models.length) {
        nodes.push(element("div", "card bg-base-200 p-4 text-sm", tr("No models found. Refresh the model list.")));
      }
      for (const model of models) {
        const card = element("div", `card bg-base-200 p-3 border-l-4 ${model.active ? "border-success" : "border-transparent"}`);
        card.appendChild(element("div", "font-semibold", model.display_name || model.ref));
        card.appendChild(element("div", "text-xs opacity-70", `${model.short_name || model.ref.slice(0, 8)} · ${modelState(model)}`));
        const actions = element("div", "flex flex-wrap gap-2 mt-2");
        const choose = button(model.active ? "In use" : model.compiled ? "Use" :
          model.downloaded ? "Compile" : "Download",
          () => action({ action: "select", value: model.ref }), !model.active);
        choose.disabled = !data.offroad || model.active || data.busy;
        actions.appendChild(choose);
        if (model.downloaded || model.compiled) {
          const remove = button("Delete", async () => {
            if (confirm(`${tr("Delete")} ${model.display_name}?`)) await action({ action: "delete", value: model.ref });
          });
          remove.disabled = !data.offroad || data.busy;
          actions.appendChild(remove);
        }
        card.appendChild(actions);
        nodes.push(card);
      }
      root.replaceChildren(...nodes);
    }

    await refresh();
    this._egpuDispose = () => { disposed = true; };
  };
})();
