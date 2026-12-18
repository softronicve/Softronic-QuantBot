"use strict";

(() => {
  const names = {
    v1: "V1.0", v2: "V2.0", "v2.1": "V2.1", "v2.2": "V2.2",
    long025: "LONG 0.25%", long050: "LONG 0.50%",
  };
  const root = $("comparison-body");
  const status = $("comparison-date");
  const percent = value => isNumber(value) ? signed(value * 100) + "%" : "—";
  const numeric = (text, value) => el("td", { class: "num " + tone(value), text });
  let previous = "";
  let expanded = null;

  function table(headers, rows) {
    const headings = headers.map((text, index) =>
      el("th", { scope: "col", class: index ? "num" : "", text }));
    return el("div", { class: "scroll", tabindex: "0" },
      el("table", {}, el("thead", {}, el("tr", {}, headings)), el("tbody", {}, rows)));
  }

  function detail(account) {
    const positions = account.positions || [];
    const trades = account.trades || [];
    const symbol = row => el("td", { text: row.symbol + (row.side === 1 ? " LONG" : " SHORT") });
    const content = el("div", { class: "cmp-detail" });
    content.append(el("h3", { text: "Open positions · " + positions.length }));
    if (positions.length) {
      content.append(table(["Contract", "Opened", "Quantity", "Entry", "Last close", "Stop", "P&L · USDT"],
        positions.map(p => el("tr", {}, symbol(p), numeric(p.opened), numeric(units(p.quantity)),
          numeric(price(p.entry)), numeric(price(p.mark)), numeric(price(p.stop)), numeric(signed(p.pnl), p.pnl)))));
    }
    content.append(el("h3", { text: "Closed trades · " + trades.length }));
    if (trades.length) {
      content.append(table(["Contract", "Opened", "Closed", "Entry", "Exit", "Reason", "Net · USDT"],
        trades.slice().reverse().map(t => el("tr", {}, symbol(t), numeric(t.opened.slice(0, 10)),
          numeric(t.closed.slice(0, 10)), numeric(price(t.entry)), numeric(price(t.exit)),
          numeric(t.reason), numeric(signed(t.pnl), t.pnl)))));
    }
    return content;
  }

  function render(data) {
    const waiting = data.accounts.every(a => a.status === "waiting");
    status.textContent = waiting ? "Waiting for the first closed candle · " + data.accounts[0].start :
      "Since " + data.accounts[0].start + " · Through " + data.through + " UTC";
    const rows = [];
    for (const account of data.accounts) {
      const id = account.version;
      const pending = account.status === "waiting";
      const gain = account.equity - data.initial;
      const button = el("button", { type: "button", class: "cmp-toggle", text: names[id],
        "aria-expanded": String(expanded === id), disabled: pending });
      button.addEventListener("click", () => {
        expanded = expanded === id ? null : id;
        render(data);
        root.querySelectorAll(".cmp-toggle")[data.accounts.indexOf(account)].focus({preventScroll: true});
      });
      rows.push(el("tr", {}, el("td", {}, button), numeric(number(account.equity)),
        numeric(pending ? "—" : signed(gain), gain), numeric(pending ? "—" : percent(gain / data.initial), gain),
        numeric(percent(account.current_dd), account.current_dd), numeric(percent(account.drawdown), account.drawdown),
        numeric(account.closed ?? "—"), numeric(account.active ?? "—")));
    }
    replace(root, table(["Account", "Equity · USDT", "P&L · USDT", "Return", "Drawdown", "Max drawdown",
      "Closed trades", "Open positions"], rows),
      expanded && !waiting ? detail(data.accounts.find(a => a.version === expanded)) : null,
      el("p", { class: "explain", text: "10,000 USDT per account · 0.30% per side · Funding estimated at zero." +
        (waiting ? "" : " Select an account to inspect positions and trades.") }));
  }

  async function refresh() {
    try {
      const response = await fetch("/api/comparison", { cache: "no-store" });
      if (!response.ok) throw new Error();
      const raw = await response.text();
      if (raw !== previous) render(JSON.parse(raw));
      previous = raw;
    } catch {
      previous = "";
      status.textContent = "Comparison unavailable · Check the DRY_RUN comparison worker.";
      replace(root);
    } finally {
      setTimeout(refresh, 60000);
    }
  }
  refresh();
})();
