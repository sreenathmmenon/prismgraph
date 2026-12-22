// Shop / Proof view switch. Additive: it only toggles a class on <body>; no data or handler is changed.
// Both views share one design system. Shop is the calm storefront; Proof reveals every engineering read-out. The choice is remembered.
(function () {
  var KEY = "prismgraph.view";
  var saved = null;
  try { saved = localStorage.getItem(KEY); } catch (e) {}
  var fromUrl = new URLSearchParams(location.search).get("view");
  var mode = fromUrl === "proof" || fromUrl === "shop" ? fromUrl : (saved === "proof" ? "proof" : "shop");

  // Shop wording for the look shortcuts. Proof view keeps the original test labels. Queries are not changed.
  var SHOP_LABELS = {
    "Transparent Pastel Hybrid": "See-through pastels",
    "Hinglish Rose Gold": "Rose gold, soft round",
    "Keyhole Geometric": "Keyhole bridge",
    "Compare 2 Faces": "Same search, two faces",
    "Match Sample Photo": "Match a photo",
    "Impossible Brief": "Nothing matches",
    "Missing Rx Axis": "Incomplete prescription",
    "Guard Block Test": "Unsafe request",
    "Edge & Safety Tests \u25be": "Edge cases \u25be"
  };
  function relabel() {
    var nodes = document.querySelectorAll(".shortcut-btn, .hero summary");
    for (var i = 0; i < nodes.length; i++) {
      var n = nodes[i], now = n.textContent.trim();
      if (!n.dataset.proofLabel && SHOP_LABELS[now]) n.dataset.proofLabel = now;
      var proof = n.dataset.proofLabel;
      if (!proof) continue;
      var shop = SHOP_LABELS[proof];
      if (now !== proof && now !== shop) continue; // the page is showing a busy label; leave it alone
      n.textContent = mode === "shop" ? shop : proof;
      if (mode === "shop") n.title = n.title || proof; 
    }
  }

  function apply(next) {
    mode = next;
    // One design system for the whole site: the skin class is always on.
    // Proof mode only adds a class that reveals the engineering read-outs inside that same skin.
    document.body.classList.add("view-shop");
    document.body.classList.toggle("view-proof", mode === "proof");
    try { localStorage.setItem(KEY, mode); } catch (e) {}
    var btns = document.querySelectorAll(".view-switch button");
    for (var i = 0; i < btns.length; i++) btns[i].setAttribute("aria-pressed", String(btns[i].dataset.view === mode));
    relabel();
  }

  function build() {
    var nav = document.querySelector(".nav-links");
    if (!nav || nav.querySelector(".view-switch")) return apply(mode);
    var wrap = document.createElement("div");
    wrap.className = "view-switch";
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", "Page view");
    [["shop", "Shop", "Calm storefront view"], ["proof", "Proof", "Show every engineering read-out"]].forEach(function (d) {
      var b = document.createElement("button");
      b.type = "button"; b.dataset.view = d[0]; b.textContent = d[1]; b.title = d[2];
      b.addEventListener("click", function () { apply(d[0]); });
      wrap.appendChild(b);
    });
    nav.insertBefore(wrap, nav.firstChild);
    apply(mode);
  }
  // Marks <body> when the results grid holds no product cards, so Shop view can drop "verified" wording and the sort menu.
  function watchGrid() {
    var grid = document.getElementById("results-grid");
    if (!grid || !window.MutationObserver) return;
    var mark = function () { document.body.classList.toggle("no-frames", !grid.querySelector(".product-card")); };
    new MutationObserver(mark).observe(grid, { childList: true });
    mark();
  }
  function start() { build(); watchGrid(); }
  if (document.body) start(); else document.addEventListener("DOMContentLoaded", start);
})();
