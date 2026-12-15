/* ReScene project page: behaviour (no dependencies).
   Without this script every case, edit and table is shown stacked with native video controls. */
(function () {
  "use strict";
  var doc = document;
  var FPS = 16, LAST_FRAME = 80;
  var reduce = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function $(sel, root) { return (root || doc).querySelector(sel); }
  function $$(sel, root) { return Array.prototype.slice.call((root || doc).querySelectorAll(sel)); }
  function pad(n) { return (n < 10 ? "0" : "") + n; }
  function play(v) { if (!v.paused) return; var p = v.play(); if (p && p.catch) p.catch(function () {}); }
  function pause(v) { if (!v.paused) v.pause(); }
  function setCurrent(el, on) { if (on) el.setAttribute("aria-current", "true"); else el.removeAttribute("aria-current"); }
  function setHash(id) { try { history.replaceState(null, "", "#" + id); } catch (e) {} }
  function centerIn(box, el) {
    if (!box || !el || box.scrollWidth <= box.clientWidth) return;
    box.scrollLeft += el.getBoundingClientRect().left - box.getBoundingClientRect().left - (box.clientWidth - el.offsetWidth) / 2;
  }

  /* ---------- clips play while they are on screen; a clip paused by hand stays paused ---------- */
  var held = reduce;                       // "Pause videos" switch
  var autos = $$("video.auto");
  function sync(v) {
    if (v._vis && !held && !v._userPaused) play(v);
    else if (!v._vis || held) pause(v);
  }
  autos.forEach(function (v) {
    function touched() { v._touch = Date.now(); }
    ["pointerdown", "pointerup", "click", "keydown"].forEach(function (n) { v.addEventListener(n, touched); });
    function byHand() { return Date.now() - (v._touch || 0) < 800; }
    v.addEventListener("pause", function () { if (byHand()) v._userPaused = true; });
    v.addEventListener("play", function () { if (byHand()) v._userPaused = false; });
  });
  if ("IntersectionObserver" in window) {
    var clipIo = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        e.target._vis = e.isIntersecting && e.intersectionRatio >= 0.5;
        sync(e.target);
      });
    }, { threshold: [0, 0.5, 1] });
    autos.forEach(function (v) { clipIo.observe(v); });
  }

  var pauseBtn = $("#pause-all");
  if (pauseBtn) {
    var pauseText = $(".pa-t", pauseBtn);
    pauseBtn.hidden = false;
    var paint = function () {
      var label = held ? "Play videos" : "Pause videos";
      pauseBtn.classList.toggle("is-paused", held);
      pauseBtn.setAttribute("aria-label", label);
      if (pauseText) pauseText.textContent = label;
    };
    pauseBtn.addEventListener("click", function () {
      held = !held;
      if (held) $$("video").forEach(pause);
      else autos.forEach(function (v) { v._userPaused = false; sync(v); });
      paint();
    });
    paint();
  }

  /* ---------- comparison clips: the caption of the shot that is playing is marked ---------- */
  $$("video[data-caps]").forEach(function (v) {
    var list = doc.getElementById(v.getAttribute("data-caps"));
    if (!list) return;
    var items = $$("li", list).map(function (li) {
      return { el: li, a: +li.getAttribute("data-a"), b: +li.getAttribute("data-b") };
    });
    var cur = -2, raf = 0;
    function mark() {
      var f = Math.min(LAST_FRAME, Math.floor(v.currentTime * FPS + 1e-3)), k = -1;
      for (var i = 0; i < items.length; i++) { if (f >= items[i].a && f <= items[i].b) { k = i; break; } }
      if (k === cur) return;
      cur = k;
      items.forEach(function (it, j) { it.el.classList.toggle("on", j === k); });
    }
    function loop() { mark(); raf = window.requestAnimationFrame(loop); }
    v.addEventListener("play", function () { window.cancelAnimationFrame(raf); loop(); });
    v.addEventListener("pause", function () { window.cancelAnimationFrame(raf); mark(); });
    v.addEventListener("seeked", mark);
    mark();
  });

  /* ---------- comparison: one case at a time ---------- */
  var cmp = $("#cmp");
  var cases = cmp ? $$(".case", cmp) : [];
  var sheet = $$("#cmp-dots button");
  var cur = 0;
  function showCase(i, keepHash) {
    if (!cases.length) return;
    cur = (i + cases.length) % cases.length;
    cases.forEach(function (c, k) {
      c.classList.toggle("on", k === cur);
      if (k !== cur) $$("video", c).forEach(pause);
    });
    sheet.forEach(function (b, k) { setCurrent(b, k === cur); });
    var c = cases[cur], n = pad(cur + 1);
    var el;
    if ((el = $("#cmp-n"))) el.textContent = "Case " + n;
    if ((el = $("#cmp-meta"))) el.textContent = c.getAttribute("data-meta") || "";
    if ((el = $("#cmp-count"))) el.textContent = n + " / " + pad(cases.length);
    if (!keepHash) setHash(c.id);
  }
  if (cases.length) {
    var prev = $("#cmp-prev"), next = $("#cmp-next");
    if (prev) prev.addEventListener("click", function () { showCase(cur - 1); });
    if (next) next.addEventListener("click", function () { showCase(cur + 1); });
    sheet.forEach(function (b, k) { b.addEventListener("click", function () { showCase(k); }); });
    cmp.addEventListener("keydown", function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey || (e.target.closest && e.target.closest("video"))) return;
      if (e.key === "ArrowLeft") { showCase(cur - 1); e.preventDefault(); }
      if (e.key === "ArrowRight") { showCase(cur + 1); e.preventDefault(); }
    });
  }

  /* ---------- tabs (results) ---------- */
  $$(".tabs").forEach(function (bar) {
    var tabs = $$(".tab", bar);
    function select(t, focus) {
      tabs.forEach(function (x) {
        var on = x === t, panel = doc.getElementById(x.getAttribute("aria-controls"));
        x.setAttribute("aria-selected", on ? "true" : "false");
        x.tabIndex = on ? 0 : -1;
        if (panel) { panel.classList.toggle("on", on); if (!on) $$("video", panel).forEach(pause); }
      });
      if (focus) t.focus();
    }
    tabs.forEach(function (t, k) {
      t._select = function () { select(t); };
      t.addEventListener("click", function () { select(t); });
      t.addEventListener("keydown", function (e) {
        var to = e.key === "ArrowRight" ? k + 1 : e.key === "ArrowLeft" ? k - 1 : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : null;
        if (to === null) return;
        select(tabs[(to + tabs.length) % tabs.length], true);
        e.preventDefault();
      });
    });
  });

  /* ---------- editing: one edit at a time in each of the three groups ---------- */
  function showEdit(code, keepHash) {
    var card = doc.getElementById(code);
    var group = card && card.closest(".egroup");
    if (!group) return false;
    var cards = $$(".ecard", group);
    cards.forEach(function (c) {
      c.classList.toggle("on", c === card);
      if (c !== card) $$("video", c).forEach(pause);
    });
    $$(".dots button", group).forEach(function (b) { setCurrent(b, b.getAttribute("data-edit") === code); });
    var count = $(".ctl-n", group);
    if (count) count.textContent = pad(cards.indexOf(card) + 1) + " / " + pad(cards.length);
    if (!keepHash) setHash(code);
    return true;
  }
  $$(".egroup").forEach(function (group) {
    var cards = $$(".ecard", group);
    function step(d) {
      var k = cards.indexOf($(".ecard.on", group));
      showEdit(cards[(k + d + cards.length) % cards.length].id);
    }
    $$(".dots button", group).forEach(function (b) {
      b.addEventListener("click", function () { showEdit(b.getAttribute("data-edit")); });
    });
    $$(".ctl-b", group).forEach(function (b) {
      b.addEventListener("click", function () { step(+b.getAttribute("data-step")); });
    });
    group.addEventListener("keydown", function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey || (e.target.closest && e.target.closest("video"))) return;
      if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
      if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
    });
  });

  /* ---------- editing: the guidance clip follows the clip above it ---------- */
  $$("video.follow").forEach(function (g) {
    var card = g.closest(".ecard"), m = card && $("video.main", card);
    if (!m) return;
    g.controls = false;
    function align() {
      if (Math.abs(g.currentTime - m.currentTime) > 0.15) { try { g.currentTime = m.currentTime; } catch (e) {} }
    }
    m.addEventListener("play", function () { align(); play(g); });
    m.addEventListener("pause", function () { pause(g); align(); });
    m.addEventListener("seeked", align);
    m.addEventListener("timeupdate", function () { if (m.paused) return; if (g.paused) play(g); align(); });
    m.addEventListener("ratechange", function () { g.playbackRate = m.playbackRate; });
    g.addEventListener("click", function () {
      if (m.paused) { m._userPaused = false; play(m); } else { m._userPaused = true; pause(m); }
    });
  });

  /* ---------- links such as #case07 or #C03 open that item ---------- */
  function route() {
    var id = "";
    try { id = decodeURIComponent((location.hash || "").slice(1)); } catch (e) {}
    var m = /^case(\d\d)$/.exec(id);
    if (m && cases[+m[1] - 1]) {
      showCase(+m[1] - 1, true);
      cmp.scrollIntoView();
    } else if (/^[ACP]\d\d$/.test(id) && showEdit(id, true)) {
      var group = doc.getElementById(id).closest(".egroup");
      (group.closest(".lane") || group).scrollIntoView();
    }
  }
  window.addEventListener("hashchange", route);
  route();

  /* ---------- demo video: a click starts it with sound, then the native controls take over ---------- */
  var reel = $("#reel"), reelPlay = $("#reel-play"), reelVideo = reel && $("video", reel);
  if (reelVideo && reelPlay) {
    reelVideo.controls = false;
    reelPlay.hidden = false;
    reelPlay.addEventListener("click", function () {
      reel.classList.add("playing");
      reelVideo.controls = true;
      play(reelVideo);
      try { reelVideo.focus({ preventScroll: true }); } catch (e) {}
    });
  }

  /* ---------- top bar: the section on screen is marked ---------- */
  var nav = $(".bar-nav"), links = nav ? $$("a", nav) : [];
  if (links.length) {
    var secs = links.map(function (a) { return doc.getElementById(a.getAttribute("href").slice(1)); });
    var now = null, queued = false;
    var spy = function () {
      queued = false;
      var line = window.innerHeight * 0.4, hit = null;
      secs.forEach(function (sec, k) { if (sec && sec.getBoundingClientRect().top <= line) hit = links[k]; });
      if (hit === now) return;
      now = hit;
      links.forEach(function (a) { setCurrent(a, a === hit); });
      if (hit) centerIn(nav, hit);
    };
    var ask = function () { if (!queued) { queued = true; window.requestAnimationFrame(spy); } };
    window.addEventListener("scroll", ask, { passive: true });
    window.addEventListener("resize", ask);
    spy();
  }

  /* ---------- BibTeX: copy, or select the text where the clipboard is refused ---------- */
  var bib = $("#bib"), copy = $("#bib-copy");
  if (bib && copy) {
    copy.hidden = false;
    var copyText = $("span", copy) || copy;
    var flash = function (t) {
      copyText.textContent = t;
      copy.classList.add("done");
      window.setTimeout(function () { copyText.textContent = "Copy"; copy.classList.remove("done"); }, 1800);
    };
    var select = function () {
      var r = doc.createRange();
      r.selectNodeContents(bib);
      var s = window.getSelection();
      s.removeAllRanges();
      s.addRange(r);
      flash("Selected");
    };
    copy.addEventListener("click", function () {
      var p = navigator.clipboard && navigator.clipboard.writeText ? navigator.clipboard.writeText(bib.textContent) : null;
      if (p && p.then) p.then(function () { flash("Copied"); }, select); else select();
    });
  }
})();
