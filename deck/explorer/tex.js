// LaTeX for the DoA Explorer: the algorithm deck's strings mix text and $math$ (written for matplotlib's usetex).
// Math goes to KaTeX; the text-mode macros the deck uses (\textbf \emph \texttt \small \% \, \  \quad) become HTML.
// An equation KaTeX cannot parse shows in red (class katex-error): deck/explorer/selftest.py counts them.
"use strict";
const Tex = (() => {
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const MACROS = { "\\bm": "\\boldsymbol" };
  function textPart(s) {
    let h = esc(s);
    h = h.replace(/\\textbf\{([^{}]*)\}/g, "<b>$1</b>").replace(/\\emph\{([^{}]*)\}/g, "<i>$1</i>")
         .replace(/\\texttt\{([^{}]*)\}/g, "<code>$1</code>").replace(/\\small\s?/g, "")
         .replace(/\\%/g, "%").replace(/\\quad/g, " ").replace(/\\,/g, " ").replace(/\\ /g, " ")
         .replace(/~/g, " ").replace(/``/g, "“").replace(/''/g, "”");
    return h;
  }
  function math(m, display) {
    try {
      return katex.renderToString(m, { throwOnError: false, displayMode: display, macros: MACROS, strict: "ignore" });
    } catch (e) {
      return `<span class="katex-error">${esc(m)}</span>`;
    }
  }
  // html(s): a mixed string; display: a lone $...$ equation with \displaystyle is set as a display equation
  function html(s, display = false) {
    if (s == null) return "";
    s = String(s);
    const parts = s.split(/(\$[^$]*\$)/g);
    if (display && parts.length === 3 && !parts[0].trim() && !parts[2].trim())
      return math(parts[1].slice(1, -1), true);
    return parts.map(p => p.startsWith("$") && p.endsWith("$") && p.length > 1 ? math(p.slice(1, -1), false)
                                                                             : textPart(p)).join("");
  }
  // sym(t): a bare symbol (the legend's tex field, no $)
  const sym = t => math(t, false);
  return { html, sym, esc };
})();
