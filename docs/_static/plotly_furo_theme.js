/* Synchronise all Plotly figures on a Furo docs page with Light / Dark mode. */
(function () {
  'use strict';

  var DARK_PALETTE = {
    ink: '#e5e7eb',
    axis: '#9ca3af',
    grid: 'rgba(255, 255, 255, 0.10)',
    hoverBg: '#1f2937',
    hoverBorder: '#4b5563',
    hoverText: '#f3f4f6',
    annotBg: 'rgba(24, 25, 27, 0.84)',
    menuBg: 'rgba(148, 163, 184, 0.18)',
    menuBorder: 'rgba(148, 163, 184, 0.45)',
    shapeLine: '#cbd5e1',
  };

  var LIGHT_PALETTE = {
    ink: '#111827',
    axis: '#111827',
    grid: 'rgba(17, 24, 39, 0.08)',
    hoverBg: '#ffffff',
    hoverBorder: '#94a3b8',
    hoverText: '#111827',
    annotBg: 'rgba(255, 255, 255, 0.84)',
    menuBg: 'rgba(148, 163, 184, 0.14)',
    menuBorder: 'rgba(148, 163, 184, 0.45)',
    shapeLine: '#334155',
  };

  function isDarkMode() {
    var theme = document.body && document.body.dataset ? document.body.dataset.theme : 'auto';
    if (theme === 'dark') return true;
    if (theme === 'light') return false;
    return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  }

  function applyThemeToPlot(gd, dark) {
    if (!gd || !gd._fullLayout || typeof window.Plotly === 'undefined') return;
    var p = dark ? DARK_PALETTE : LIGHT_PALETTE;
    var relayout = {
      'font.color': p.ink,
      'hoverlabel.bgcolor': p.hoverBg,
      'hoverlabel.bordercolor': p.hoverBorder,
      'hoverlabel.font.color': p.hoverText,
    };

    var layoutKeys = Object.keys(gd.layout || {});
    for (var i = 0; i < layoutKeys.length; i++) {
      var k = layoutKeys[i];
      if (/^[xy]axis\d*$/.test(k)) {
        relayout[k + '.linecolor'] = p.axis;
        relayout[k + '.tickcolor'] = p.axis;
        relayout[k + '.gridcolor'] = p.grid;
      }
    }

    var annotations = (gd.layout && gd.layout.annotations) || [];
    for (var a = 0; a < annotations.length; a++) {
      var ann = annotations[a];
      if (ann && ann.bgcolor && ann.bgcolor !== 'rgba(0,0,0,0)') {
        relayout['annotations[' + a + '].bgcolor'] = p.annotBg;
      }
      if (ann && ann.arrowcolor && (ann.arrowcolor === '#111827' || ann.arrowcolor === '#e5e7eb' || ann.arrowcolor === 'black')) {
        relayout['annotations[' + a + '].arrowcolor'] = p.ink;
      }
    }

    var shapes = (gd.layout && gd.layout.shapes) || [];
    for (var s = 0; s < shapes.length; s++) {
      var sh = shapes[s];
      var lc = sh && sh.line && sh.line.color;
      if (lc === '#111827' || lc === '#e5e7eb' || lc === '#334155' || lc === '#cbd5e1' || lc === 'black') {
        relayout['shapes[' + s + '].line.color'] = p.shapeLine;
      }
    }

    var menus = (gd.layout && gd.layout.updatemenus) || [];
    for (var m = 0; m < menus.length; m++) {
      relayout['updatemenus[' + m + '].bgcolor'] = p.menuBg;
      relayout['updatemenus[' + m + '].bordercolor'] = p.menuBorder;
      relayout['updatemenus[' + m + '].font.color'] = p.ink;
    }

    window.Plotly.relayout(gd, relayout);

    var data = gd.data || [];
    var inkLineIdx = [];
    var inkMarkerBorderIdx = [];
    for (var t = 0; t < data.length; t++) {
      var tr = data[t];
      if (tr && tr.meta && tr.meta.ink) {
        inkLineIdx.push(t);
      }
      if (tr && tr.meta && tr.meta.ink_marker_border) {
        inkMarkerBorderIdx.push(t);
      }
    }
    if (inkLineIdx.length > 0) {
      window.Plotly.restyle(gd, { 'line.color': p.ink }, inkLineIdx);
    }
    if (inkMarkerBorderIdx.length > 0) {
      window.Plotly.restyle(gd, { 'marker.line.color': p.ink }, inkMarkerBorderIdx);
    }
  }

  function syncAll() {
    var dark = isDarkMode();
    var plots = document.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < plots.length; i++) {
      applyThemeToPlot(plots[i], dark);
    }
  }

  function init() {
    syncAll();
    if (document.body && typeof MutationObserver !== 'undefined') {
      var observer = new MutationObserver(function () {
        syncAll();
      });
      observer.observe(document.body, { attributes: true, attributeFilter: ['data-theme'] });
    }
    if (window.matchMedia) {
      var mq = window.matchMedia('(prefers-color-scheme: dark)');
      if (mq.addEventListener) {
        mq.addEventListener('change', syncAll);
      } else if (mq.addListener) {
        mq.addListener(syncAll);
      }
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
