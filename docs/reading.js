/* global papers, bibtex */
'use strict';

// A topic is a literature. A path is an editorial comparison across literatures.
// The order in a path is a reading suggestion, not a claim that one work cites another.
const topics = {
  verify: ['Scoring forecasts', '#3449a0', 'How much room is there to improve? Compare the conditional law given the published forecast with the law given all the inputs a correction can use.'],
  encompass: ['Forecast encompassing', '#664292', 'Can a rival improve the first forecast in combination? Specify the loss and the class of combinations before interpreting a test.'],
  adjust: ['Forecast adjustment', '#994467', 'An analyst, local weather station or recent run of errors may supply a useful correction. Keep the original forecast for a paired test.'],
  combine: ['Combination and coherence', '#a04726', 'Pooling uses several forecasts. Reconciliation adds constraints on their joint values. Both can operate on the outputs of separately owned models.'],
  calibrate: ['Probability calibration', '#926008', 'A fixed transformation can correct the numerical meaning of a score. It cannot distinguish two cases that received the same score.'],
  distribution: ['Predictive distributions', '#357043', 'Can a forecast archive supply an entire distribution, or adjust a distribution already on offer? Check both concentration and frequencies on new cases.'],
  repair: ['Auditing and repair', '#007268', 'A subgroup auditor can return information lost at the forecast interface. Recheck earlier groups after a repair to an overlapping group.'],
  conformal: ['Conformal prediction', '#196783', 'Specify whether coverage averages over a calibration sample, a population or a sequence. Compare the size and usefulness of sets under the same guarantee.'],
  online: ['Sequential calibration', '#485498', 'Distinguish the ordering of successive errors from their pooled distribution. Both the cost of recalibration and the timing of the evaluation matter.'],
  point: ['Point outliers', '#7b428e', 'Specify the reference population and the target. An unusual value, an unobserved error and a cause of failure require different evidence.'],
  detect: ['Sequential alarms', '#a73c42', 'Will an alarm still help after several observations? Match the false-alarm constraint, persistence of the alternative and cost of delay to the decision.']
};

const paths = {
  information: ['What did the other statistician know?',
    'Compare two forecasts, then condition on the first. An apparent advantage may disappear once the first forecast is recalibrated. Allen and colleagues quantify the information still available from an extra variable.',
    'degroot1983 fair1990 brocker2009 holzmann2014 strahl2017 allen2023'],
  relabel: ['Can a fixed remapping help?',
    'A constant probability equal to the base rate passes an ordinary calibration check. Decompose the score, ask what a remapping could recover, then measure how often estimating that map helps on new cases.',
    'brier1950 murphy1973 platt1999 blasiok2023 manokhin2026'],
  loss: ['Can the wrapper predict the model’s mistakes?',
    'An auditor who sees more than the published probability can test a stronger claim. Gollakota and colleagues connect predicting loss before the label arrives to finding a calibration error.',
    'blasiok2023 hebertjohnson2018 kim2019 dwork2021 gollakota2025'],
  alarm: ['When should an alarm remember the past?',
    'Hold the healthy law fixed. A persistent shift rewards accumulation. Changing the objective to detection on the first affected reading can make a memoryless test optimal. The last two papers make the scoring consequences explicit.',
    'page1954 moustakides1986 moustakides2014 lavin2015 kim2022'],
  tails: ['What does a one per cent flag mean?',
    'A tail probability needs a reference population and an ordering of observations. Compare a model-defined region, a change of coordinates and a calibrated rarity score. Then test what the one-dimensional PIT histogram misses.',
    'davies1993 lelan2021 hyndman2026 siffer2017 diebold1998'],
  coverage: ['How much does coverage buy?',
    'A fixed residual quantile and a feedback controller answer different questions. Compare marginal coverage, variation in width, conditional coverage limits and clustering of misses.',
    'lei2018 romano2019 barber2021 gibbs2021 christoffersen1998'],
  labels: ['Can we evaluate a detector without labels?',
    'Fix a reference measure and a density level to score a set. A ranking needs a family of sets. If the actual target is an incident, examine what the benchmark labels and the scoring rule reward.',
    'davies1993 meng2025 goix2016 lelan2021 wu2023 kim2022'],
  interventions: ['What can be learned after seeing the point?',
    'A large innovation can propagate. A latent error can be inferred from observed data. Follow these two ideas to joint model fitting and the stronger assumptions behind assigning a cause.',
    'fox1972 chaloner1988 chen1993 budhathoki2022'],
  correction: ['Should the analyst override the forecast?',
    'Regress the outcome jointly on the initial forecast and its revisions. A break can justify an intercept change. Large collections of judgmental adjustments let us test how often overrides earn their keep.',
    'mincer1969 clements1996 patton2012 fildes2009 fildes2025 giacomini2006'],
  weather: ['What does a local forecast office add?',
    'Local observations and model archives support a second statistical fit. Jobst and colleagues isolate the gain from retaining past errors of a seasonal postprocessor. Compare ordered regression on a single number. A single input puts a ceiling on attainable resolution.',
    'glahn1972 gneiting2005 jobst2024 henzi2021 walz2024 allen2023'],
  sample: ['How much calibration data is enough?',
    'Start with two parameters. Relax the shape restriction, vary the calibration sample size, then consider smaller or hybrid corrections. Always include the identity map in the comparison.',
    'platt1999 zadrozny2002 niculescumizil2005 guo2017 kull2017 kumar2019'],
  densities: ['Does a flat PIT histogram settle the matter?',
    'Compare frequency checks pooled over cases with checks conditional on the distribution issued. Epidemic forecasts illustrate how to fit a recalibrator from an archive. Reusing the same archive matters for independence.',
    'gneiting2007b kuleshov2018 song2019 rumack2022 vovk2020 diebold1998'],
  change: ['What survives drift or dependence?',
    'Known covariate shift, dependence under mixing assumptions and unrestricted error feedback require different arguments. Check exactly which frequency is controlled before comparing operating costs.',
    'tibshirani2019 barber2023 xu2021 gibbs2021 siffer2017'],
  monitor: ['Is online recalibration worth its cost?',
    'Long-run calibration is possible in surprisingly hostile environments. A regret bound compares the price of enforcing it with leaving the forecast alone. Sequential score tests address a further question about evidence for improvement.',
    'dawid1982 foster1998 okoroafor2024 deshpande2025 henzi2022'],
  rival: ['Does a competing forecast add anything?',
    'A rival can help in combination even if it loses alone. Compare tests for point, quantile and distribution forecasts with practical methods for fitting combinations on held-out predictions.',
    'fair1990 giacomini2005 coroneo2024 gneiting2013 bates1969 wolpert1992 breiman1996'],
  sums: ['What if the forecasts must add up?',
    'A known hierarchy gives the postprocessor a constraint. Estimate how errors co-move before projecting. With distributions, check which scoring rules still compare the original and reconciled reports fairly.',
    'hyndman2011 wickramasuriya2019 panagiotelis2023'],
  purpose: ['Did the decision maker change the loss?',
    'Apparent bias can be rational under unequal costs. Ask which losses reverse a comparison, which actions matter to a user, and when a reusable prediction can support many downstream decisions.',
    'elliott2005 patton2007 ehm2016 gneiting2007 zhao2021 gopalan2022'],
  patch: ['Which residuals should be fitted again?',
    'Start with errors predictable from a subgroup. A local patch can disturb another group. Compare iterative repair with a regression scheme that learns within each prediction level.',
    'hebertjohnson2018 kim2019 globusharris2022 globusharris2023 allen2023'],
  stream: ['How should a telemetry alarm be tested?',
    'Freeze the raw forecasts. Compare a fitted tail threshold and a dynamic rule on the same errors. Then change the scoring convention and check whether a random alarm benefits too.',
    'siffer2017 hundman2018 lavin2015 kim2022 wu2023']
};

const $ = selector => document.querySelector(selector);
const mapView = !!$('.map');
const filter = $('#filter'), query = $('#query'), results = $('#papers'), dialog = $('dialog');
const index = new Map(papers.map(p => [p.id, p]));
const first = p => p.authors.split(',')[0];
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const normalize = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '')
  .replace(/ł/g, 'l').replace(/ø/g, 'o').replace(/[\s–—-]+/g, '');
const entries = papers.map(p => [p, normalize([...Object.values(p), topics[p.group][0]].join(' '))]);
const pathsFor = p => Object.keys(paths).filter(k => paths[k][2].split(' ').includes(p.id));
let shown = [];

function citation(p, popup) {
  const authors = p.authors.split(' and ').map(esc).join(' · ');
  const venue = esc(p.venue) + (p.volume ? ' <b>' + p.volume + '</b>' : '')
    + (p.pages ? ', ' + esc(p.pages.replace(/--/g, '–')) : '');
  const other = popup ? './bibliography.html#' + p.id : './map.html#' + p.id;
  const links = ['<a href="' + esc(p.url) + '">Source ↗</a>'];
  if (p.doi && !p.url.startsWith('https://doi.org/')) {
    links.push('<a href="https://doi.org/' + esc(encodeURI(p.doi)) + '">DOI</a>');
  }
  if (p.correction) links.push('<a href="https://doi.org/' + p.correction + '">Correction</a>');
  links.push('<a href="' + other + '">' + (popup ? 'Bibliography' : 'Map') + '</a>');
  const heading = popup ? '<h2 id="paper-title">' : '<h3>';
  return '<div class="work">' +
    '<p class="kicker">' + p.year + '  ·  ' + esc(p.short) + '</p>' +
    heading + '<a href="' + esc(p.url) + '">' + esc(p.title) + '</a>' + (popup ? '</h2>' : '</h3>') +
    '<p class="meta">' + authors + '<br><i>' + venue + '</i></p>' +
    '<p>' + esc(p.note) + '</p>' +
    '<div class="links">' + links.join('') + '<button data-key="' + p.id + '">BibTeX ↓</button></div>' +
    '</div>';
}

function dot(p) {
  const label = first(p);
  return '<a class="dot" href="#' + p.id + '" aria-haspopup="dialog" title="' +
    esc(p.short + ' · ' + p.title) + '" aria-label="' + esc(label + ' ' + p.year + ', ' + p.title) +
    '"><time>' + p.year + '</time><i></i><span>' + esc(label) + '</span></a>';
}

// A second, cross-topic relation overlays the chronological rows. On touch
// devices the same paths are listed by name inside the paper dialog.
function highlight(dot) {
  const p = dot && index.get(dot.hash.slice(1));
  const ids = new Set(p ? pathsFor(p).flatMap(k => paths[k][2].split(' ')) : []);
  for (const node of results.querySelectorAll('.dot')) {
    node.classList.toggle('related', !!p && node !== dot && ids.has(node.hash.slice(1)));
    node.classList.toggle('selected', node === dot);
  }
}

function render() {
  const key = filter.value;
  const path = mapView && key ? paths[key] : null;
  const terms = query.value.trim().split(/\s+/).map(normalize);
  const matches = new Set(entries.filter(([, text]) => terms.every(t => text.includes(t))).map(([p]) => p));
  $('#route').innerHTML = path ? '<p>' + esc(path[1]) + '</p>' : '';
  if (path) {
    shown = path[2].split(' ').map(id => index.get(id)).filter(p => matches.has(p));
    results.innerHTML = '<ol class="journey">' + shown.map(p =>
      '<li style="--ink:' + topics[p.group][1] + '"><a href="#' + p.id + '" aria-haspopup="dialog">' +
      '<strong>' + esc(first(p)) + ' (' + p.year + ')</strong> · ' + esc(p.short) + '</a>' +
      '<p>' + esc(p.note) + '</p></li>').join('') + '</ol>';
  } else {
    shown = papers.filter(p => (mapView || !key || p.group === key) && matches.has(p));
    results.innerHTML = Object.entries(topics).map(([id, [label, ink, question]]) => {
      const row = shown.filter(p => p.group === id);
      if (!row.length) return '';
      const body = mapView
        ? '<h2><a href="./bibliography.html?topic=' + id + '">' + label + '</a></h2>' +
          '<div class="track">' + row.map(dot).join('') + '</div>'
        : '<h2>' + label + '</h2><p class="question">' + esc(question) + '</p>' +
          row.map(p => '<article id="' + p.id + '">' + citation(p, false) + '</article>').join('');
      return '<section class="strand" style="--ink:' + ink + '">' + body + '</section>';
    }).join('');
  }
  $('#count').textContent = shown.length ? shown.length + ' of ' + papers.length +
    ' papers' + (mapView ? (path ? ' · Suggested reading order' : ' · Select a topic name for its bibliography') : '') :
    'No papers match. Try a shorter search or reset the filters.';
  if (!mapView) $('#save').disabled = !shown.length;
}

function paperDialog(p) {
  const related = pathsFor(p).map(k =>
    '<li><a href="?path=' + k + '">' + esc(paths[k][0]) + '</a></li>').join('');
  dialog.style.setProperty('--ink', topics[p.group][1]);
  dialog.querySelector('section').innerHTML = citation(p, true) +
    '<h3>Reading paths</h3><ul>' + related + '</ul>';
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}

function download(list) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bibtex(list)], {type: 'application/x-bibtex;charset=utf-8'}));
  a.download = (list.length === 1 ? list[0].id : 'postprocessing') + '.bib';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

const param = mapView ? 'path' : 'topic';
const choices = mapView ? paths : topics;
filter.add(new Option(mapView ? 'All research areas' : 'All topics', ''));
for (const [key, [label]] of Object.entries(choices)) filter.add(new Option(label, key));
$('.tools').hidden = false;

function restore() {
  const url = new URL(location.href);
  filter.value = url.searchParams.get(param) || '';
  if (filter.selectedIndex < 0) filter.value = '';
  query.value = url.searchParams.get('q') || '';
  render();
  const p = index.get(url.hash.slice(1));
  if (mapView) {
    if (p) paperDialog(p);
    else if (dialog.open) dialog.close();
  } else if (p) {
    document.getElementById(p.id)?.scrollIntoView();
  }
}

function change() {
  const url = new URL(location.href);
  url.hash = '';
  for (const [name, value] of [[param, filter.value], ['q', query.value]]) {
    if (value) url.searchParams.set(name, value);
    else url.searchParams.delete(name);
  }
  history.replaceState(null, '', url);
  render();
}

filter.addEventListener('change', change);
query.addEventListener('input', change);
$('#reset').addEventListener('click', () => { filter.value = query.value = ''; change(); });
document.addEventListener('click', event => {
  const key = event.target.dataset.key;
  if (index.has(key)) download([index.get(key)]);
});
if (mapView) {
  for (const type of ['mouseover', 'focusin']) {
    results.addEventListener(type, event => highlight(event.target.closest('.dot')));
  }
  for (const type of ['mouseleave', 'focusout']) {
    results.addEventListener(type, () => highlight(null));
  }
  dialog.addEventListener('close', () => {
    if (location.hash) history.replaceState(null, '', location.pathname + location.search);
  });
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  window.addEventListener('hashchange', () => {
    const p = index.get(location.hash.slice(1));
    if (p) paperDialog(p);
    else if (dialog.open) dialog.close();
  });
} else {
  $('#save').addEventListener('click', () => download(shown));
}
restore();
