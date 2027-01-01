/* global papers, topics, bibtex, createNetwork */
'use strict';

// A reading path suggests an order of study, not a chain of citations.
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
const network = mapView ? createNetwork(() => {
  filter.value = query.value = '';
  change();
}) : null;
let shown = [];

function citation(p) {
  const authors = p.authors.split(' and ').map(esc).join(' · ');
  const venue = esc(p.venue) + (p.volume ? ' <b>' + p.volume + '</b>' : '')
    + (p.pages ? ', ' + esc(p.pages.replace(/--/g, '–')) : '');
  const links = ['<a href="' + esc(p.url) + '">Source ↗</a>'];
  if (p.doi && !p.url.startsWith('https://doi.org/')) {
    links.push('<a href="https://doi.org/' + esc(encodeURI(p.doi)) + '">DOI</a>');
  }
  if (p.correction) links.push('<a href="https://doi.org/' + p.correction + '">Correction</a>');
  links.push('<a href="./bibliography.html#' + p.id + '">Bibliography</a>');
  return '<div class="work">' +
    '<p class="kicker">' + p.year + '  ·  ' + esc(p.short) + '</p>' +
    '<h2 id="paper-title"><a href="' + esc(p.url) + '">' + esc(p.title) + '</a></h2>' +
    '<p class="meta">' + authors + '<br><i>' + venue + '</i></p>' +
    '<p>' + esc(p.note) + '</p>' +
    '<div class="links">' + links.join('') + '<button data-key="' + p.id + '">BibTeX ↓</button></div>' +
    '</div>';
}

function render() {
  const key = filter.value;
  const path = mapView && key ? paths[key] : null;
  const topic = mapView ? network.topic() : key;
  const terms = query.value.trim().split(/\s+/).map(normalize);
  const matches = new Set(entries.filter(([p,text]) => (!topic || p.group === topic) &&
    terms.every(t => text.includes(t))).map(([p]) => p));
  shown = path ? path[2].split(' ').map(id => index.get(id)).filter(p => matches.has(p)) : Array.from(matches);
  if (mapView) {
    network.select(shown);
    $('#route').innerHTML = path ? '<p>' + esc(path[1]) + '</p>' : '';
    // Leave the network as the uncluttered default. A selection adds its reading list.
    const list = path || topic || query.value.trim();
    const tag = path ? 'ol' : 'ul';
    results.innerHTML = list ? '<' + tag + ' class="journey">' + shown.map(p =>
      '<li style="--ink:' + topics[p.group][1] + '"><a href="#' + p.id + '" aria-haspopup="dialog">' +
      '<strong>' + esc(first(p)) + ' (' + p.year + ')</strong> · ' + esc(p.short) + '</a>' +
      '<p>' + esc(p.note) + '</p></li>').join('') + '</' + tag + '>' : '';
  } else {
    const groups = new Set(shown.map(p => p.group));
    for (const p of papers) document.getElementById(p.id).hidden = !matches.has(p);
    for (const id of Object.keys(topics)) document.getElementById(id).hidden = !groups.has(id);
    $('#save').disabled = !shown.length;
  }
  $('#count').textContent = shown.length ? shown.length + ' of ' + papers.length +
    ' papers' + (path ? ' · Suggested reading order' : '') :
    'No papers match. Try a shorter search or reset the filters.';
}

function paperDialog(p) {
  const related = pathsFor(p).map(k =>
    '<li><a href="?path=' + k + '">' + esc(paths[k][0]) + '</a></li>').join('');
  dialog.style.setProperty('--ink', topics[p.group][1]);
  dialog.querySelector('section').innerHTML = citation(p) +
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
if (mapView) $('.tools').hidden = false;
else $('#search').hidden = false;

function restore() {
  const url = new URL(location.href);
  filter.value = url.searchParams.get(param) || '';
  if (filter.selectedIndex < 0) filter.value = '';
  query.value = url.searchParams.get('q') || '';
  if (mapView && !filter.value) network.setTopic(url.searchParams.get('topic'));
  if (!mapView && (filter.value || query.value)) $('#search').open = true;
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
  if (mapView) {
    if (network.topic()) url.searchParams.set('topic',network.topic());
    else url.searchParams.delete('topic');
  }
  history.replaceState(null, '', url);
  render();
}

filter.addEventListener('change', () => {
  network?.reset();
  change();
});
query.addEventListener('input', change);
$('#reset').addEventListener('click', () => {
  filter.value = query.value = '';
  network?.reset();
  change();
});
document.addEventListener('click', event => {
  const key = event.target.dataset.key;
  if (index.has(key)) download([index.get(key)]);
});
if (mapView) {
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
// History traversal can change the search or path without changing the hash.
// Hash-only visits should keep the focused paper link in the document.
window.addEventListener('popstate', () => {
  const params = new URL(location.href).searchParams;
  if ((params.get(param) || '') !== filter.value || (params.get('q') || '') !== query.value ||
      (mapView && (params.get('topic') || '') !== network.topic())) {
    network?.reset();
    restore();
  }
});
restore();
