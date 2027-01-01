/* global papers, topics, esc */
'use strict';

// Fixed initial coordinates keep a paper in the same place across visits.
// Positions are in SVG units and can be changed by dragging in the browser.
const initialPositions = {
  wolpert1992: [125, 219],
  breiman1996: [69, 95],
  bates1969: [162, 149],
  hyndman2011: [151, 47],
  wickramasuriya2019: [237, 98],
  panagiotelis2023: [305, 39],
  elliott2005: [259, 190],
  patton2007: [342, 209],
  patton2012: [382, 137],
  fair1990: [509, 320],
  giacomini2005: [489, 213],
  coroneo2024: [467, 102],
  giacomini2006: [393, 53],
  brier1950: [601, 44],
  murphy1973: [565, 123],
  degroot1983: [702, 86],
  brocker2009: [655, 188],
  allen2023: [623, 320],
  strahl2017: [746, 261],
  holzmann2014: [773, 177],
  gneiting2007: [813, 43],
  ehm2016: [868, 105],
  mincer1969: [469, 407],
  glahn1972: [342, 365],
  gneiting2005: [259, 389],
  jobst2024: [208, 431],
  clements1996: [337, 296],
  fildes2009: [202, 301],
  fildes2025: [72, 270],
  blasiok2023: [671, 407],
  kull2017: [766, 343],
  guo2017: [854, 276],
  platt1999: [908, 185],
  niculescumizil2005: [966, 102],
  manokhin2026: [955, 36],
  zadrozny2002: [1064, 61],
  kumar2019: [1075, 155],
  gollakota2025: [772, 422],
  globusharris2023: [896, 383],
  hebertjohnson2018: [961, 330],
  kim2019: [959, 242],
  globusharris2022: [1066, 294],
  dwork2021: [1052, 396],
  zhao2021: [1069, 483],
  gopalan2022: [985, 437],
  walz2024: [74, 356],
  henzi2021: [126, 446],
  song2019: [91, 523],
  kuleshov2018: [188, 577],
  rumack2022: [233, 495],
  gneiting2013: [354, 530],
  gneiting2007b: [396, 432],
  fox1972: [70, 607],
  chen1993: [65, 697],
  chaloner1988: [160, 666],
  budhathoki2022: [200, 788],
  davies1993: [258, 732],
  meng2025: [340, 657],
  goix2016: [255, 624],
  lelan2021: [409, 597],
  hyndman2026: [443, 679],
  page1954: [513, 490],
  moustakides1986: [518, 593],
  moustakides2014: [603, 652],
  lavin2015: [557, 727],
  kim2022: [667, 776],
  wu2023: [737, 702],
  hundman2018: [452, 770],
  siffer2017: [326, 762],
  gibbs2021: [626, 490],
  xu2021: [631, 559],
  barber2023: [718, 633],
  tibshirani2019: [816, 777],
  lei2018: [927, 721],
  romano2019: [1048, 783],
  barber2021: [1070, 706],
  vovk2020: [1051, 609],
  dawid1982: [919, 514],
  foster1998: [853, 460],
  okoroafor2024: [747, 505],
  deshpande2025: [806, 568],
  henzi2022: [808, 649],
  diebold1998: [929, 591],
  christoffersen1998: [931, 656],
};

const connections = [
  ["brier1950", "murphy1973", "method", "Murphy partitions Brier’s mean squared probability error into uncertainty, reliability and resolution."],
  ["murphy1973", "brocker2009", "method", "Bröcker derives reliability and resolution terms for a wider class of proper scores on finite outcomes."],
  ["degroot1983", "brocker2009", "concept", "Both compare the information retained by forecasts even when their probability assessments are equally reliable."],
  ["brocker2009", "allen2023", "method", "Conditional resolution measures what an extra variable can explain among cases receiving the same forecast."],
  ["strahl2017", "allen2023", "concept", "A rival forecast can serve as the additional variable when checking for information beyond a published probability."],
  ["strahl2017", "holzmann2014", "concept", "Conditioning on both forecasts reveals whether the second forecast changes the outcome law given the first."],
  ["gneiting2007", "holzmann2014", "concept", "Strict propriety rewards a larger information set precisely when it changes the ideal predictive distribution with positive probability."],
  ["gneiting2007", "ehm2016", "contrast", "Proper scores assess entire distributions, whereas a consistent quantile loss rewards a particular feature of the distribution."],
  ["fair1990", "patton2012", "method", "Regressing the outcome on two forecasts is equivalent to using the first forecast and the revision as regressors."],
  ["patton2012", "patton2007", "contrast", "Revision coefficients have specific restrictions under squared loss, while unknown loss calls for other tests of forecast optimality."],
  ["patton2007", "elliott2005", "concept", "Both ask whether unequal costs of positive and negative errors can explain apparently biased forecasts."],
  ["fair1990", "giacomini2005", "contrast", "Fair and Shiller use a linear regression, while Giacomini and Komunjer test whether a rival forecast improves quantile loss."],
  ["giacomini2005", "coroneo2024", "concept", "Both ask whether pooling with a rival improves a forecast, using losses appropriate to quantiles or survey histograms."],
  ["coroneo2024", "giacomini2006", "contrast", "Choosing between forecasts using predictable loss differences is a different problem from finding gains through pooling."],
  ["mincer1969", "glahn1972", "method", "Both regress observations on issued forecasts, with local weather observations supplying additional predictors in model output statistics."],
  ["glahn1972", "gneiting2005", "method", "Ensemble model output statistics use the ensemble mean and spread to fit a local predictive distribution."],
  ["gneiting2005", "jobst2024", "method", "Jobst and colleagues add dependence in past standardized errors to a seasonal ensemble postprocessor."],
  ["mincer1969", "clements1996", "concept", "A structural break can create a new intercept bias even when the original forecast passed an earlier regression check."],
  ["clements1996", "fildes2009", "contrast", "An estimated intercept correction and a planner’s judgmental override offer different ways to revise a model forecast."],
  ["fildes2009", "fildes2025", "method", "Both compare planners’ revisions with the original forecasts, with the later analysis applying common criteria across six studies."],
  ["wolpert1992", "breiman1996", "method", "Stacked regression fits nonnegative least squares to predictions made on cases excluded from base model fitting."],
  ["breiman1996", "bates1969", "method", "Both learn linear combinations of forecasts using past errors or predictions on held-out cases."],
  ["bates1969", "hyndman2011", "contrast", "Combining estimates of one quantity becomes a constrained problem when forecasts at several levels must add up."],
  ["hyndman2011", "wickramasuriya2019", "method", "MinT chooses reconciliation weights using the covariance of errors across forecasts in the hierarchy."],
  ["wickramasuriya2019", "panagiotelis2023", "contrast", "Minimizing total error variance for point forecasts gives way to scoring joint predictive distributions under the same aggregation constraints."],
  ["platt1999", "guo2017", "method", "In binary classification, temperature scaling rescales a logit, while Platt scaling fits both slope and intercept to a margin."],
  ["guo2017", "kull2017", "concept", "Both families can leave valid probabilities unchanged through unit temperature or the identity member of the beta family."],
  ["kull2017", "blasiok2023", "concept", "The admissible family of probability transformations determines how much of a calibration error can be corrected."],
  ["platt1999", "niculescumizil2005", "method", "Niculescu-Mizil and Caruana vary the calibration sample size to compare fitted sigmoids with isotonic regression."],
  ["zadrozny2002", "niculescumizil2005", "method", "The comparison tests how much labeled data isotonic pooling needs to compete with a two-parameter sigmoid."],
  ["zadrozny2002", "kumar2019", "contrast", "Isotonic regression pools adjacent violations of monotonicity, while scaling and binning first fit a parametric correction."],
  ["niculescumizil2005", "manokhin2026", "concept", "Both compare sigmoid and isotonic corrections empirically, with the later benchmark measuring how often each improves on unadjusted probabilities."],
  ["gneiting2007b", "gneiting2013", "concept", "Pooling disagreeing predictive distributions can produce excess dispersion even when the individual forecasts are calibrated."],
  ["gneiting2013", "rumack2022", "method", "Both transform a forecast distribution function, one through a beta family and the other through past probability integral transforms."],
  ["rumack2022", "kuleshov2018", "method", "Both estimate a probability transformation by comparing the reported probabilities with frequencies in an archive of forecasts and outcomes."],
  ["kuleshov2018", "song2019", "contrast", "Pooled quantile calibration can conceal errors that appear after conditioning on the predictive distribution issued for each case."],
  ["song2019", "henzi2021", "contrast", "One recalibrates an existing predictive distribution, while the other estimates a conditional law directly under a stochastic ordering."],
  ["henzi2021", "walz2024", "method", "EasyUQ uses isotonic distributional regression to estimate predictive distributions from a single ordered forecast variable."],
  ["hebertjohnson2018", "kim2019", "contrast", "Multicalibration checks subgroup residuals within prediction levels, while multiaccuracy checks subgroup residuals averaged across those levels."],
  ["kim2019", "globusharris2022", "method", "Both use an auditor to identify a subgroup on which the deployed predictor can be improved."],
  ["hebertjohnson2018", "globusharris2023", "method", "Within each prediction level, a regression can detect predictable errors that a subgroup mean would miss."],
  ["globusharris2023", "gollakota2025", "concept", "Both relate failures of multicalibration to gains available from an additional predictor under squared loss."],
  ["hebertjohnson2018", "dwork2021", "concept", "A subgroup with a predictable residual can help distinguish observed labels from labels drawn using the forecast probabilities."],
  ["dwork2021", "zhao2021", "concept", "Comparing estimated and realized decision losses provides a test of whether forecast probabilities reproduce relevant features of actual outcomes."],
  ["zhao2021", "gopalan2022", "contrast", "Decision calibration concerns estimating downstream losses, while omniprediction concerns choosing competitive actions after a loss is specified."],
  ["lei2018", "romano2019", "method", "Conformalized quantile regression replaces a fixed-width interval around a point estimate with fitted quantile endpoints before calibration."],
  ["romano2019", "barber2021", "contrast", "Allowing local interval widths to vary still leaves a gap between marginal coverage and coverage on every sufficiently large subgroup."],
  ["lei2018", "tibshirani2019", "method", "Under covariate shift, density ratio weights change the contribution of individual calibration residuals to a conformal quantile."],
  ["tibshirani2019", "barber2023", "contrast", "Weights can represent a known change in covariate law or reduce the influence of observations that are less exchangeable."],
  ["barber2023", "xu2021", "contrast", "Barber and colleagues bound coverage loss from nonexchangeability, while Xu and Xie use mixing conditions and forecast accuracy."],
  ["xu2021", "gibbs2021", "contrast", "EnbPI updates the residual sample, while adaptive conformal inference adjusts the target level using recent coverage errors."],
  ["lei2018", "vovk2020", "method", "Both rank scores against a separate calibration sample, producing either a prediction interval or a randomized predictive distribution."],
  ["dawid1982", "foster1998", "contrast", "Bayesian calibration describes behavior under a model, while randomized forecasting can attain calibration against arbitrary fixed outcome sequences."],
  ["foster1998", "okoroafor2024", "concept", "Online recalibration adds a comparison with the original forecaster’s loss to the requirement of long-run calibration."],
  ["okoroafor2024", "deshpande2025", "method", "The regression problem replaces binary probabilities with predictive distributions and measures regret with the continuous ranked probability score."],
  ["deshpande2025", "henzi2022", "contrast", "An algorithmic bound on cumulative regret and a sequential test of conditional score dominance address different performance claims."],
  ["henzi2022", "diebold1998", "contrast", "A sequential score comparison requires a rival forecast, whereas checking the probability integral transforms can diagnose a single model."],
  ["diebold1998", "christoffersen1998", "concept", "Both test whether successive forecast errors retain dependence that a pooled frequency check would miss."],
  ["fox1972", "chen1993", "method", "The distinction between a contaminated observation and a propagating shock determines which outlier effects enter a time-series fit."],
  ["chen1993", "chaloner1988", "contrast", "Joint estimation fits intervention effects alongside model parameters, whereas posterior residual analysis assesses an unobserved error conditional on the data."],
  ["chaloner1988", "budhathoki2022", "contrast", "A posterior probability of an extreme error and a causal allocation of an outlier score answer different diagnostic questions."],
  ["chaloner1988", "davies1993", "contrast", "One target is an extreme latent error, the other an observation lying in a specified region of a reference model."],
  ["davies1993", "meng2025", "concept", "When the reference region is a density level set, its estimated boundary can be assessed using volume and observed misses."],
  ["meng2025", "goix2016", "contrast", "A score at one density cutoff assesses a region, whereas a mass–volume curve assesses an entire ranking."],
  ["goix2016", "lelan2021", "concept", "A change of coordinates alters the reference volume and can reorder observations ranked by density."],
  ["lelan2021", "hyndman2026", "concept", "A surprisal tail probability depends on the density ordering, which can change under an invertible transformation of the observations."],
  ["page1954", "moustakides1986", "method", "Moustakides proves a worst-case delay optimality property for Page’s cumulative sum under specified pre-change and post-change laws."],
  ["moustakides1986", "moustakides2014", "contrast", "Rewarding detection on the first affected observation can favor a memoryless likelihood ratio test over accumulating evidence."],
  ["moustakides2014", "lavin2015", "contrast", "An immediate detection criterion rewards only the first affected reading, while benchmark windows can give partial credit to later alarms."],
  ["lavin2015", "kim2022", "contrast", "A time-sensitive reward distinguishes early and late alarms that point adjustment would credit equally within the same episode."],
  ["kim2022", "wu2023", "concept", "Both show how evaluation choices can reward uninformative detectors through scoring conventions or predictable properties of benchmark labels."],
  ["lavin2015", "hundman2018", "concept", "Turning a sequence of telemetry errors into discrete warnings requires a rule for grouping alarms before evaluating their timing."],
  ["hundman2018", "siffer2017", "contrast", "Adaptive thresholds can be estimated from smoothed prediction errors or from a fitted extreme-value tail above a high threshold."],
  ["mincer1969", "fair1990", "method", "Adding a second forecast to the regression tests for information beyond an affine correction to the first."],
  ["fair1990", "allen2023", "concept", "How much does a second forecast explain about the outcome once the first forecast is known? Conditional resolution measures that contribution."],
  ["allen2023", "blasiok2023", "contrast", "Conditional resolution values an extra variable. The post-processing gap restricts the second statistician to the reported probability."],
  ["blasiok2023", "gibbs2021", "contrast", "A fixed correction sees the current probability. Adaptive conformal inference also uses a record of earlier misses."],
  ["gibbs2021", "page1954", "contrast", "Both accumulate deviations from a target rate. One adjusts future intervals and the other signals a change."],
  ["page1954", "mincer1969", "contrast", "Persistent forecast errors can prompt either a revision to the model or an alarm against a fixed reference."],
  ["bates1969", "fair1990", "concept", "A forecast that is less accurate alone may still improve a combination if it supplies additional information."],
  ["breiman1996", "fildes2025", "contrast", "A fitted combination and a judgmental revision can both be evaluated against the forecasts they replace."],
  ["patton2012", "clements1996", "concept", "Predictable revisions and persistent errors after a break both invite tests of forecast bias."],
  ["strahl2017", "platt1999", "contrast", "A sigmoid can recalibrate a margin but cannot separate cases sharing that margin on the basis of a rival forecast."],
  ["brocker2009", "giacomini2005", "contrast", "Improving the forecast of a particular quantile is a narrower target than improving a full distribution."],
  ["glahn1972", "walz2024", "method", "Both fit a local predictive relationship from an archive of model outputs and verifying observations."],
  ["glahn1972", "gneiting2007b", "concept", "A local regression can distinguish conditions that a forecast pooled across locations would average together."],
  ["fox1972", "song2019", "contrast", "Calibrating a predictive distribution leaves open whether a surprising observation is a recording error or a shock to the process."],
  ["hyndman2026", "siffer2017", "method", "A peaks-over-threshold fit can estimate the extreme tail of the surprisal or of a streaming score."],
  ["hyndman2026", "moustakides1986", "contrast", "An unusually large single surprisal and sustained evidence of a distributional change are different reasons to alarm."],
  ["blasiok2023", "gollakota2025", "concept", "Predicting the loss of a probability forecast can reveal calibration errors invisible to a transformation of the probability alone."],
  ["hebertjohnson2018", "guo2017", "contrast", "One temperature rescales all logits. Group membership lets an auditor give two equally confident forecasts different corrections."],
  ["gibbs2021", "okoroafor2024", "concept", "Both use sequential feedback. Controlling the cost relative to the unmodified predictor is an additional requirement."],
  ["vovk2020", "diebold1998", "concept", "Both ask when successive probability integral transforms are independent as well as uniform."],
  ["christoffersen1998", "lei2018", "contrast", "Exchangeable marginal coverage and a sequence of independent interval hits are different guarantees."],
  ["henzi2022", "xu2021", "contrast", "Testing the sequential performance of two forecasters differs from updating a prediction interval after each outcome."],
  ["jobst2024", "page1954", "question", "If a correction learns a persistent fault as a forecast bias, how much earlier would a monitor using the original reference detect it?"],
  ["patton2012", "brocker2009", "question", "How much of a judgmental revision survives a flexible recalibration of the original forecast fitted on earlier cases?"],
  ["gollakota2025", "gibbs2021", "question", "Does a forecast of the next miss reduce interval width at matched coverage beyond feedback from the previous misses?"],
  ["moustakides2014", "barber2023", "question", "At the same healthy run length, when does reweighting recent scores improve detection on the first affected reading?"],
];


// The map records conceptual relationships, not a citation graph. Edges with
// type 'question' are proposals by the editors, not claims of novelty.
const relations = {
  method:   ['Related methods', '#858b91', 1.7, ''],
  concept:  ['Shared statistical idea', '#3077a8', 2.4, ''],
  contrast: ['Different assumptions or objectives', '#83479b', 2, '2 4'],
  question: ['Proposed comparison', '#bf3730', 2.3, '8 5']
};

function createNetwork(onSubject) {
  const W = 1140, H = 810;
  const svg = document.getElementById('network');
  const tooltip = document.getElementById('tooltip');
  const graph = document.getElementById('graph');
  const byId = new Map(papers.map(p => [p.id, p]));
  const label = id => {
    const p = byId.get(id);
    return p.authors.split(',')[0] + ' ' + p.year + (id === 'gneiting2007b' ? 'b' : id === 'gneiting2007' ? 'a' : '');
  };
  const questions = connections.filter(e => e[2] === 'question');
  const link = id => '<a href="./bibliography.html#' + id + '">' + esc(label(id)) + '</a>';
  document.getElementById('proposals').innerHTML = questions.map(([a,b,,note]) =>
    '<li>' + esc(note) + ' ' + link(a) + ' and ' + link(b) + '.</li>').join('');
  const legend = document.getElementById('subjects');
  legend.innerHTML = Object.entries(topics).map(([id,[name,color]]) =>
    '<button type="button" data-topic="' + id + '" aria-pressed="false"><i style="background:' +
    color + '"></i>' + esc(name) + '</button>').join('');
  document.getElementById('relations').innerHTML = Object.entries(relations).map(([type,[name,color]]) =>
    '<span><i class="' + type + '" style="border-color:' + color + '"></i>' + name + '</span>').join('');

  let subject = '', visible = new Set(byId.keys());
  const positions = new Map();
  const incident = new Map(papers.map(p => [p.id, []]));
  const nodeEls = new Map();
  const edgeEls = [];
  const NS = 'http://www.w3.org/2000/svg';
  function draw(parent, tag, attrs, text) {
    const el = document.createElementNS(NS, tag);
    for (const [attr, value] of Object.entries(attrs)) el.setAttribute(attr, value);
    if (text) el.textContent = text;
    parent.appendChild(el);
    return el;
  }
  const world = draw(svg, 'g', {});
  draw(world, 'circle', {cx:570,cy:405,r:136,fill:'#f6f7fa',stroke:'#454d60','stroke-width':1.2});
  const hub = draw(world,'a',{href:'./literature.html', 'aria-label':'Read the post-processing guide'});
  for (const [line,y] of [['Post-processing',413],['forecasts',433]]) {
    draw(hub,'text',{x:570,y,'text-anchor':'middle','font-family':'Georgia, serif','font-size':16,
      'font-weight':'bold',fill:'#242743'},line);
  }
  const segment = draw(world, 'g', {});
  for (const [i, edge] of connections.entries()) {
    const [a,b,kind,note] = edge;
    const [name,color,width,dash] = relations[kind];
    const description = label(a) + ' · ' + label(b);
    const group = draw(segment, 'g', {'data-edge':i, 'aria-label':description + '. ' + name + '. ' + note,
      role:'img', tabindex:kind === 'question' ? '0' : '-1'});
    const line = draw(group,'line',{stroke:color,'stroke-width':width,'stroke-dasharray':dash||'none',
      'stroke-linecap':'round',opacity:kind === 'question' ? 1 : .8});
    const hit = draw(group,'line',{stroke:'transparent','stroke-width':13});
    const tag = kind === 'question' ? draw(group,'text',{'font-size':12,'font-weight':'bold',
      'text-anchor':'middle',fill:color,'paint-order':'stroke',stroke:'#fff','stroke-width':4},
      'Q' + (questions.indexOf(edge)+1)) : null;
    edgeEls.push({group,line,hit,tag,description,note});
    incident.get(a).push(i);
    incident.get(b).push(i);
  }
  for (const p of papers) {
    const name = label(p.id);
    const el = draw(world,'a',{href:p.url,target:'_blank',rel:'noopener noreferrer','data-paper':p.id,
      'aria-label':name + '. ' + p.title,tabindex:0});
    const [x,y] = initialPositions[p.id];
    const core = Math.hypot(x - 570,y - 405) < 136;
    const r = core ? 11 : 8.5;
    draw(el,'circle',{r:15,fill:'transparent'});
    draw(el,'circle',{r,fill:topics[p.group][1],stroke:'#fff','stroke-width':1.6});
    draw(el,'text',{'font-size':12.5,'font-family':'Arial, sans-serif','text-anchor':'middle',
      'font-weight':core ? 'bold':'normal',y:-r-5,fill:'#191e2b','paint-order':'stroke',
      stroke:'#fff','stroke-width':3.4,'stroke-linejoin':'round'},name);
    nodeEls.set(p.id,el);
  }
  function moveEdge(i) {
    const [a,b] = connections[i];
    const [x1,y1] = positions.get(a), [x2,y2] = positions.get(b);
    const {line,hit,tag} = edgeEls[i];
    for (const el of [line,hit]) {
      for (const [k,v] of Object.entries({x1,y1,x2,y2})) el.setAttribute(k,v);
    }
    if (tag) {
      const t = a === 'jobst2024' ? .39 : .5;
      tag.setAttribute('x',x1+(x2-x1)*t);
      tag.setAttribute('y',y1+(y2-y1)*t+4);
    }
  }
  let scale = 1, tx = 0, ty = 0;
  function view() { world.setAttribute('transform','translate('+tx+' '+ty+') scale('+scale+')'); }
  function place(id,x,y) {
    positions.set(id,[x,y]);
    nodeEls.get(id).setAttribute('transform','translate('+x+' '+y+')');
  }
  function fit() {
    scale=1; tx=ty=0; view();
    for (const p of papers) place(p.id,...initialPositions[p.id]);
    connections.forEach((e,i)=>moveEdge(i));
  }
  fit();

  function highlight(ids) {
    const active = ids || visible;
    for (const [id,el] of nodeEls) {
      el.setAttribute('opacity',active.has(id)?1:.14);
      el.setAttribute('tabindex',visible.has(id)?'0':'-1');
    }
    connections.forEach(([a,b],i) => {
      edgeEls[i].group.setAttribute('opacity',active.has(a) && active.has(b)?1:.08);
    });
  }
  function hide() { tooltip.hidden = true; highlight(); }
  function show(evt) {
    if (drag) return;
    const el = evt.target.closest('[data-paper],[data-edge]');
    if (!el) { if (!tooltip.hidden) hide(); return; }
    const id = el.getAttribute('data-paper');
    const ids = new Set();
    let title, text;
    if (id) {
      ids.add(id);
      for (const i of incident.get(id)) {
        const [a,b] = connections[i]; ids.add(a); ids.add(b);
      }
      const p = byId.get(id);
      title = label(id) + ' · ' + p.title;
      text = p.annotation;
    } else {
      const i = Number(el.getAttribute('data-edge'));
      const [a,b,kind,note] = connections[i];
      title = edgeEls[i].description;
      text = relations[kind][0] + '. ' + note;
      ids.add(a); ids.add(b);
    }
    if (tooltip.hidden || tooltip.dataset.title !== title) {
      highlight(ids);
      tooltip.dataset.title = title;
      tooltip.innerHTML = '<b>' + esc(title) + '</b><br>' + esc(text);
      tooltip.hidden = false;
    }
    const rect = graph.getBoundingClientRect(), box = el.getBoundingClientRect();
    const x=(evt.clientX ?? box.left+box.width/2)-rect.left, y=(evt.clientY ?? box.top+box.height/2)-rect.top;
    const left = x+16+tooltip.offsetWidth<rect.width ? x+16 : x-tooltip.offsetWidth-16;
    const top = y+18+tooltip.offsetHeight<rect.height ? y+18 : y-tooltip.offsetHeight-15;
    tooltip.style.left = Math.max(3,left)+'px';
    tooltip.style.top = Math.max(3,top)+'px';
  }

  // Convert from screen pixels to viewBox units, including letterboxing.
  const point = e => new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  function zoom(factor,x=W/2,y=H/2) {
    const z = Math.max(1,Math.min(5,scale*factor));
    tx=x-(x-tx)*z/scale; ty=y-(y-ty)*z/scale; scale=z;
    if (scale===1) tx=ty=0;
    view(); hide();
  }
  let drag=null, suppressClick=false;
  svg.addEventListener('pointerdown',e=>{
    if (e.button !== 0 || drag) return;
    suppressClick=false;
    const id = e.target.closest('[data-paper]')?.getAttribute('data-paper');
    const [x,y] = id ? positions.get(id) : [tx,ty];
    drag={start:point(e),pointer:e.pointerId,id,x,y};
  });
  svg.addEventListener('pointermove',e=>{
    if (!drag) { if (e.pointerType!=='touch') show(e); return; }
    if (drag.pointer!==e.pointerId) return;
    const q=point(e), dx=q.x-drag.start.x, dy=q.y-drag.start.y;
    if (!suppressClick && Math.hypot(dx,dy)<5) return;
    if (!suppressClick) { svg.setPointerCapture(e.pointerId); hide(); suppressClick=true; }
    if (drag.id) {
      place(drag.id, Math.min(W-45,Math.max(45,drag.x+dx/scale)),
        Math.min(H-14,Math.max(30,drag.y+dy/scale)));
      incident.get(drag.id).forEach(moveEdge);
    } else {
      tx=drag.x+dx; ty=drag.y+dy; view();
    }
  });
  function finish(e) {
    if (!drag || e.pointerId!==drag.pointer) return;
    drag=null;
    if (suppressClick) setTimeout(()=>{suppressClick=false;},0);
  }
  svg.addEventListener('dragstart',e=>e.preventDefault());
  svg.addEventListener('click',e=>{ if (suppressClick) e.preventDefault(); else show(e); });
  svg.addEventListener('pointercancel',finish);
  window.addEventListener('pointerup',finish);
  svg.addEventListener('pointerleave',hide);
  svg.addEventListener('focusin',show);
  svg.addEventListener('focusout',hide);
  svg.addEventListener('keydown',e=>{ if (e.key==='Escape') hide(); });
  svg.addEventListener('wheel',e=>{
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const p=point(e); zoom(Math.exp(-e.deltaY*.003),p.x,p.y);
  },{passive:false});
  document.getElementById('plus').addEventListener('click',()=>zoom(1.4));
  document.getElementById('minus').addEventListener('click',()=>zoom(1/1.4));
  document.getElementById('home').addEventListener('click',fit);
  function setTopic(key) {
    subject=Object.hasOwn(topics,key) ? key : '';
    for (const b of legend.querySelectorAll('button')) b.setAttribute('aria-pressed',String(b.dataset.topic===subject));
  }
  legend.addEventListener('click',e=>{
    const button=e.target.closest('button');
    if (!button) return;
    setTopic(subject===button.dataset.topic ? '' : button.dataset.topic);
    onSubject();
  });
  return {
    topic:()=>subject,
    setTopic,
    select(list) { visible=new Set(list.map(p=>p.id));hide(); },
    reset() { setTopic(''); fit(); }
  };
}
