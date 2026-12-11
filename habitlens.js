(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.HabitLens = api;
})(typeof globalThis === "object" ? globalThis : this, function () {
  "use strict";

  const MIN_DAYS = 21;
  const DEFAULT_BLOCK = 5;
  const DEFAULT_RESAMPLES = 500;
  const HABITS = ["sleep", "act", "screen", "caf", "stress", "soc"];
  const CONTEXT_TAGS = ["illness", "unusual_stress", "travel", "alcohol", "late_work", "other"];
  const OUTCOMES = ["energy", "mood", "sleep"];

  function seededRandom(seed) {
    let value = (Number(seed) >>> 0) || 1;
    return function () {
      value += 0x6d2b79f5;
      let t = value;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function solve(matrix, vector) {
    const n = vector.length;
    const rows = matrix.map((row, i) => row.slice().concat(vector[i]));
    for (let column = 0; column < n; column++) {
      let pivot = column;
      for (let row = column + 1; row < n; row++) {
        if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
      }
      if (Math.abs(rows[pivot][column]) < 1e-12) {
        throw new Error("Ridge system is singular");
      }
      [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
      const divisor = rows[column][column];
      for (let j = column; j <= n; j++) rows[column][j] /= divisor;
      for (let row = 0; row < n; row++) {
        if (row === column) continue;
        const scale = rows[row][column];
        for (let j = column; j <= n; j++) rows[row][j] -= scale * rows[column][j];
      }
    }
    return rows.map((row) => row[n]);
  }

  function inverse(matrix) {
    const n = matrix.length;
    const rows = matrix.map((row, index) =>
      row.slice().concat(Array.from({ length: n }, (_, column) => Number(index === column)))
    );
    for (let column = 0; column < n; column++) {
      let pivot = column;
      for (let row = column + 1; row < n; row++) {
        if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
      }
      if (Math.abs(rows[pivot][column]) < 1e-12) throw new Error("Ridge system is singular");
      [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
      const divisor = rows[column][column];
      for (let j = column; j < 2 * n; j++) rows[column][j] /= divisor;
      for (let row = 0; row < n; row++) {
        if (row === column) continue;
        const scale = rows[row][column];
        for (let j = column; j < 2 * n; j++) rows[row][j] -= scale * rows[column][j];
      }
    }
    return rows.map((row) => row.slice(n));
  }

  function fitRidge(rows, featureNames, outcome, lambda) {
    if (!rows.length) throw new Error("No aligned observations");
    const means = featureNames.map((name) =>
      rows.reduce((sum, row) => sum + row.x[name], 0) / rows.length
    );
    const scales = featureNames.map((name, index) => {
      const variance = rows.reduce(
        (sum, row) => sum + (row.x[name] - means[index]) ** 2,
        0
      ) / Math.max(1, rows.length - 1);
      return variance > 1e-12 ? Math.sqrt(variance) : 1;
    });
    const size = featureNames.length + 1;
    const xtx = Array.from({ length: size }, () => Array(size).fill(0));
    const xty = Array(size).fill(0);
    for (const row of rows) {
      const x = [1, ...featureNames.map((name, index) =>
        (row.x[name] - means[index]) / scales[index]
      )];
      for (let i = 0; i < size; i++) {
        xty[i] += x[i] * row.y;
        for (let j = 0; j < size; j++) xtx[i][j] += x[i] * x[j];
      }
    }
    for (let index = 1; index < size; index++) xtx[index][index] += lambda;
    const standardized = solve(xtx, xty);
    const coefficients = {};
    for (let index = 0; index < featureNames.length; index++) {
      coefficients[featureNames[index]] = standardized[index + 1] / scales[index];
    }
    const intercept = standardized[0] - featureNames.reduce(
      (sum, name, index) => sum + standardized[index + 1] * means[index] / scales[index],
      0
    );
    const predictions = rows.map((row) =>
      intercept + featureNames.reduce((sum, name) => sum + coefficients[name] * row.x[name], 0)
    );
    return { intercept, coefficients, predictions, means, scales };
  }

  function ridgeHacStandardErrors(rows, featureNames, fit, lambda, maxLag) {
    const size = featureNames.length + 1;
    const design = rows.map((row) => [
      1,
      ...featureNames.map((name, index) => (row.x[name] - fit.means[index]) / fit.scales[index]),
    ]);
    const bread = Array.from({ length: size }, () => Array(size).fill(0));
    const scores = [];
    for (let rowIndex = 0; rowIndex < rows.length; rowIndex++) {
      const z = design[rowIndex];
      const residual = rows[rowIndex].y - fit.predictions[rowIndex];
      scores.push(z.map((value) => value * residual));
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) bread[i][j] += z[i] * z[j];
      }
    }
    for (let index = 1; index < size; index++) bread[index][index] += lambda;
    const meat = Array.from({ length: size }, () => Array(size).fill(0));
    for (const score of scores) {
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) meat[i][j] += score[i] * score[j];
      }
    }
    for (let lag = 1; lag <= Math.min(maxLag, scores.length - 1); lag++) {
      const weight = 1 - lag / (maxLag + 1);
      for (let row = lag; row < scores.length; row++) {
        if (
          rows[row].bootstrapBlockId !== rows[row - lag].bootstrapBlockId
          || rows[row].ordinal - rows[row - lag].ordinal !== lag
        ) continue;
        for (let i = 0; i < size; i++) {
          for (let j = 0; j < size; j++) {
            meat[i][j] += weight * (
              scores[row][i] * scores[row - lag][j]
              + scores[row - lag][i] * scores[row][j]
            );
          }
        }
      }
    }
    const breadInverse = inverse(bread);
    const correction = rows.length > size ? rows.length / (rows.length - size) : 1;
    return Object.fromEntries(featureNames.map((name, index) => {
      const target = index + 1;
      let variance = 0;
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
          variance += breadInverse[target][i] * meat[i][j] * breadInverse[target][j];
        }
      }
      return [name, Math.sqrt(Math.max(0, variance * correction)) / fit.scales[index]];
    }));
  }

  function validNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function dateOrdinal(value) {
    if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
    const time = Date.parse(value + "T00:00:00Z");
    if (!Number.isFinite(time) || new Date(time).toISOString().slice(0, 10) !== value) return null;
    return Math.floor(time / 86400000);
  }

  function buildRows(records, outcome) {
    const ordered = records
      .filter((record) => dateOrdinal(record.d) !== null)
      .slice()
      .sort((a, b) => a.d.localeCompare(b.d));
    const byDate = new Map(ordered.map((record) => [record.d, record]));
    const features = [
      ...HABITS,
      ...CONTEXT_TAGS.map((tag) => "context_" + tag),
      "context_not_recorded",
      "time_trend",
      ...(outcome === "sleep" ? [] : ["outcome_previous"]),
    ];
    const aligned = [];
    const firstDay = ordered.length ? dateOrdinal(ordered[0].d) : 0;
    const missingCalendarDays = ordered.slice(1).reduce((missing, current, index) =>
      missing + Math.max(0, dateOrdinal(current.d) - dateOrdinal(ordered[index].d) - 1), 0);
    for (const current of ordered) {
      const currentDay = dateOrdinal(current.d);
      const previousDate = new Date(currentDay * 86400000 - 86400000).toISOString().slice(0, 10);
      const previous = byDate.get(previousDate);
      if (!previous || !validNumber(current[outcome]) || !validNumber(previous[outcome])) continue;
      if (!HABITS.every((habit) => validNumber(previous[habit]))) continue;
      const tags = Array.isArray(previous.context_tags) ? previous.context_tags : null;
      const x = {};
      for (const habit of HABITS) x[habit] = previous[habit];
      for (const tag of CONTEXT_TAGS) x["context_" + tag] = tags && tags.includes(tag) ? 1 : 0;
      x.context_not_recorded = tags === null ? 1 : 0;
      x.time_trend = currentDay - firstDay;
      if (outcome !== "sleep") x.outcome_previous = previous[outcome];
      aligned.push({ d: current.d, ordinal: currentDay, x, y: current[outcome] });
    }
    const completeDays = ordered.filter((record) =>
      validNumber(record[outcome]) && HABITS.every((habit) => validNumber(record[habit]))
    ).length;
    return { rows: aligned, features, completeDays, missingCalendarDays };
  }

  function blockStarts(rows, block) {
    const starts = [];
    for (let start = 0; start + block <= rows.length; start++) {
      let consecutive = true;
      for (let offset = 1; offset < block; offset++) {
        if (rows[start + offset].ordinal !== rows[start + offset - 1].ordinal + 1) {
          consecutive = false;
          break;
        }
      }
      if (consecutive) starts.push(start);
    }
    return starts;
  }

  function sampleBlocks(rows, starts, block, random) {
    if (!starts.length) return null;
    const sample = [];
    let blockId = 0;
    while (sample.length < rows.length) {
      const start = starts[Math.floor(random() * starts.length)];
      for (let offset = 0; offset < block && sample.length < rows.length; offset++) {
        sample.push({ ...rows[start + offset], bootstrapBlockId: blockId });
      }
      blockId++;
    }
    return sample;
  }

  function sampleStationaryBlocks(rows, meanBlockLength, random) {
    if (!rows.length) return null;
    const sample = [];
    let sourceIndex = -1;
    let blockId = -1;
    while (sample.length < rows.length) {
      const canContinue = sourceIndex >= 0
        && sourceIndex + 1 < rows.length
        && rows[sourceIndex + 1].ordinal === rows[sourceIndex].ordinal + 1;
      if (!canContinue || random() < 1 / meanBlockLength) {
        sourceIndex = Math.floor(random() * rows.length);
        blockId++;
      } else {
        sourceIndex++;
      }
      sample.push({ ...rows[sourceIndex], bootstrapBlockId: blockId });
    }
    return sample;
  }

  function sampleBootstrapRows(rows, starts, block, random, method) {
    return method === "stationary"
      ? sampleStationaryBlocks(rows, block, random)
      : sampleBlocks(rows, starts, block, random);
  }

  function quantile(values, probability) {
    const sorted = values.slice().sort((a, b) => a - b);
    const position = (sorted.length - 1) * probability;
    const lower = Math.floor(position);
    const upper = Math.ceil(position);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
  }

  function bhCorrection(pValues, q) {
    q = q === undefined ? 0.1 : q;
    if (!(q > 0 && q < 1)) throw new RangeError("q must be between 0 and 1");
    const valid = pValues
      .map((p, index) => ({ p, index }))
      .filter((item) => typeof item.p === "number" && Number.isFinite(item.p) && item.p >= 0 && item.p <= 1)
      .sort((a, b) => a.p - b.p);
    const adjusted = Array(pValues.length).fill(null);
    let running = 1;
    for (let index = valid.length - 1; index >= 0; index--) {
      running = Math.min(running, valid[index].p * valid.length / (index + 1));
      adjusted[valid[index].index] = Math.min(1, running);
    }
    let largest = 0;
    valid.forEach((item, index) => {
      if (item.p <= q * (index + 1) / valid.length) largest = index + 1;
    });
    const flags = Array(pValues.length).fill(false);
    valid.slice(0, largest).forEach((item) => { flags[item.index] = true; });
    return { q, hypotheses: valid.length, flags, adjusted_p_values: adjusted, invalid_p_value_count: pValues.length - valid.length };
  }

  function evidenceVerdict(effect) {
    if (!effect || !Array.isArray(effect.interval) || effect.interval.length !== 2) {
      return "insufficient_evidence";
    }
    const [lower, upper] = effect.interval;
    if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) {
      return "insufficient_evidence";
    }
    if (effect.bh_flag && lower > 0) return "likely_higher";
    if (effect.bh_flag && upper < 0) return "likely_lower";
    if (lower <= 0 && upper >= 0) return "no_clear_relationship";
    return "needs_more_testing";
  }

  function isMedicalQuestion(message) {
    return typeof message === "string"
      && /\b(diagnos|medical|medication|prescription|treatment|disease|cure|doctor|symptom)\w*\b/i.test(message);
  }

  function isSupportedQuestion(message) {
    if (typeof message !== "string" || isMedicalQuestion(message)) return false;
    const text = message.toLowerCase();
    return /\b(mood|feel|feeling|sad|happy|energy|tired|fatigue|sleep|rest|screen|phone|activity|exercise|movement|stress|stressed|anxious|anxiety|caffeine|coffee|social|people|contact|habit|check-?in|progress|adherence|goal|experiment|test|recommendation|pattern|trend|data)\b/.test(text)
      || /\bwhat should i (?:change|do)\b/.test(text)
      || /\bdoes .+ help\b/.test(text);
  }

  function supportedHabitChanges(analyses, outcomes) {
    const consideredOutcomes = outcomes || ["mood", "energy"];
    const grouped = new Map();
    for (const outcome of consideredOutcomes) {
      const effects = analyses?.[outcome]?.effects || {};
      for (const [habit, effect] of Object.entries(effects)) {
        const verdict = evidenceVerdict(effect);
        if (
          effect.status !== "ok"
          || !(effect.global_bh_flag ?? effect.bh_flag)
          || (verdict !== "likely_higher" && verdict !== "likely_lower")
        ) continue;
        const direction = Math.sign(effect.estimate);
        if (habit === "stress" && direction > 0) continue;
        if (!direction) continue;
        if (!grouped.has(habit)) grouped.set(habit, []);
        grouped.get(habit).push({ direction, outcome, effect });
      }
    }
    return [...grouped.entries()]
      .filter(([, findings]) => new Set(findings.map((item) => item.direction)).size === 1)
      .map(([habit, findings]) => ({
        habit,
        direction: findings[0].direction,
        outcomes: findings.map((item) => item.outcome),
        findings,
      }));
  }

  function fitNullModel(rows, features, testedFeature, lambda) {
    const reduced = features.filter((feature) => feature !== testedFeature);
    const fit = fitRidge(rows, reduced, null, lambda);
    const residuals = rows.map((row, index) => row.y - fit.predictions[index]);
    return { reduced, fit, residuals };
  }

  function analyzeOutcome(records, outcome, options) {
    const minDays = options.minDays === undefined ? MIN_DAYS : options.minDays;
    const block = options.block === undefined ? DEFAULT_BLOCK : options.block;
    const blockMethod = options.blockMethod === undefined ? "moving" : options.blockMethod;
    const resamples = options.resamples === undefined ? DEFAULT_RESAMPLES : options.resamples;
    const lambda = options.lambda === undefined ? 2 : options.lambda;
    const seed = options.seed === undefined ? 1 : options.seed;
    const { rows, features, completeDays, missingCalendarDays } = buildRows(records, outcome);
    const base = {
      outcome,
      minimum_days: minDays,
      complete_days: completeDays,
      aligned_observations: rows.length,
      missing_calendar_days_between_records: missingCalendarDays,
      block_days: block,
      bootstrap_block_method: blockMethod,
      resamples,
      lambda,
      method: "standardized_ridge_with_unpenalized_intercept_and_linear_calendar_trend",
    };
    if (rows.length < minDays) {
      return { ...base, status: "insufficient_data", effects: {} };
    }
    if (blockMethod !== "moving" && blockMethod !== "stationary") {
      throw new RangeError("Use a moving or stationary bootstrap block method");
    }
    if (block < 2 || resamples < 20) throw new RangeError("Use block >= 2 and at least 20 resamples");
    const starts = blockStarts(rows, block);
    if (!starts.length) return { ...base, status: "insufficient_consecutive_data", effects: {} };

    const observed = fitRidge(rows, features, null, lambda);
    const observedSE = ridgeHacStandardErrors(rows, features, observed, lambda, block - 1);
    const random = seededRandom(seed);
    const draws = Object.fromEntries(HABITS.map((habit) => [habit, []]));
    for (let index = 0; index < resamples; index++) {
      const sample = sampleBootstrapRows(rows, starts, block, random, blockMethod);
      if (!sample) break;
      const fitted = fitRidge(sample, features, null, lambda);
      const standardErrors = ridgeHacStandardErrors(sample, features, fitted, lambda, block - 1);
      HABITS.forEach((habit) => draws[habit].push({
        estimate: fitted.coefficients[habit],
        standard_error: standardErrors[habit],
      }));
    }

    const effects = {};
    for (const habit of HABITS) {
      const xValues = rows.map((row) => row.x[habit]);
      const xVariance = xValues.reduce((sum, value) => {
        const mean = xValues.reduce((a, b) => a + b, 0) / xValues.length;
        return sum + (value - mean) ** 2;
      }, 0);
      if (xVariance < 1e-12) {
        effects[habit] = {
          status: "no_variation",
          estimate: null,
          interval: null,
          p_value: null,
          adjusted_p_value: null,
          verdict: "insufficient_evidence",
        };
        continue;
      }

      const nullModel = fitNullModel(rows, features, habit, lambda);
      const observedEffect = observed.coefficients[habit];
      const nullDraws = [];
      const nullRandom = seededRandom(seed + HABITS.indexOf(habit) * 104729 + 17);
      for (let index = 0; index < resamples; index++) {
        const residualSample = sampleBootstrapRows(
          rows.map((row, rowIndex) => ({
            ...row,
            y: nullModel.residuals[rowIndex],
            x: Object.fromEntries(nullModel.reduced.map((feature) => [feature, row.x[feature]])),
          })),
          starts,
          block,
          nullRandom,
          blockMethod
        );
        if (!residualSample) break;
        const synthetic = residualSample.map((sampleRow, rowIndex) => ({
          x: rows[rowIndex].x,
          y: nullModel.fit.predictions[rowIndex] + sampleRow.y,
          d: rows[rowIndex].d,
          ordinal: rows[rowIndex].ordinal,
        }));
        const nullFit = fitRidge(synthetic, features, null, lambda);
        nullDraws.push(nullFit.coefficients[habit]);
      }
      const boot = draws[habit];
      const extreme = nullDraws.filter((value) => Math.abs(value) >= Math.abs(observedEffect)).length;
      const pValue = nullDraws.length
        ? (extreme + 1) / (nullDraws.length + 1)
        : null;
      const bootstrapT = boot
        .filter((draw) => draw.standard_error > 0 && Number.isFinite(draw.standard_error))
        .map((draw) => (draw.estimate - observedEffect) / draw.standard_error)
        .filter(Number.isFinite);
      let interval = observedSE[habit] > 0 && Number.isFinite(observedSE[habit]) && bootstrapT.length >= 20
        ? [
          observedEffect - quantile(bootstrapT, 0.975) * observedSE[habit],
          observedEffect - quantile(bootstrapT, 0.025) * observedSE[habit],
        ]
        : null;
      if (interval && (!interval.every(Number.isFinite) || interval[0] > interval[1])) interval = null;
      effects[habit] = {
        status: interval ? "ok" : "inference_unavailable",
        estimate: observedEffect,
        interval,
        p_value: interval ? pValue : null,
        adjusted_p_value: null,
        bootstrap_valid_resamples: bootstrapT.length,
        null_valid_resamples: nullDraws.length,
        inference: `Ridge model adjusts for a linear calendar trend. ${block}-day ${blockMethod}-block bootstrap-t interval uses a Bartlett HAC studentizer with maximum lag ${block - 1} and a small-sample correction; two-sided null residual block-bootstrap p-value. Exploratory, not causal.`,
        verdict: "insufficient_evidence",
      };
    }
    const family = HABITS.map((habit) => effects[habit].p_value);
    const correction = bhCorrection(family, options.q);
    HABITS.forEach((habit, index) => {
      const effect = effects[habit];
      effect.adjusted_p_value = correction.adjusted_p_values[index];
      effect.bh_flag = correction.flags[index];
      if (effect.status !== "ok") return;
      effect.verdict = evidenceVerdict(effect);
    });
    return {
      ...base,
      status: "ok",
      effects,
      multiple_testing: {
        method: "Benjamini-Hochberg",
        q: correction.q,
        family: HABITS.filter((habit) => effects[habit].p_value !== null),
        invalid_p_value_count: correction.invalid_p_value_count,
        dependence_assumption: "BH control is justified under independence or suitable positive dependence; correlated habits require cautious interpretation.",
      },
      context_adjustment: {
        tags: CONTEXT_TAGS,
        unrecorded_context_included_as_indicator: true,
        limitation: "Adjustment cannot remove unrecorded or unmeasured confounding.",
      },
      data_limitations: "Missing days are not filled or treated as zero; only adjacent, aligned dates contribute to the lagged model.",
    };
  }

  function analyze(records, options) {
    options = options || {};
    const analyses = {};
    for (const outcome of OUTCOMES) {
      analyses[outcome] = analyzeOutcome(records, outcome, {
        ...options,
        seed: (options.seed === undefined ? 1 : options.seed) + OUTCOMES.indexOf(outcome) * 1009,
      });
    }
    const family = OUTCOMES.flatMap((outcome) =>
      HABITS.map((habit) => analyses[outcome].effects[habit]?.p_value ?? null)
    );
    const globalCorrection = bhCorrection(family, options.q);
    const availableFamily = OUTCOMES.flatMap((outcome) =>
      HABITS
        .filter((habit) => analyses[outcome].effects[habit]?.p_value !== null)
        .map((habit) => `${habit}->${outcome}`)
    );
    let index = 0;
    for (const outcome of OUTCOMES) {
      for (const habit of HABITS) {
        const effect = analyses[outcome].effects[habit];
        if (effect && effect.status === "ok") {
          effect.adjusted_p_value = globalCorrection.adjusted_p_values[index];
          effect.bh_flag = globalCorrection.flags[index];
          effect.global_adjusted_p_value = globalCorrection.adjusted_p_values[index];
          effect.global_bh_flag = globalCorrection.flags[index];
          effect.verdict = evidenceVerdict(effect);
        }
        index++;
      }
      if (analyses[outcome].multiple_testing) {
        analyses[outcome].multiple_testing = {
          method: "Benjamini-Hochberg",
          q: globalCorrection.q,
          family: availableFamily,
          hypotheses: globalCorrection.hypotheses,
          invalid_p_value_count: globalCorrection.invalid_p_value_count,
          family_scope: "All pre-specified habit-outcome tests in the current analysis run",
          dependence_assumption: "BH control is justified under independence or suitable positive dependence; correlated habits and outcomes require cautious interpretation.",
        };
      }
    }
    return {
      status: "ok",
      method: "personal_ridge_block_bootstrap_with_linear_time_adjustment",
      outcomes: analyses,
      family: {
        method: "Benjamini-Hochberg",
        q: options.q === undefined ? 0.1 : options.q,
        tests: HABITS.length * OUTCOMES.length,
        dependence_assumption: "Correlated habit/outcome tests may violate BH assumptions; interpret adjusted evidence cautiously.",
      },
    };
  }

  function randomizeSchedule(days, seed) {
    if (!Number.isInteger(days) || days < 2) throw new RangeError("Experiment duration must be at least 2 days");
    const schedule = Array(Math.floor(days / 2)).fill(1).concat(Array(days - Math.floor(days / 2)).fill(0));
    const random = seededRandom(seed);
    for (let index = schedule.length - 1; index > 0; index--) {
      const swap = Math.floor(random() * (index + 1));
      [schedule[index], schedule[swap]] = [schedule[swap], schedule[index]];
    }
    return schedule;
  }

  function permutationTest(schedule, outcomes, options) {
    options = options || {};
    const resamples = options.resamples === undefined ? 400 : options.resamples;
    const alpha = options.alpha === undefined ? 0.05 : options.alpha;
    const intervalPoints = options.intervalPoints === undefined ? 201 : options.intervalPoints;
    if (!Array.isArray(schedule) || !Array.isArray(outcomes) || schedule.length !== outcomes.length) {
      throw new TypeError("Schedule and outcome arrays must have equal length");
    }
    if (!Number.isInteger(resamples) || resamples < 20) throw new RangeError("Use at least 20 randomization resamples");
    if (!(alpha > 0 && alpha < 1)) throw new RangeError("alpha must be between 0 and 1");
    if (!Number.isInteger(intervalPoints) || intervalPoints < 21) {
      throw new RangeError("Use at least 21 confidence-interval grid points");
    }
    if (schedule.some((value) => value !== 0 && value !== 1)) {
      throw new TypeError("Schedule values must be 0 or 1");
    }
    const valid = outcomes.map((value, index) => ({ value, index, assignment: schedule[index] }))
      .filter((item) => validNumber(item.value));
    const adjustedDifference = (values, labels, times) => {
      if (!values.length) return null;
      const mean = (items) => items.reduce((sum, value) => sum + value, 0) / items.length;
      const timeMean = mean(times);
      const valueMean = mean(values);
      const labelMean = mean(labels);
      let timeVariance = 0;
      let timeValueCovariance = 0;
      let timeLabelCovariance = 0;
      for (let index = 0; index < values.length; index++) {
        const centeredTime = times[index] - timeMean;
        timeVariance += centeredTime ** 2;
        timeValueCovariance += centeredTime * (values[index] - valueMean);
        timeLabelCovariance += centeredTime * (labels[index] - labelMean);
      }
      const valueSlope = timeVariance > 1e-12 ? timeValueCovariance / timeVariance : 0;
      const labelSlope = timeVariance > 1e-12 ? timeLabelCovariance / timeVariance : 0;
      let covariance = 0;
      let assignmentVariance = 0;
      for (let index = 0; index < values.length; index++) {
        const residualValue = values[index] - valueMean - valueSlope * (times[index] - timeMean);
        const residualLabel = labels[index] - labelMean - labelSlope * (times[index] - timeMean);
        covariance += residualValue * residualLabel;
        assignmentVariance += residualLabel ** 2;
      }
      return assignmentVariance > 1e-12 ? covariance / assignmentVariance : null;
    };
    const observedLabels = valid.map((item) => item.assignment);
    const observedValues = valid.map((item) => item.value);
    const observedTimes = valid.map((item) => item.index);
    const observed = adjustedDifference(observedValues, observedLabels, observedTimes);
    if (observed === null) return { status: "insufficient_data", valid_observations: valid.length };
    const observedOnCount = observedLabels.reduce((sum, label) => sum + label, 0);
    const random = seededRandom(options.seed === undefined ? 1 : options.seed);
    const permutations = [];
    let attempts = 0;
    const maxAttempts = Math.max(resamples * 100, 1000);
    while (permutations.length < resamples && attempts < maxAttempts) {
      const labels = schedule.slice();
      for (let i = labels.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [labels[i], labels[j]] = [labels[j], labels[i]];
      }
      const observedCount = valid.reduce((sum, item) => sum + labels[item.index], 0);
      if (observedCount === observedOnCount) permutations.push(labels);
      attempts++;
    }
    if (permutations.length < resamples) {
      return {
        status: "insufficient_randomization_support",
        valid_observations: valid.length,
        accepted_randomizations: permutations.length,
        randomization_attempts: attempts,
      };
    }
    const countExtreme = (values, observedStatistic) => {
      let extreme = 0;
      for (const labels of permutations) {
        const permutedLabels = valid.map((item) => labels[item.index]);
        const statistic = adjustedDifference(values, permutedLabels, observedTimes);
        if (statistic !== null && Math.abs(statistic) >= Math.abs(observedStatistic) - 1e-12) extreme++;
      }
      return extreme;
    };
    const extreme = countExtreme(observedValues, observed);
    const pValue = (extreme + 1) / (permutations.length + 1);
    const range = Math.max(...observedValues) - Math.min(...observedValues);
    const span = Math.max(range * 2, Math.abs(observed) * 2, 1e-8);
    const acceptedEffects = [];
    let acceptedAtBoundary = false;
    for (let index = 0; index < intervalPoints; index++) {
      const candidate = observed - span + (2 * span * index) / (intervalPoints - 1);
      const adjusted = observedValues.map((value, position) =>
        value - candidate * observedLabels[position]
      );
      const observedAdjusted = adjustedDifference(adjusted, observedLabels, observedTimes);
      const candidateP = (countExtreme(adjusted, observedAdjusted) + 1) / (permutations.length + 1);
      if (candidateP >= alpha) {
        acceptedEffects.push(candidate);
        if (index === 0 || index === intervalPoints - 1) acceptedAtBoundary = true;
      }
    }
    const confidenceInterval = acceptedEffects.length && !acceptedAtBoundary
      ? [acceptedEffects[0], acceptedEffects[acceptedEffects.length - 1]]
      : null;
    return {
      status: confidenceInterval ? "ok" : "inference_unavailable",
      estimate: observed,
      p_value: pValue,
      resamples: permutations.length,
      randomization_attempts: attempts,
      valid_observations: valid.length,
      missing_observations: outcomes.length - valid.length,
      on_observations: observedOnCount,
      off_observations: valid.length - observedOnCount,
      on_days: schedule.reduce((sum, value) => sum + value, 0),
      off_days: schedule.length - schedule.reduce((sum, value) => sum + value, 0),
      confidence_interval: confidenceInterval,
      confidence_level: 1 - alpha,
      interval_method: "Monte Carlo inversion of a two-sided Fisher randomization test under a constant additive effect, with linear calendar-time adjustment",
      estimate_method: "ON/OFF regression coefficient adjusted for a linear calendar-time trend",
      time_trend_adjusted: true,
      interval_grid_boundary_reached: acceptedAtBoundary,
      interval_assumptions: [
        "The assignment schedule is randomized uniformly subject to its fixed ON/OFF totals.",
        "The treatment effect is constant and additive across assigned days.",
        "There is no carryover, interference between days, or assignment-dependent missingness.",
        "When outcomes are missing, the test conditions on the observed ON count and assumes this conditioning is valid.",
      ],
      limitation: "The statistic adjusts for a linear calendar trend, but not carryover, nonlinear trends, time-varying effects, or nonadherence.",
    };
  }

  return {
    MIN_DAYS,
    DEFAULT_BLOCK,
    DEFAULT_RESAMPLES,
    HABITS: HABITS.slice(),
    CONTEXT_TAGS: CONTEXT_TAGS.slice(),
    OUTCOMES: OUTCOMES.slice(),
    analyze,
    analyzeOutcome,
    buildRows,
    bhCorrection,
    fitRidge,
    evidenceVerdict,
    isMedicalQuestion,
    isSupportedQuestion,
    supportedHabitChanges,
    randomizeSchedule,
    permutationTest,
  };
});
