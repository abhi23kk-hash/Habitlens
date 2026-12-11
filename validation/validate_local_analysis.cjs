const HabitLens = require("../habitlens.js");

function randomSource(seed) {
  let state = (seed >>> 0) || 1;
  return function () {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

function normal(random) {
  const first = Math.max(random(), Number.EPSILON);
  return Math.sqrt(-2 * Math.log(first)) * Math.cos(2 * Math.PI * random());
}

function rateSummary(successes, trials) {
  const rate = successes / trials;
  const z = 1.96;
  const denominator = 1 + z * z / trials;
  const center = (rate + z * z / (2 * trials)) / denominator;
  const margin = z * Math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / denominator;
  return {
    successes,
    trials,
    rate: Number(rate.toFixed(4)),
    wilson_95_interval: [
      Number(Math.max(0, center - margin).toFixed(4)),
      Number(Math.min(1, center + margin).toFixed(4)),
    ],
  };
}

function simulatedSeries(config, seed) {
  const random = randomSource(seed);
  const records = [];
  for (let index = 0; index < config.days; index++) {
    const innovation = 0.45 * normal(random);
    const trend = config.factorTrend * index;
    const act = 40 + trend + 18 * normal(random);
    const actStandard = (act - 40) / 18;
    const screenNoise = normal(random);
    const screen = config.correlated
      ? 6 + 4 * (0.85 * actStandard + Math.sqrt(1 - 0.85 ** 2) * screenNoise)
      : 6 + 4 * screenNoise;
    const hasIllness = config.contextConfounded
      ? actStandard > 0.6
      : random() < 0.12;
    const context = hasIllness ? ["illness"] : [];
    const previous = records[index - 1];
    const mood = previous
      ? 3 + config.rho * (previous.mood - 3) + config.effect * previous.act
        + config.outcomeTrend * index
        - (previous.context_tags.includes("illness") ? 0.35 : 0) + innovation
      : 3 + config.outcomeTrend * index + innovation;
    records.push({
      d: new Date(Date.UTC(2025, 0, index + 1)).toISOString().slice(0, 10),
      sleep: 6 + 1.2 * normal(random),
      act,
      screen,
      caf: Math.max(0, 2 + normal(random)),
      stress: Math.max(1, Math.min(5, 3 + normal(random))),
      soc: Math.max(0, 2 + normal(random)),
      context_tags: context,
      mood,
      energy: 3 + 0.01 * (previous?.sleep || 6) + 0.2 * normal(random),
    });
  }
  if (config.missingDayRate > 0) {
    for (let index = records.length - 1; index >= 0; index--) {
      if (random() < config.missingDayRate) records.splice(index, 1);
    }
  }
  if (config.missingFactorRate > 0 || config.missingOutcomeRate > 0) {
    for (const record of records) {
      if (random() < config.missingFactorRate) record.act = null;
      if (random() < config.missingOutcomeRate) record.mood = null;
    }
  }
  return records;
}

function runScenario(config, trials, resamples, seed) {
  const block = Number(process.env.HABITLENS_BLOCK_LENGTH || 5);
  const blockMethod = process.env.HABITLENS_BLOCK_METHOD || "moving";
  let validTrials = 0;
  let covered = 0;
  let rejected = 0;
  let familywiseNullRejections = 0;
  let falseNullRejections = 0;
  let nullTests = 0;
  let estimateSum = 0;
  for (let trial = 0; trial < trials; trial++) {
    const result = HabitLens.analyzeOutcome(
      simulatedSeries(config, seed + trial),
      "mood",
      { resamples, seed: seed + trial, q: 0.1, block, blockMethod }
    );
    const effect = result.effects.act;
    if (result.status !== "ok" || effect?.status !== "ok" || !effect.interval) continue;
    validTrials++;
    covered += effect.interval[0] <= config.effect && config.effect <= effect.interval[1];
    rejected += effect.bh_flag === true;
    const nullHabits = config.effect === 0
      ? Object.keys(result.effects)
      : Object.keys(result.effects).filter((habit) => habit !== "act");
    const falseDiscoveries = nullHabits.filter((habit) => result.effects[habit]?.bh_flag === true).length;
    familywiseNullRejections += falseDiscoveries > 0;
    falseNullRejections += falseDiscoveries;
    nullTests += nullHabits.length;
    estimateSum += effect.estimate;
  }
  const nullEffect = config.effect === 0;
  return {
    scenario: config.name,
    assumptions: {
      days: config.days,
      block_length_calendar_days: block,
      block_method: blockMethod,
      true_activity_effect: config.effect,
      outcome_ar1: config.rho,
      activity_trend_per_day: config.factorTrend,
      outcome_trend_per_day: config.outcomeTrend,
      correlated_activity_screen: config.correlated,
      activity_context_confounding: config.contextConfounded === true,
      missing_calendar_day_rate: config.missingDayRate,
      missing_activity_rate: config.missingFactorRate,
      missing_mood_rate: config.missingOutcomeRate,
    },
    trials,
    valid_intervals: validTrials,
    interval_availability: rateSummary(validTrials, trials),
    nominal_95_interval_coverage: validTrials ? rateSummary(covered, validTrials) : null,
    [nullEffect ? "false_positive_rate_after_BH_within_6_habits" : "detection_rate_after_BH_within_6_habits"]:
      rateSummary(rejected, trials),
    familywise_false_positive_rate_for_null_habits: validTrials
      ? rateSummary(familywiseNullRejections, validTrials)
      : null,
    per_null_hypothesis_false_positive_rate: nullTests ? rateSummary(falseNullRejections, nullTests) : null,
    mean_activity_estimate: validTrials ? Number((estimateSum / validTrials).toFixed(5)) : null,
  };
}

function runGlobalFamilyScenario(name, effectSize, trials, resamples, seed) {
  let anyRejected = 0;
  let targetDetected = 0;
  let covered = 0;
  let validIntervals = 0;
  let familywiseNullRejections = 0;
  let falseNullRejections = 0;
  let nullTests = 0;
  for (let trial = 0; trial < trials; trial++) {
    const analysis = HabitLens.analyze(
      simulatedSeries({
        name,
        days: 100,
        effect: effectSize,
        rho: 0.4,
        factorTrend: 0,
        outcomeTrend: 0,
        correlated: false,
        missingDayRate: 0,
        missingFactorRate: 0,
        missingOutcomeRate: 0,
      }, seed + trial),
      { resamples, seed: seed + trial, q: 0.1, block: 5 }
    );
    const allEffects = Object.values(analysis.outcomes).flatMap((outcome) => Object.values(outcome.effects));
    anyRejected += allEffects.some((item) => item.global_bh_flag === true);
    const target = analysis.outcomes.mood.effects.act;
    targetDetected += target?.global_bh_flag === true;
    const nullEffects = effectSize === 0
      ? allEffects
      : allEffects.filter((item) => item !== target);
    const falseDiscoveries = nullEffects.filter((item) => item?.global_bh_flag === true).length;
    familywiseNullRejections += falseDiscoveries > 0;
    falseNullRejections += falseDiscoveries;
    nullTests += nullEffects.length;
    if (target?.interval) {
      validIntervals++;
      covered += target.interval[0] <= effectSize && effectSize <= target.interval[1];
    }
  }
  return {
    scenario: name,
    trials,
    resamples_per_test: resamples,
    global_hypothesis_family_size: 18,
    any_global_rejection_rate: rateSummary(anyRejected, trials),
    target_activity_detection_rate: rateSummary(targetDetected, trials),
    familywise_false_positive_rate_for_null_hypotheses: rateSummary(familywiseNullRejections, trials),
    per_null_hypothesis_false_positive_rate: rateSummary(falseNullRejections, nullTests),
    target_interval_coverage: validIntervals ? rateSummary(covered, validIntervals) : null,
  };
}

function runExperimentScenario(config, trials, resamples, seed) {
  let rejected = 0;
  let covered = 0;
  let valid = 0;
  let intervalsAvailable = 0;
  const intentToTreatEffect = config.effect * (config.adherenceRate ?? 1);
  for (let trial = 0; trial < trials; trial++) {
    const trialSeed = seed + trial;
    const random = randomSource(trialSeed + 991);
    const schedule = HabitLens.randomizeSchedule(config.days, trialSeed);
    const outcomes = [];
    let error = 0;
    for (let day = 0; day < config.days; day++) {
      error = config.rho * error + 0.45 * normal(random);
      const previousAssignment = day > 0 ? schedule[day - 1] : 0;
      const adherenceDraw = random();
      const followed = schedule[day] === 1 && adherenceDraw < (config.adherenceRate ?? 1);
      const value = config.trend * day + config.effect * Number(followed)
        + config.carryover * previousAssignment + error;
      outcomes.push(random() < config.missingRate ? null : value);
    }
    const result = HabitLens.permutationTest(schedule, outcomes, {
      seed: trialSeed + 503,
      resamples,
      intervalPoints: 201,
    });
    if (result.status !== "ok") continue;
    valid++;
    rejected += result.p_value < 0.05;
    if (result.confidence_interval) {
      intervalsAvailable++;
      covered += result.confidence_interval[0] <= intentToTreatEffect
        && intentToTreatEffect <= result.confidence_interval[1];
    }
  }
  return {
    scenario: config.name,
    assumptions: config,
    true_intention_to_treat_effect: intentToTreatEffect,
    trials,
    valid_tests: valid,
    test_availability: rateSummary(valid, trials),
    false_positive_or_detection_rate: rateSummary(rejected, trials),
    interval_availability: rateSummary(intervalsAvailable, trials),
    nominal_95_interval_coverage: intervalsAvailable
      ? rateSummary(covered, intervalsAvailable)
      : null,
    interpretation: "Assignment effect inference assumes no carryover and assignment-independent missingness; carryover cases are deliberately misspecified stress tests.",
  };
}

const trials = Number(process.env.HABITLENS_SIM_TRIALS || 100);
const resamples = Number(process.env.HABITLENS_SIM_RESAMPLES || 199);
const seed = Number(process.env.HABITLENS_SIM_SEED || 20261211);
const inferenceScenarios = [
  { name: "null iid", days: 100, effect: 0, rho: 0, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "null AR(1) errors", days: 100, effect: 0, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "small positive effect", days: 100, effect: 0.005, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "medium positive effect", days: 100, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "large positive effect", days: 100, effect: 0.03, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "medium negative effect", days: 100, effect: -0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "correlated activity and screen", days: 100, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: true, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "null activity effect with correlated illness context", days: 100, effect: 0, rho: 0.2, factorTrend: 0, outcomeTrend: 0, correlated: false, contextConfounded: true, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "null with shared time trend", days: 100, effect: 0, rho: 0.2, factorTrend: 0.04, outcomeTrend: 0.01, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "medium effect with shared time trend", days: 100, effect: 0.015, rho: 0.2, factorTrend: 0.04, outcomeTrend: 0.01, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "null trend with 20% calendar gaps", days: 160, effect: 0, rho: 0.2, factorTrend: 0.04, outcomeTrend: 0.01, correlated: false, missingDayRate: 0.2, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "10% missing calendar days", days: 140, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0.1, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "30% missing calendar days", days: 200, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0.3, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "10% missing activity and mood", days: 140, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0.1, missingOutcomeRate: 0.1 },
  { name: "shorter 50-day series", days: 50, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
  { name: "longer 200-day series", days: 200, effect: 0.015, rho: 0.4, factorTrend: 0, outcomeTrend: 0, correlated: false, missingDayRate: 0, missingFactorRate: 0, missingOutcomeRate: 0 },
];
const experimentScenarios = [
  { name: "42-day null, iid, complete", days: 42, effect: 0, rho: 0, trend: 0, carryover: 0, missingRate: 0 },
  { name: "42-day effect, iid, complete", days: 42, effect: 0.5, rho: 0, trend: 0, carryover: 0, missingRate: 0 },
  { name: "42-day effect with linear trend", days: 42, effect: 0.5, rho: 0, trend: 0.02, carryover: 0, missingRate: 0 },
  { name: "42-day null with time trend", days: 42, effect: 0, rho: 0, trend: 0.02, carryover: 0, missingRate: 0 },
  { name: "42-day null with AR(1)", days: 42, effect: 0, rho: 0.6, trend: 0, carryover: 0, missingRate: 0 },
  { name: "42-day carryover-only stress", days: 42, effect: 0, rho: 0, trend: 0, carryover: 0.5, missingRate: 0 },
  { name: "42-day 20% missing outcomes", days: 42, effect: 0.5, rho: 0, trend: 0, carryover: 0, missingRate: 0.2 },
  { name: "42-day 50% ON adherence", days: 42, effect: 0.5, rho: 0, trend: 0, carryover: 0, missingRate: 0, adherenceRate: 0.5 },
];
const requestedScenarios = process.env.HABITLENS_SCENARIOS
  ? new Set(process.env.HABITLENS_SCENARIOS.split("|"))
  : null;

const inferenceResults = inferenceScenarios
  .filter((scenario) => !requestedScenarios || requestedScenarios.has(scenario.name))
  .map((scenario, index) => runScenario(scenario, trials, resamples, seed + index * 10000));
const globalFamilyResamples = Number(process.env.HABITLENS_GLOBAL_RESAMPLES || Math.max(resamples, 199));
const globalFamilyScenarios = [
  ["global 18-test null", 0, seed + 700000],
  ["global 18-test medium activity effect", 0.015, seed + 800000],
];
const globalFamilyResults = globalFamilyScenarios
  .filter(([name]) => !requestedScenarios || requestedScenarios.has(name))
  .map(([name, effect, scenarioSeed]) =>
    runGlobalFamilyScenario(name, effect, trials, globalFamilyResamples, scenarioSeed)
  );
const experimentTrials = Number(process.env.HABITLENS_EXPERIMENT_TRIALS || trials);
const experimentResamples = Number(process.env.HABITLENS_EXPERIMENT_RESAMPLES || 199);
const experimentResults = experimentScenarios
  .filter((scenario) => !requestedScenarios || requestedScenarios.has(scenario.name))
  .map((scenario, index) =>
    runExperimentScenario(scenario, experimentTrials, experimentResamples, seed + 500000 + index * 10000)
  );
console.log(JSON.stringify({
  label: "Synthetic simulation only; not real-user, clinical, or external validation",
  seed,
  personal_analysis: {
    estimator: "standardized Ridge (lambda 2) with prior outcome when distinct, context indicators, linear calendar time, and adjacent-date lagged rows",
    interval: "five-day moving-block bootstrap-t with a Bartlett HAC studentizer (maximum lag four), excluding artificial dependence across resampled block boundaries, plus a small-sample correction",
    p_value: "two-sided residual block bootstrap under a reduced Ridge model",
    correction: "Benjamini-Hochberg within the six pre-specified mood-habit tests in this calibration suite; production code applies the correction across 18 habit-outcome tests",
    trials_per_scenario: trials,
    resamples_per_test: resamples,
    results: inferenceResults,
    global_family_resamples: globalFamilyResamples,
    production_scope_global_family_results: globalFamilyResults,
  },
  experiments: {
    interval: "Monte Carlo inversion of two-sided Fisher randomization tests under a constant additive treatment effect",
    randomization: "fixed ON/OFF schedule totals; missing-outcome analyses condition on the observed ON count",
    trials_per_scenario: experimentTrials,
    resamples_per_test: experimentResamples,
    results: experimentResults,
  },
  limitations: [
    "Small trial counts have wide Monte Carlo uncertainty; Wilson intervals are reported.",
    "The simulations are selected stress tests, not exhaustive operating-characteristic validation.",
    "The personal-analysis generator is linear and has one known target effect; real diary data may violate these assumptions.",
    "The experiment interval assumes no carryover, no interference, constant additive effects, and assignment-independent missingness; the carryover scenario intentionally violates an assumption.",
    "No simulated result is evidence of real-user efficacy, prediction accuracy, or clinical validity.",
  ],
}, null, 2));
