const test = require("node:test");
const assert = require("node:assert/strict");
const HabitLens = require("../habitlens.js");

function series(days, effect, options = {}) {
  let state = options.seed || 17;
  const random = () => {
    state = (state * 48271) % 2147483647;
    return state / 2147483647;
  };
  const records = [];
  for (let index = 0; index < days; index++) {
    const sleep = 6 + random() * 2;
    const act = 10 + random() * 40;
    const screen = 2 + random() * 5;
    const caf = random() * 4;
    const stress = 1 + random() * 4;
    const soc = random() * 3;
    const previous = records[index - 1];
    const noise = random() - 0.5;
    const record = {
      d: new Date(Date.UTC(2026, 0, 1 + index)).toISOString().slice(0, 10),
      sleep, act, screen, caf, stress, soc,
      mood: previous ? 3 + effect * (previous.act - 30) / 20 + noise : 3 + noise,
      energy: previous ? 3 + effect * (previous.act - 30) / 20 + noise : 3 + noise,
      context_tags: index % 6 === 0 ? ["illness"] : [],
    };
    if (options.confounded) {
      record.stress = index % 2 ? 4 : 1;
      record.act = 45 - record.stress * 5 + noise;
      record.mood = 5 - record.stress + noise;
      record.energy = record.mood;
    }
    records.push(record);
  }
  return records;
}

test("date alignment excludes gaps instead of treating distant days as adjacent", () => {
  const records = series(24, 0.3);
  records.splice(11, 1);
  const result = HabitLens.buildRows(records, "mood");
  assert.equal(result.missingCalendarDays, 1);
  assert.equal(result.rows.some((row) => row.d === records[11].d), false);
  assert.equal(result.rows.length, records.length - 2);
});

test("calendar trend uses elapsed dates across missing days", () => {
  const records = series(24, 0.3);
  records.splice(11, 1);
  const result = HabitLens.buildRows(records, "mood");
  assert.ok(result.features.includes("time_trend"));
  const beforeGap = result.rows.find((row) => row.d === records[10].d);
  const afterGap = result.rows.find((row) => row.d === records[12].d);
  assert.equal(afterGap.x.time_trend - beforeGap.x.time_trend, 3);
});

test("invalid calendar dates are excluded from analysis", () => {
  const records = series(24, 0);
  records[8].d = "2026-02-31";
  const result = HabitLens.buildRows(records, "mood");
  assert.equal(result.rows.some((row) => row.d === "2026-02-31"), false);
});

test("21 isolated records do not satisfy the aligned observation requirement", () => {
  const records = series(42, 0).filter((_, index) => index % 2 === 0);
  const result = HabitLens.analyzeOutcome(records, "mood", { resamples: 20 });
  assert.equal(result.complete_days, 21);
  assert.equal(result.aligned_observations, 0);
  assert.equal(result.status, "insufficient_data");
});

test("21 aligned lagged observations satisfy the minimum data requirement", () => {
  const result = HabitLens.analyzeOutcome(series(22, 0.4), "mood", { resamples: 20 });
  assert.equal(result.aligned_observations, 21);
  assert.equal(result.status, "ok");
});

test("stationary block bootstrap is reproducible and respects calendar gaps", () => {
  const records = series(60, 0.4);
  records.splice(24, 1);
  const options = { resamples: 40, seed: 246, block: 5, blockMethod: "stationary" };
  const result = HabitLens.analyzeOutcome(records, "mood", options);
  assert.deepEqual(result, HabitLens.analyzeOutcome(records, "mood", options));
  assert.equal(result.bootstrap_block_method, "stationary");
  assert.ok(result.effects.act.inference.includes("stationary-block"));
});

test("Ridge fit recovers the direction of a controlled positive effect", () => {
  const records = series(90, 0.5);
  const result = HabitLens.analyzeOutcome(records, "mood", { resamples: 60, seed: 42 });
  assert.equal(result.status, "ok");
  assert.ok(result.effects.act.estimate > 0);
  assert.equal(result.method, "standardized_ridge_with_unpenalized_intercept_and_linear_calendar_trend");
});

test("Ridge fit recovers a controlled negative effect and adjusts for context", () => {
  const records = series(90, -0.5);
  const result = HabitLens.analyzeOutcome(records, "energy", { resamples: 60, seed: 91 });
  assert.ok(result.effects.act.estimate < 0);
  assert.ok(result.context_adjustment.tags.includes("illness"));
  const aligned = HabitLens.buildRows(records, "energy");
  assert.ok(aligned.features.includes("outcome_previous"));
  assert.ok(aligned.features.includes("context_illness"));
  assert.ok(aligned.features.includes("context_not_recorded"));
});

test("sleep outcome uses prior sleep once instead of duplicating the lagged outcome", () => {
  const aligned = HabitLens.buildRows(series(30, 0), "sleep");
  assert.equal(aligned.features.filter((feature) => feature === "sleep").length, 1);
  assert.equal(aligned.features.includes("outcome_previous"), false);
  assert.ok(aligned.rows.every((row) => Number.isFinite(row.x.sleep)));
});

test("correlated predictors do not prevent a finite Ridge estimate", () => {
  const records = series(90, 0.4);
  records.forEach((record) => { record.screen = record.act / 10 + record.screen * 0.03; });
  const result = HabitLens.analyzeOutcome(records, "mood", { resamples: 40, seed: 125 });
  assert.equal(result.status, "ok");
  assert.ok(Number.isFinite(result.effects.act.estimate));
  assert.ok(Number.isFinite(result.effects.screen.estimate));
});

test("null simulation does not create an effect in a deterministic no-effect sample", () => {
  const result = HabitLens.analyzeOutcome(series(90, 0), "mood", { resamples: 60, seed: 11 });
  assert.equal(result.effects.act.verdict, "no_clear_relationship");
  assert.ok(result.effects.act.interval[0] <= 0);
  assert.ok(result.effects.act.interval[1] >= 0);
});

test("minimum observation rule and invalid p-values are handled explicitly", () => {
  const result = HabitLens.analyzeOutcome(series(20, 0.2), "mood", { resamples: 20 });
  assert.equal(result.status, "insufficient_data");
  const corrected = HabitLens.bhCorrection([0.01, null, 0.04, NaN], 0.1);
  assert.equal(corrected.invalid_p_value_count, 2);
  assert.deepEqual(corrected.flags, [true, false, true, false]);
});

test("known BH example returns monotone adjusted p-values", () => {
  const corrected = HabitLens.bhCorrection([0.01, 0.04, 0.03], 0.05);
  assert.deepEqual(corrected.adjusted_p_values, [0.03, 0.04, 0.04]);
  assert.deepEqual(corrected.flags, [true, true, true]);
});

test("evidence verdicts require both corrected evidence and interval support", () => {
  assert.equal(HabitLens.evidenceVerdict({ bh_flag: true, interval: [0.1, 0.8] }), "likely_higher");
  assert.equal(HabitLens.evidenceVerdict({ bh_flag: true, interval: [-0.8, -0.1] }), "likely_lower");
  assert.equal(HabitLens.evidenceVerdict({ bh_flag: true, interval: [-0.2, 0.4] }), "no_clear_relationship");
  assert.equal(HabitLens.evidenceVerdict({ bh_flag: false, interval: [0.1, 0.8] }), "needs_more_testing");
  assert.equal(HabitLens.evidenceVerdict({ bh_flag: true, interval: null }), "insufficient_evidence");
});

test("chat topic gate rejects unsupported and medical questions", () => {
  assert.equal(HabitLens.isSupportedQuestion("How was my energy this week?"), true);
  assert.equal(HabitLens.isSupportedQuestion("What did my experiment find?"), true);
  assert.equal(HabitLens.isSupportedQuestion("Can I change my medication?"), false);
  assert.equal(HabitLens.isMedicalQuestion("Can I change my medication?"), true);
  assert.equal(HabitLens.isSupportedQuestion("What is the capital of France?"), false);
});

test("recommendation evidence suppresses conflicting outcome directions", () => {
  const finding = (estimate, interval, verdict) => ({
    status: "ok",
    estimate,
    interval,
    bh_flag: true,
    global_bh_flag: true,
    verdict,
    adjusted_p_value: 0.02,
  });
  const conflicts = HabitLens.supportedHabitChanges({
    mood: { effects: { act: finding(0.4, [0.1, 0.7], "likely_higher") } },
    energy: { effects: { act: finding(-0.3, [-0.5, -0.1], "likely_lower") } },
  });
  assert.deepEqual(conflicts, []);
  const consistent = HabitLens.supportedHabitChanges({
    mood: { effects: { act: finding(0.4, [0.1, 0.7], "likely_higher") } },
    energy: { effects: { act: finding(0.3, [0.1, 0.5], "likely_higher") } },
  });
  assert.equal(consistent.length, 1);
  assert.deepEqual(consistent[0].outcomes, ["mood", "energy"]);
  const stressIncrease = HabitLens.supportedHabitChanges({
    mood: { effects: { stress: finding(0.4, [0.1, 0.7], "likely_higher") } },
    energy: { effects: {} },
  });
  assert.deepEqual(stressIncrease, []);
  const globalCorrectionRequired = HabitLens.supportedHabitChanges({
    mood: { effects: { act: { ...finding(0.4, [0.1, 0.7], "likely_higher"), global_bh_flag: false } } },
    energy: { effects: {} },
  });
  assert.deepEqual(globalCorrectionRequired, []);
});

test("schedule is seeded, balanced, and permutation p-value is reproducible", () => {
  const first = HabitLens.randomizeSchedule(42, 812);
  assert.deepEqual(first, HabitLens.randomizeSchedule(42, 812));
  assert.equal(first.reduce((sum, value) => sum + value, 0), 21);
  const outcomes = first.map((value, index) => value + Math.sin(index / 3));
  const p1 = HabitLens.permutationTest(first, outcomes, { seed: 22, resamples: 100 });
  const p2 = HabitLens.permutationTest(first, outcomes, { seed: 22, resamples: 100 });
  assert.deepEqual(p1, p2);
  assert.ok(p1.p_value >= 1 / 101);
  assert.ok(p1.confidence_interval[0] <= p1.estimate);
  assert.ok(p1.confidence_interval[1] >= p1.estimate);
  assert.equal(p1.confidence_level, 0.95);
});

test("experiment permutation conditions on observed assignment count with missing outcomes", () => {
  const schedule = HabitLens.randomizeSchedule(42, 319);
  const outcomes = schedule.map((value, index) =>
    index % 5 === 0 ? null : value + Math.cos(index / 4)
  );
  const result = HabitLens.permutationTest(schedule, outcomes, { seed: 92, resamples: 100 });
  const observedOn = outcomes.reduce((sum, value, index) =>
    sum + (Number.isFinite(value) ? schedule[index] : 0), 0
  );
  assert.equal(result.status, "ok");
  assert.equal(result.on_observations, observedOn);
  assert.equal(result.missing_observations, 9);
  assert.match(result.interval_method, /Fisher randomization test/);
});

test("randomization interval covers a fixed additive effect with a calendar trend", () => {
  const schedule = HabitLens.randomizeSchedule(42, 123);
  const trueEffect = 1.25;
  const outcomes = schedule.map((condition, day) =>
    trueEffect * condition + 0.02 * day + Math.sin(day / 3)
  );
  const result = HabitLens.permutationTest(schedule, outcomes, {
    seed: 99,
    resamples: 199,
    intervalPoints: 201,
  });
  assert.equal(result.status, "ok");
  assert.ok(result.confidence_interval[0] <= trueEffect);
  assert.ok(result.confidence_interval[1] >= trueEffect);
  assert.equal(result.time_trend_adjusted, true);
});

test("experiment estimate removes a shared linear time trend", () => {
  const schedule = HabitLens.randomizeSchedule(42, 8129);
  const trueEffect = 0.5;
  const outcomes = schedule.map((condition, day) => 0.2 * day + trueEffect * condition);
  const result = HabitLens.permutationTest(schedule, outcomes, {
    seed: 319,
    resamples: 199,
    intervalPoints: 201,
  });
  assert.equal(result.status, "ok");
  assert.ok(Math.abs(result.estimate - trueEffect) < 1e-10);
  assert.ok(result.confidence_interval[0] <= trueEffect);
  assert.ok(result.confidence_interval[1] >= trueEffect);
});
