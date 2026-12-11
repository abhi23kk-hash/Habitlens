(function () {
  "use strict";

  const FACTOR_LABELS = {
    sleep: ["Sleep duration", "hours"],
    act: ["Physical activity", "minutes"],
    screen: ["Screen time", "hours"],
    caf: ["Caffeine", "cups"],
    stress: ["Stress", "level"],
    soc: ["Social contact", "level"],
  };
  const OUTCOME_LABELS = { mood: "Mood", energy: "Energy", sleep: "Sleep duration", anx: "Anxiety" };
  const CONTEXT_LABELS = [
    ["illness", "Illness"],
    ["unusual_stress", "Unusual stress"],
    ["travel", "Travel"],
    ["alcohol", "Alcohol"],
    ["late_work", "Late work"],
    ["other", "Other significant event"],
  ];
  const UI_UNIT_SCALE = { sleep: 1, act: 30, screen: 1, caf: 1, stress: 1, soc: 1 };
  const previousShell = shell;
  const previousRefresh = refreshServerInsights;
  const previousTryDemo = tryDemo;
  const previousModeControls = modeControls;
  const previousDash = dash;
  const previousCheckin = checkin;
  const previousInsights = insights;
  const previousHabitPage = habitPage;
  const previousExperimentPage = experimentPage;
  const previousCompanionPage = companionPage;
  let CURRENT_USER_ID = "";
  let LOCAL_ANALYSIS = null;
  let LOCAL_ANALYSIS_SIGNATURE = "";
  let LOCAL_WORKER = null;
  let LOCAL_WORKER_SEQUENCE = 0;
  let UNASSIGNED_QUEUE_COUNT = 0;
  const LOCAL_WORKER_PENDING = new Map();
  const localStyle = document.createElement("style");
  localStyle.textContent = `
    .localPrivacyNotice{margin:0 0 14px;padding:10px 14px;border:1px solid #d6e9dc;border-radius:12px;background:#eff8f1;color:#345b41;font-size:13px}
    .localFields{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:16px 0}
    .localField{display:grid;gap:6px;font-weight:700}.localField input{min-width:0;border:1px solid #ddd5f3;border-radius:9px;padding:10px;font:inherit}
    .localCheckin .btn{margin-top:12px}.contextGroup{border:1px solid #e8e1f9;border-radius:12px;padding:12px}.contextOptions{display:flex;flex-wrap:wrap;gap:10px;margin:8px 0}.contextOption,.localExternalConsent{display:flex;align-items:center;gap:7px}
    .localFinding{display:grid;gap:4px;padding:10px 0;border-bottom:1px solid #eee9f7}.localFinding span{font-size:13px;color:#77718a}
    .localAnalysisSummary{margin-bottom:14px}.localExternalConsent{margin:12px 0;font-size:13px;color:#635c73}
    @media(max-width:640px){.localFields{grid-template-columns:1fr}.localPrivacyNotice{font-size:12px}}
  `;
  document.head.appendChild(localStyle);

  function localToday() {
    const now = new Date();
    return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
  }

  function newId(prefix) {
    const random = globalThis.crypto?.randomUUID
      ? crypto.randomUUID()
      : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    return `${prefix}-${random}`;
  }

  function finite(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function mean(values) {
    const valid = values.filter(finite);
    return valid.length ? valid.reduce((sum, value) => sum + value, 0) / valid.length : null;
  }

  function isoOffset(days) {
    const date = new Date();
    date.setDate(date.getDate() + days);
    return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  }

  function valueInput(name, label, min, max, step, unit, value) {
    const shown = finite(value) ? String(value) : "";
    return `<label class="localField">${htmlText(label)} <span class="mut">(${unit})</span><input id="local-${name}" type="number" min="${min}" max="${max}" step="${step}" value="${shown}" placeholder="Not recorded"></label>`;
  }

  function localDate(value) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value || "")) return false;
    const date = new Date(`${value}T00:00:00Z`);
    return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === value;
  }

  function dateAdd(day, offset) {
    const date = new Date(`${day}T00:00:00Z`);
    date.setUTCDate(date.getUTCDate() + offset);
    return date.toISOString().slice(0, 10);
  }

  function showError(id, message) {
    const element = document.getElementById(id);
    if (element) element.textContent = message;
  }

  function clearSessionState() {
    D = [];
    LOCAL_ANALYSIS = null;
    LOCAL_ANALYSIS_SIGNATURE = "";
    SERVER_INSIGHTS = null;
    EXPERIMENTS = [];
    HABIT_ANALYSIS = null;
    HABIT_DASHBOARD = null;
    HABIT_GOALS = [];
    HABIT_RECOMMENDATIONS = [];
    CHAT_CONVERSATION_ID = null;
    CHAT_MESSAGES = [];
    CHAT_CONVERSATIONS = [];
    CHAT_PENDING = null;
  }

  function toBase64(bytes) {
    let binary = "";
    const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    for (let offset = 0; offset < view.length; offset += 0x8000) {
      binary += String.fromCharCode(...view.subarray(offset, Math.min(offset + 0x8000, view.length)));
    }
    return btoa(binary);
  }

  function fromBase64(value) {
    return Uint8Array.from(atob(value), (character) => character.charCodeAt(0));
  }

  async function deriveBackupKey(passphrase, salt, usages) {
    const material = await crypto.subtle.importKey(
      "raw",
      new TextEncoder().encode(passphrase),
      "PBKDF2",
      false,
      ["deriveKey"]
    );
    return crypto.subtle.deriveKey(
      { name: "PBKDF2", salt, iterations: 310000, hash: "SHA-256" },
      material,
      { name: "AES-GCM", length: 256 },
      false,
      usages
    );
  }

  function postToWorker(type, payload) {
    if (typeof Worker === "undefined") {
      if (type === "analyze") return Promise.resolve(HabitLens.analyze(payload.records, payload.options));
      if (type === "permutation") return Promise.resolve(HabitLens.permutationTest(payload.schedule, payload.outcomes, payload.options));
      return Promise.reject(new Error("Unsupported local analysis operation"));
    }
    if (!LOCAL_WORKER) {
      LOCAL_WORKER = new Worker("/habitlens-worker.js");
      LOCAL_WORKER.addEventListener("message", (event) => {
        const pending = LOCAL_WORKER_PENDING.get(event.data?.id);
        if (!pending) return;
        LOCAL_WORKER_PENDING.delete(event.data.id);
        if (event.data.error) pending.reject(new Error(event.data.error));
        else pending.resolve(event.data.result);
      });
      LOCAL_WORKER.addEventListener("error", (event) => {
        const error = new Error(event.message || "Local analysis worker failed");
        LOCAL_WORKER_PENDING.forEach((pending) => pending.reject(error));
        LOCAL_WORKER_PENDING.clear();
      });
    }
    return new Promise((resolve, reject) => {
      const id = ++LOCAL_WORKER_SEQUENCE;
      LOCAL_WORKER_PENDING.set(id, { resolve, reject });
      LOCAL_WORKER.postMessage({ id, type, ...payload });
    });
  }

  function analysisSummary() {
    if (!LOCAL_ANALYSIS) return { status: "unavailable", note: "No local analysis is available." };
    const findings = [];
    for (const outcome of HabitLens.OUTCOMES) {
      const result = LOCAL_ANALYSIS.outcomes[outcome];
      for (const [habit, effect] of Object.entries(result.effects || {})) {
        if (effect.status !== "ok") continue;
        findings.push({
          habit: FACTOR_LABELS[habit][0],
          outcome: OUTCOME_LABELS[outcome],
          estimate: effect.estimate,
          interval: effect.interval,
          adjusted_p_value: effect.adjusted_p_value,
          verdict: effect.verdict,
          observations: result.aligned_observations,
        });
      }
    }
    return {
      method: "personal Ridge regression adjusted for linear calendar time, with five-day block bootstrap",
      status: "available",
      findings,
      note: "These are observational associations, not causal findings. Missing calendar days are not imputed.",
    };
  }

  function makeServerInsightView(analysis, outcome) {
    const result = analysis?.outcomes?.[outcome];
    if (!result) return null;
    const effects = {};
    for (const [habit, effect] of Object.entries(result.effects || {})) {
      if (effect.status !== "ok") continue;
      effects[habit] = {
        b: effect.estimate,
        lo: effect.interval?.[0],
        hi: effect.interval?.[1],
        p: effect.p_value,
        q: effect.adjusted_p_value,
        text: `${FACTOR_LABELS[habit]?.[0] || habit}: ${effect.verdict.replaceAll("_", " ")} association with ${OUTCOME_LABELS[outcome]}.`,
      };
    }
    return {
      status: result.status,
      outcome,
      effects,
      days: result.complete_days,
      aligned_observations: result.aligned_observations,
      unavailable_factors: Object.entries(result.effects || {})
        .filter(([, effect]) => effect.status === "no_variation")
        .map(([habit]) => habit),
      message: result.status === "ok"
        ? `${result.aligned_observations} calendar-aligned next-day observations from ${result.complete_days} complete days; ${result.missing_calendar_days_between_records || 0} missing calendar days between recorded dates were left unfilled.`
        : `${result.aligned_observations} aligned observations; at least ${result.minimum_days} are required, with adjacent dates for lagged analysis.`,
      disclaimer: "Ridge estimates are observational associations. Studentized five-day block-bootstrap intervals and null residual block-bootstrap p-values are exploratory; they do not prove causation.",
      method: result.method,
    };
  }

  function completedDayCount() {
    const result = LOCAL_ANALYSIS?.outcomes?.[OUT];
    return result?.complete_days || 0;
  }

  function analysisSignature(records) {
    return JSON.stringify(records.map((record) => [
      record.d,
      ...HabitLens.HABITS.map((habit) => record[habit] ?? null),
      ...HabitLens.OUTCOMES.map((outcome) => record[outcome] ?? null),
      Array.isArray(record.context_tags) ? record.context_tags.slice().sort() : null,
    ]));
  }

  function recommendationItems() {
    if (!LOCAL_ANALYSIS) return [];
    const analyses = Object.fromEntries(["mood", "energy"].map((outcome) => [
      outcome,
      LOCAL_ANALYSIS.outcomes[outcome],
    ]));
    return HabitLens.supportedHabitChanges(analyses).map((change) => {
      const factor = change.habit;
      const first = change.findings[0];
      const effect = first.effect;
      const direction = change.direction > 0 ? "higher" : "lower";
      const action = change.direction > 0 ? "a modest increase" : "a modest reduction";
      const outcomes = change.outcomes.map((outcome) => OUTCOME_LABELS[outcome].toLowerCase());
      const intervals = change.findings.map(({ outcome, effect: finding }) =>
        `${OUTCOME_LABELS[outcome]} ${finding.interval.map((value) => value.toFixed(2)).join(" to ")}`
      ).join("; ");
      return {
        id: factor,
        habit_key: factor,
        pattern: `Higher ${FACTOR_LABELS[factor][0].toLowerCase()} was associated with ${direction} ${outcomes.join(" and ")}.`,
        action: `Consider testing ${action} in ${FACTOR_LABELS[factor][0].toLowerCase()} rather than treating this association as a proven effect.`,
        target_text: `Start with a small, safe change to ${FACTOR_LABELS[factor][0].toLowerCase()} and keep the rest of your routine as stable as practical.`,
        measurement: `Track ${outcomes.join(" and ")} on the following day and record whether you followed the planned change.`,
        confidence: `Exploratory; adjusted p=${effect.adjusted_p_value.toFixed(3)}; nominal bootstrap-t intervals: ${intervals}`,
        estimate: effect.estimate,
        outcomes: change.outcomes,
      };
    }).slice(0, 4);
  }

  function updateGoalsSummary() {
    const metricByGoal = {
      sleep_schedule: "sleep",
      physical_activity: "act",
      screen_time: "screen",
      social_interaction: "soc",
      stress_management: "stress",
      caffeine: "caf",
      sleep: "sleep",
      act: "act",
      screen: "screen",
      soc: "soc",
      stress: "stress",
      caf: "caf",
    };
    const completions = HABIT_GOALS.map(async (goal) => {
      const entries = (await HabitLensStore.all("completions", CURRENT_USER_ID))
        .filter((entry) => entry.goal_id === goal.id);
      const known = entries.length;
      const completed = entries.filter((entry) => entry.status === "completed").length;
      const partial = entries.filter((entry) => entry.status === "partial").length;
      const expected = Math.max(0, Math.min(
        (new Date(`${goal.end_day}T00:00:00Z`) - new Date(`${goal.start_day}T00:00:00Z`)) / 86400000 + 1,
        Math.floor((Date.now() - new Date(`${goal.start_day}T00:00:00Z`)) / 86400000) + 1
      ));
      const sorted = entries.filter((entry) => entry.status === "completed")
        .map((entry) => entry.day).sort();
      const metric = metricByGoal[goal.habit_key];
      const baselineStart = dateAdd(goal.start_day, -7);
      const baseline = metric
        ? mean(D.filter((record) => record.d >= baselineStart && record.d < goal.start_day).map((record) => record[metric]))
        : null;
      const latest = metric
        ? mean(D.filter((record) => record.d >= goal.start_day && record.d <= localToday()).slice(-7).map((record) => record[metric]))
        : null;
      let streak = 0;
      let best = 0;
      let previous = null;
      for (const day of sorted) {
        streak = previous && dateAdd(previous, 1) === day ? streak + 1 : 1;
        best = Math.max(best, streak);
        previous = day;
      }
      return {
        ...goal,
        adherence_percent: known ? Math.round((completed + partial * 0.5) * 1000 / known) / 10 : null,
        current_streak: streak,
        best_streak: best,
        missing_observations: Math.max(0, expected - known),
        baseline_value: baseline,
        latest_value: latest,
        outcome_metric: metric || null,
      };
    });
    return Promise.all(completions);
  }

  function experimentResult(experiment) {
    const schedule = Array.isArray(experiment.schedule) ? experiment.schedule : [];
    if (experiment.source === "legacy_import") {
      return {
        status: "legacy_import",
        message: "The legacy schedule was preserved. Its original result and outcome-alignment assumptions were not included in the migration export, so it is not re-evaluated here.",
        valid_observations: 0,
        missing_observations: schedule.length,
      };
    }
    const outcomes = schedule.map((_, index) => {
      const day = dateAdd(experiment.start_day, index + 1);
      const checkin = D.find((record) => record.d === day);
      return finite(checkin?.[experiment.outcome]) ? checkin[experiment.outcome] : null;
    });
    const adherence = experiment.adherence || {};
    const adherenceEntries = Object.entries(adherence);
    const elapsedAssignmentDays = schedule.filter((_, index) =>
      dateAdd(experiment.start_day, index) <= localToday()
    ).length;
    const unreportedAdherenceDays = Math.max(0, elapsedAssignmentDays - adherenceEntries.length);
    const adherencePercent = adherenceEntries.length
      ? Math.round(adherenceEntries.filter(([, followed]) => followed).length * 1000 / adherenceEntries.length) / 10
      : null;
    const assignmentDays = schedule.map((condition, index) => ({
      condition,
      record: D.find((row) => row.d === dateAdd(experiment.start_day, index)),
    })).filter((item) => item.record);
    const actualOn = assignmentDays.filter((item) => item.condition === 1)
      .map((item) => item.record[experiment.factor]).filter(finite);
    const actualOff = assignmentDays.filter((item) => item.condition === 0)
      .map((item) => item.record[experiment.factor]).filter(finite);
    const onMean = mean(actualOn);
    const offMean = mean(actualOff);
    if (experiment.status === "withdrawn") {
      return {
        status: "withdrawn",
        message: "Withdrawn before the planned end; the schedule and existing records are retained, and no completion test is reported.",
        valid_observations: outcomes.filter(finite).length,
        missing_observations: outcomes.length - outcomes.filter(finite).length,
        adherence_percent: adherencePercent,
        unreported_adherence_days: unreportedAdherenceDays,
      };
    }
    const outcomeEndDay = dateAdd(experiment.end_day, 1);
    const completed = outcomeEndDay <= localToday();
    if (!completed) {
      return {
        status: experiment.status === "withdrawn" ? "withdrawn" : "running",
        message: experiment.status === "withdrawn"
          ? "Withdrawn; the original randomized schedule and existing records are retained."
          : "In progress. Record daily check-ins and separately report whether you followed the assignment.",
        valid_observations: outcomes.filter(finite).length,
        missing_observations: outcomes.length - outcomes.filter(finite).length,
        adherence_percent: adherencePercent,
        unreported_adherence_days: unreportedAdherenceDays,
        manipulation_check: onMean !== null && offMean !== null ? { on_mean: onMean, off_mean: offMean, difference: onMean - offMean } : null,
      };
    }
    const test = HabitLens.permutationTest(schedule, outcomes, {
      seed: Number(experiment.seed) || 1,
      resamples: 400,
    });
    if (test.status !== "ok") {
      return {
        ...test,
        status: "inconclusive",
        message: test.status === "insufficient_randomization_support"
          ? "The observed missing-data pattern leaves too few valid randomized assignments for inference."
          : test.status === "inference_unavailable"
            ? "A randomization confidence interval could not be estimated; treat this experiment as inconclusive."
            : "There are not enough observed outcomes in both conditions to compare them.",
        adherence_percent: adherencePercent,
        unreported_adherence_days: unreportedAdherenceDays,
      };
    }
    const intervalSupports = test.confidence_interval
      && (test.confidence_interval[0] > 0 || test.confidence_interval[1] < 0);
    const testsDisagree = (test.p_value <= 0.05) !== Boolean(intervalSupports);
    const evidence = testsDisagree
      ? "The permutation test and its randomization interval do not agree; this result is inconclusive."
      : test.p_value <= 0.05
      ? test.estimate > 0 ? "Evidence suggests the selected ON assignment may be associated with a higher outcome."
        : "Evidence suggests the selected ON assignment may be associated with a lower outcome."
      : "No clear difference was detected; this does not establish that the conditions are equivalent.";
    return {
      ...test,
      status: test.valid_observations < 14 || testsDisagree ? "inconclusive" : "completed",
      message: evidence,
      adherence_percent: adherencePercent,
      unreported_adherence_days: unreportedAdherenceDays,
      manipulation_check: onMean !== null && offMean !== null ? { on_mean: onMean, off_mean: offMean, difference: onMean - offMean } : null,
    };
  }

  function localReply(message) {
    const lower = message.toLowerCase();
    if (HabitLens.isMedicalQuestion(message)) {
      return "I can't provide medical advice or diagnose symptoms. I can only describe your recorded habits and non-clinical outcomes.";
    }
    if (!HabitLens.isSupportedQuestion(message)) {
      return "I can answer questions about your recorded mood, energy, sleep, habits, analysis, goals, and experiments. I cannot answer unrelated or medical questions.";
    }
    const recent = D.slice(-7);
    const values = {
      mood: mean(recent.map((record) => record.mood)),
      energy: mean(recent.map((record) => record.energy)),
      sleep: mean(recent.map((record) => record.sleep)),
    };
    const mentions = {
      mood: /mood|feel|feeling|sad|happy/.test(lower),
      energy: /energy|tired|fatigue|low/.test(lower),
      sleep: /sleep|rest/.test(lower),
      screen: /screen|phone/.test(lower),
      act: /activity|exercise|movement/.test(lower),
      stress: /stress|stressed|anxious|anxiety/.test(lower),
      caf: /caffeine|coffee/.test(lower),
      soc: /social|people|contact/.test(lower),
    };
    const requestedOutcomes = ["mood", "energy", "sleep"].filter((outcome) => mentions[outcome]);
    const requestedFactors = HabitLens.HABITS.filter((habit) => mentions[habit] || (
      habit === "act" && mentions.act
    ));
    const answer = [];
    if (!D.length) return "There are no check-ins stored on this device yet. Add real daily check-ins before I summarize your personal data.";
    if (requestedOutcomes.length) {
      const parts = requestedOutcomes
        .filter((outcome) => values[outcome] !== null)
        .map((outcome) => `${OUTCOME_LABELS[outcome].toLowerCase()} averaged ${values[outcome].toFixed(1)} across ${recent.filter((record) => finite(record[outcome])).length} recorded values in the latest 7 check-ins`);
      answer.push(parts.length
        ? `Your recent records show ${parts.join("; ")}.`
        : "The relevant outcome was not recorded in your latest check-ins.");
    }
    const availableRowsByOutcome = Object.fromEntries(HabitLens.OUTCOMES.map((outcome) => [
      outcome,
      LOCAL_ANALYSIS?.outcomes?.[outcome]?.aligned_observations || 0,
    ]));
    const requestedForAnalysis = requestedOutcomes.length ? requestedOutcomes : ["mood", "energy"];
    const insufficientOutcomes = requestedForAnalysis.filter((outcome) =>
      availableRowsByOutcome[outcome] < HabitLens.MIN_DAYS
    );
    if (insufficientOutcomes.length) {
      answer.push(insufficientOutcomes.map((outcome) =>
        `Your local history has ${availableRowsByOutcome[outcome]} valid adjacent-date ${OUTCOME_LABELS[outcome].toLowerCase()} pairs; at least ${HabitLens.MIN_DAYS} are required before estimating personal lagged relationships.`
      ).join(" "));
    }
    const results = [];
    for (const outcome of requestedForAnalysis) {
      const analysis = LOCAL_ANALYSIS?.outcomes?.[outcome];
      for (const habit of requestedFactors.length ? requestedFactors : HabitLens.HABITS) {
        const effect = analysis?.effects?.[habit];
        if (effect?.status === "ok") results.push({ habit, outcome, effect });
      }
    }
    const supported = results.filter((item) =>
      (item.effect.global_bh_flag ?? item.effect.bh_flag)
      && item.effect.interval
      && (item.effect.interval[0] > 0 || item.effect.interval[1] < 0)
    );
    if (supported.length) {
      answer.push("Personal model results: " + supported.slice(0, 3).map(({ habit, outcome, effect }) =>
        `${FACTOR_LABELS[habit][0]} was associated with ${effect.estimate >= 0 ? "higher" : "lower"} next-day ${OUTCOME_LABELS[outcome].toLowerCase()} (estimate ${effect.estimate.toFixed(2)} per ${FACTOR_LABELS[habit][1]}, nominal 95% block-bootstrap interval ${effect.interval[0].toFixed(2)} to ${effect.interval[1].toFixed(2)}, exploratory BH-adjusted p=${effect.adjusted_p_value.toFixed(3)})`
      ).join("; ") + ".");
    } else if (requestedForAnalysis.some((outcome) => availableRowsByOutcome[outcome] >= HabitLens.MIN_DAYS)) {
      answer.push("For outcomes with sufficient data, the current analysis did not find an association that met its uncertainty and multiple-testing evidence rules for that question. This is not proof of no effect.");
    }
    const activeGoals = HABIT_GOALS.filter((goal) => goal.status === "active");
    if (/goal|progress|adherence/.test(lower)) {
      answer.push(activeGoals.length
        ? `You have ${activeGoals.length} active goal${activeGoals.length === 1 ? "" : "s"} stored on this device: ${activeGoals.map((goal) => `${goal.title}${goal.adherence_percent === null ? " (no adherence entries yet)" : ` (${goal.adherence_percent}% reported adherence)`}`).join(", ")}. Goal completion is descriptive and is not a causal experiment.`
        : "No active habit goals are stored on this device.");
    }
    const experiments = EXPERIMENTS.filter((experiment) => experiment.status !== "withdrawn");
    if (/experiment|test|does .* help/.test(lower)) {
      answer.push(experiments.length
        ? `Local experiment records: ${experiments.slice(0, 3).map((experiment) => {
          const result = experiment.result || {};
          const effect = Number.isFinite(result.estimate)
            ? ` ON − OFF estimate ${result.estimate.toFixed(2)}, 95% randomization interval ${result.confidence_interval?.map((value) => value.toFixed(2)).join(" to ") || "unavailable"}, permutation p=${result.p_value.toFixed(3)}`
            : "";
          const adherence = result.adherence_percent === null || result.adherence_percent === undefined
            ? "adherence not reported"
            : `${result.adherence_percent}% reported adherence`;
          return `${FACTOR_LABELS[experiment.factor]?.[0] || experiment.factor} on ${OUTCOME_LABELS[experiment.outcome] || experiment.outcome}: ${result.status || "running"}; ${result.valid_observations || 0} valid and ${result.missing_observations || 0} missing outcomes; ${adherence}.${effect} ${result.message || ""}`;
        }).join(" ")} The test adjusts for a linear calendar trend; carryover, nonlinear trends, nonadherence, and missingness may still limit interpretation.`
        : "No personal experiment is stored yet. You can create a randomized schedule to test a specific change.");
    }
    if (/recommendation|what should i change|what should i do/.test(lower)) {
      answer.push(HABIT_RECOMMENDATIONS.length
        ? `Your current evidence-linked next steps are: ${HABIT_RECOMMENDATIONS.slice(0, 2).map((item) => item.action).join(" ")}`
        : "No change is currently supported by the exploratory evidence rule. Continue collecting complete data or consider a randomized experiment.");
    }
    answer.push("These summaries describe your recorded data, not a diagnosis or proof that a habit caused an outcome.");
    return answer.join(" ");
  }

  async function persistChatMessage(conversationId, role, content) {
    const id = newId("message");
    await HabitLensStore.put("messages", CURRENT_USER_ID, id, {
      id,
      conversation_id: conversationId,
      role,
      content,
      created_at: new Date().toISOString(),
    });
  }

  async function rebuildConversationList() {
    const conversations = await HabitLensStore.all("conversations", CURRENT_USER_ID);
    const messages = await HabitLensStore.all("messages", CURRENT_USER_ID);
    CHAT_CONVERSATIONS = conversations.map((conversation) => ({
      ...conversation,
      message_count: messages.filter((message) =>
        conversation.id.toString().startsWith("legacy-")
          ? message.conversation_id === Number(conversation.id.toString().slice(7))
          : message.conversation_id === conversation.id
      ).length,
    })).sort((a, b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
  }

  function formatEffect(effect, factor) {
    const scale = UI_UNIT_SCALE[factor] || 1;
    return {
      estimate: effect.estimate * scale,
      lower: effect.interval[0] * scale,
      upper: effect.interval[1] * scale,
    };
  }

  window.shell = function (...args) {
    let output = previousShell(...args);
    if (MODE === "personal") {
      output = output.replace("</header>", `</header><div class="localPrivacyNotice" role="note">Personal check-ins, analyses, goals, experiments, and chat history are stored in this browser’s IndexedDB and are not synchronized to the server. Keep this browser profile private and export a backup.</div>`);
    }
    return output;
  };

  window.modeControls = function () {
    const controls = previousModeControls();
    if (MODE !== "personal") return controls;
    return controls
      .replace("Export Data", "Export Encrypted Backup")
      + `<button class="modeBtn" onclick="importPersonalBackup()">Import Encrypted Backup</button>`;
  };

  window.loadApiData = async function () {
    MODE = "personal";
    try {
      const meResponse = await fetch("/api/auth/me");
      if (!meResponse.ok) throw new Error("Could not verify session");
      const me = await meResponse.json();
      if (!me.authenticated) {
        API_READY = false;
        CURRENT_USER_ID = "";
        clearSessionState();
        showAuth(false);
        return;
      }
      const userId = me.user_id;
      if (!userId) throw new Error("Account identity was not returned; local data cannot be safely partitioned.");
      CURRENT_USER_ID = String(userId);
      const marker = `legacy-export-v2:${CURRENT_USER_ID}`;
      if (!(await HabitLensStore.getMeta(marker))) {
        const response = await fetch("/api/export");
        const legacyData = await response.json();
        if (!response.ok) throw new Error(responseError(response, legacyData));
        await HabitLensStore.importLegacy(CURRENT_USER_ID, legacyData);
      }
      if (typeof getQueuedCheckins === "function") {
        const queued = await getQueuedCheckins();
        UNASSIGNED_QUEUE_COUNT = queued.filter((record) => record.user_id !== CURRENT_USER_ID).length;
        for (const record of queued.filter((item) => item.user_id === CURRENT_USER_ID)) {
          await HabitLensStore.saveCheckin(CURRENT_USER_ID, {
            ...record,
            context_tags: Array.isArray(record.context_tags) ? record.context_tags : null,
            context_recorded: Array.isArray(record.context_tags),
            source: "offline_queue_import",
          });
        }
      }
      D = await HabitLensStore.getCheckins(CURRENT_USER_ID);
      API_READY = true;
      API_ERROR = "";
      document.getElementById("authOverlay").style.display = "none";
      await refreshServerInsights();
      await Promise.all([loadExperiments(), loadHabitData(), loadChatHistory(true), loadPilotData()]);
      go();
    } catch (error) {
      API_READY = false;
      API_ERROR = `Personal browser data could not be loaded: ${error.message}`;
      go();
      showError("authError", API_ERROR);
    }
  };

  window.refreshServerInsights = async function () {
    if (MODE === "demo") return previousRefresh();
    SERVER_INSIGHTS = null;
    INSIGHT_ERROR = "";
    INSIGHT_LOADING = true;
    if (!API_READY) {
      INSIGHT_LOADING = false;
      return;
    }
    go();
    try {
      const signature = analysisSignature(D);
      if (!LOCAL_ANALYSIS || signature !== LOCAL_ANALYSIS_SIGNATURE) {
        LOCAL_ANALYSIS = await postToWorker("analyze", {
          records: D,
          options: { minDays: HabitLens.MIN_DAYS, lambda: 2, block: 5, resamples: 500, seed: 20261210, q: 0.1 },
        });
        LOCAL_ANALYSIS_SIGNATURE = signature;
      }
      SERVER_INSIGHTS = makeServerInsightView(LOCAL_ANALYSIS, OUT);
    } catch (error) {
      LOCAL_ANALYSIS = null;
      SERVER_INSIGHTS = null;
      INSIGHT_ERROR = error.message;
    }
    INSIGHT_LOADING = false;
    await loadHabitData();
    await loadExperiments();
    go();
  };

  window.requestWhatIf = async function () {
    WHATIF_RESULT = null;
    WHATIF_ERROR = "";
    WHATIF_LOADING = false;
    const estimate = E()?.[wf.f];
    const option = OPT[wf.f]?.[Math.min(wf.i, (OPT[wf.f]?.length || 1) - 1)];
    if (!estimate || !option) {
      WHATIF_ERROR = SERVER_INSIGHTS?.message || "A local estimate is not available for this factor.";
      go();
      return;
    }
    const change = estimate.b * option[1];
    const interval = [estimate.lo * option[1], estimate.hi * option[1]].sort((a, b) => a - b);
    WHATIF_RESULT = {
      mode: MODE,
      factor: wf.f,
      input_change: option[1],
      outcome: OUT,
      change,
      lo: interval[0],
      hi: interval[1],
      note: "Illustrative observational projection from your local Ridge model; it is not causal or a medical prediction.",
    };
    go();
  };

  window.save = async function () {
    if (MODE === "demo") return;
    const day = document.getElementById("local-date")?.value;
    const message = document.getElementById("local-save-message");
    if (!localDate(day) || day > localToday()) {
      if (message) message.textContent = "Choose a valid date no later than today.";
      return;
    }
    const fieldIds = ["mood", "energy", "anx", "sleep", "sq", "stress", "act", "screen", "soc", "caf"];
    const record = { d: day, context_tags: [], context_recorded: true };
    for (const key of fieldIds) {
      const input = document.getElementById(`local-${key}`);
      if (!input) continue;
      if (input.value === "") {
        record[key] = null;
        continue;
      }
      const value = Number(input.value);
      if (!input.checkValidity() || !Number.isFinite(value)) {
        input.reportValidity();
        return;
      }
      record[key] = value;
    }
    record.context_tags = CONTEXT_LABELS
      .filter(([tag]) => document.getElementById(`context-${tag}`)?.checked)
      .map(([tag]) => tag);
    if (!["mood", "energy", "sleep", "stress", "act", "screen", "caf", "soc"].some((key) => finite(record[key]))) {
      if (message) message.textContent = "Record at least one real value; blank fields remain missing.";
      return;
    }
    let checkinSaved = false;
    try {
      await HabitLensStore.saveCheckin(CURRENT_USER_ID, record);
      checkinSaved = true;
      const historyId = `${day}:${new Date().toISOString()}`;
      await HabitLensStore.put("checkin_history", CURRENT_USER_ID, historyId, {
        ...record,
        recorded_at: historyId.slice(day.length + 1),
      });
      D = await HabitLensStore.getCheckins(CURRENT_USER_ID);
      if (message) message.textContent = "Saved to this browser only.";
      await refreshServerInsights();
      location.hash = "#dashboard";
    } catch (error) {
      if (checkinSaved) {
        D = await HabitLensStore.getCheckins(CURRENT_USER_ID);
        if (message) message.textContent = `Check-in saved, but history/analysis refresh failed: ${error.message}`;
      } else if (message) message.textContent = `Save failed: ${error.message}`;
    }
  };

  window.checkin = function () {
    if (MODE === "demo") return previousCheckin();
    const day = new URLSearchParams(location.search).get("date") || localToday();
    const existing = D.find((record) => record.d === day) || {};
    const context = Array.isArray(existing.context_tags) ? existing.context_tags : [];
    const contextInputs = CONTEXT_LABELS.map(([tag, label]) =>
      `<label class="contextOption"><input id="context-${tag}" type="checkbox" ${context.includes(tag) ? "checked" : ""}>${htmlText(label)}</label>`
    ).join("");
    const fields = [
      valueInput("mood", "Mood", 1, 5, 1, "1 low–5 high", existing.mood),
      valueInput("energy", "Energy", 1, 5, 1, "1 low–5 high", existing.energy),
      valueInput("sleep", "Sleep duration", 0, 14, 0.1, "hours", existing.sleep),
      valueInput("sq", "Sleep quality", 0, 3, 1, "0 poor–3 excellent", existing.sq),
      valueInput("stress", "Stress", 1, 5, 1, "1 low–5 high", existing.stress),
      valueInput("act", "Physical activity", 0, 1440, 1, "minutes", existing.act),
      valueInput("screen", "Screen time", 0, 24, 0.1, "hours", existing.screen),
      valueInput("soc", "Social interaction", 0, 5, 1, "0 none–5 very high", existing.soc),
      valueInput("caf", "Caffeine", 0, 15, 1, "cups", existing.caf),
    ].join("");
    const count = LOCAL_ANALYSIS?.outcomes?.mood?.aligned_observations || 0;
    return shell("checkin", "Daily Check-In", "Blank values stay missing; only values you enter are saved.", `
      <div class="grid gc"><section class="card localCheckin">
        <label class="localField">Date <input id="local-date" type="date" max="${localToday()}" value="${htmlText(day)}"></label>
        <div class="localFields">${fields}</div>
        <fieldset class="contextGroup"><legend>Relevant context for today</legend><div class="contextOptions">${contextInputs}</div><div class="mut">Selected tags are used as context indicators, not as diagnoses.</div></fieldset>
        <div id="local-save-message" role="status" class="mut"></div>
        <button class="btn" type="button" onclick="save()">Save check-in on this device</button>
      </section><aside class="card"><h3>Personal data sufficiency</h3><div class="big">${count} / 21</div><div class="mut">Valid adjacent-date habit/outcome pairs for lagged analysis. Missing dates and fields are never filled with zero.</div><div class="mut" style="margin-top:12px">At least 21 aligned pairs are required (usually 22 consecutive complete calendar days).</div></aside></div>
    `);
  };

  window.dash = function () {
    if (MODE === "demo") return previousDash();
    const recent = D.slice(-14);
    const latest = D[D.length - 1];
    const count = LOCAL_ANALYSIS?.outcomes?.mood?.aligned_observations || 0;
    const summaries = latest ? [
      ["Mood", latest.mood, "/ 5"],
      ["Energy", latest.energy, "/ 5"],
      ["Sleep", latest.sleep, "hours"],
    ] : [];
    const cards = summaries.map(([label, value, unit]) =>
      `<div class="card stat"><b class="l">${label}</b><div class="big">${finite(value) ? Number(value).toFixed(1) : "Not recorded"} <small>${finite(value) ? unit : ""}</small></div><div class="mut">${latest.d}</div></div>`
    ).join("");
    const summariesByOutcome = ["mood", "energy", "sleep"].map((outcome) => {
      const available = LOCAL_ANALYSIS?.outcomes?.[outcome]?.aligned_observations || 0;
      const effects = LOCAL_ANALYSIS?.outcomes?.[outcome]?.effects || {};
      const robust = Object.entries(effects).filter(([, effect]) =>
        effect.status === "ok"
        && effect.bh_flag
        && effect.interval
        && (effect.interval[0] > 0 || effect.interval[1] < 0)
      );
      return `<div class="localFinding"><b>${OUTCOME_LABELS[outcome]}</b><span>${available} aligned pairs · ${robust.length ? `${robust.length} association${robust.length === 1 ? "" : "s"} met the exploratory evidence rule` : "no clear adjusted association detected"}</span></div>`;
    }).join("");
    const trendRows = recent.map((record) =>
      `<tr><td>${record.d}</td><td>${finite(record.mood) ? record.mood.toFixed(1) : "—"}</td><td>${finite(record.energy) ? record.energy.toFixed(1) : "—"}</td><td>${finite(record.sleep) ? record.sleep.toFixed(1) : "—"}</td></tr>`
    ).join("");
    return shell("dashboard", "Your HabitLens", "Your check-ins and personal analyses stay in this browser.", `
      ${D.length ? `<div class="grid g4">${cards}</div>` : `<div class="card"><h3>Welcome to your local wellness dashboard</h3><div class="mut">No check-ins are stored yet. Add actual observations to begin; the app will not fill in demo values.</div><a class="btn" href="#checkin">Add daily check-in</a></div>`}
      <div class="grid gd1"><section class="card"><h3>Personal analysis status</h3><div class="big">${count} / 21 aligned pairs</div><div class="mut">${SERVER_INSIGHTS?.message || "Collect complete adjacent-day data before interpreting personal relationships."}</div><div class="mut" style="margin-top:8px">Observational associations do not prove causation. Confidence intervals and adjusted p-values are shown in Insights.</div><a class="btn" href="#insights" style="margin-top:12px">View personal insights</a></section>
      <section class="card"><h3>Findings by outcome</h3>${summariesByOutcome}</section></div>
      <section class="card"><h3>Recent recorded check-ins</h3>${trendRows ? `<div style="overflow:auto"><table><tr><th>Date</th><th>Mood</th><th>Energy</th><th>Sleep hours</th></tr>${trendRows}</table></div>` : '<div class="mut">No observations yet.</div>'}</section>
      ${UNASSIGNED_QUEUE_COUNT ? `<div class="mut" role="note">${UNASSIGNED_QUEUE_COUNT} older offline check-in(s) have no account identifier. They were not imported or synced to avoid assigning another account’s data. Export data for review before removing this browser profile.</div>` : ""}
    `, `${dpill}<a class="btn" href="#checkin">+ Daily Check-in</a>`);
  };

  window.insights = function () {
    if (MODE === "demo") return previousInsights();
    const result = LOCAL_ANALYSIS?.outcomes?.[OUT];
    const count = result?.aligned_observations || 0;
    const rows = result?.effects ? Object.entries(result.effects).map(([habit, effect]) => {
      const label = FACTOR_LABELS[habit][0];
      const unit = FACTOR_LABELS[habit][1];
      const value = effect.status === "ok" ? formatEffect(effect, habit) : null;
      const evidence = effect.status === "no_variation"
        ? "Not estimable: no variation"
        : effect.status === "ok"
          ? `${effect.verdict.replaceAll("_", " ")} · BH-adjusted p ${effect.adjusted_p_value.toFixed(3)}`
          : "Insufficient evidence";
      return `<tr><td>${htmlText(label)} <span class="mut">(per ${habit === "act" ? "+30 min" : `+1 ${unit}`})</span></td><td>${value ? `${value.estimate >= 0 ? "+" : ""}${value.estimate.toFixed(2)}` : "—"}</td><td>${value ? `${value.lower.toFixed(2)} to ${value.upper.toFixed(2)}` : "—"}</td><td>${htmlText(evidence)}</td></tr>`;
    }).join("") : "";
    const message = INSIGHT_ERROR
      ? `Local analysis failed: ${htmlText(INSIGHT_ERROR)}`
      : result?.status === "ok"
        ? `${count} valid adjacent-date observations from ${result.complete_days} complete days were used; ${result.missing_calendar_days_between_records || 0} missing calendar days between recorded dates were left unfilled.`
        : `${count} valid adjacent-date observations. At least ${HabitLens.MIN_DAYS} are required; missing dates and incomplete prior-day records break pairs.`;
    return shell("insights", "Personal Insights", "Lagged within-person associations with uncertainty; not causal conclusions.", `
      <div class="card localAnalysisSummary"><h3>On-device analysis</h3><div class="mut">${message}</div><div class="mut">Ridge regression (λ=2), standardized predictors, previous-day habit values, prior outcome where distinct, context tags, and a linear calendar-time trend. Five-day moving-block bootstrap-t intervals use HAC studentization; residual block-bootstrap p-values and Benjamini–Hochberg correction across available habit/outcome tests remain exploratory.</div></div>
      <div class="card"><label>Outcome <select onchange="OUT=this.value;refreshServerInsights()">${HabitLens.OUTCOMES.map((outcome) => `<option value="${outcome}" ${outcome === OUT ? "selected" : ""}>${OUTCOME_LABELS[outcome]}</option>`).join("")}</select></label>
        <div style="overflow:auto;margin-top:12px"><table><tr><th>Previous-day factor</th><th>Estimate</th><th>Nominal 95% block-bootstrap interval</th><th>Evidence</th></tr>${rows || `<tr><td colspan="4">${message}</td></tr>`}</table></div>
      </div>
      <div class="grid gd1"><div class="card"><h3>Context and missing data</h3><div class="mut">The model includes all six previous-day factors, context tags, and a context-not-recorded indicator. It also adjusts for the prior outcome when that is not already represented by a factor (prior sleep is the sleep factor). Only adjacent calendar days are paired; missing values and dates are not imputed or set to zero.</div></div>
      <div class="card"><h3>Interpretation</h3><div class="mut">A non-zero estimate describes an adjusted association in this person's recorded history. Intervals are nominal and the five-day bootstrap has not been fully calibrated. In paired 200-trial synthetic tests, its coverage was 81% under a null with 20% calendar gaps and 62.8% for a positive effect with 30% gaps. These synthetic rates are not predictions for this account; they show intervals can understate uncertainty when dates are missing. Adjusted p-values and intervals are exploratory, depend on assumptions, cannot remove unmeasured confounding, and do not establish causality.</div></div></div>
    `, `<span class="dp">${x("d_cal", 24)}${count} aligned pairs</span>`);
  };

  window.loadExperiments = async function () {
    if (MODE === "demo") return;
    EXPERIMENT_ERROR = "";
    try {
      EXPERIMENTS = await HabitLensStore.all("experiments", CURRENT_USER_ID);
      EXPERIMENTS = EXPERIMENTS.map((experiment) => ({ ...experiment, result: experimentResult(experiment) }))
        .sort((a, b) => a.start_day.localeCompare(b.start_day));
    } catch (error) {
      EXPERIMENTS = [];
      EXPERIMENT_ERROR = error.message;
    }
  };

  window.experimentPage = function () {
    if (MODE === "demo") return previousExperimentPage();
    const cards = EXPERIMENTS.map((experiment) => {
      const schedule = experiment.schedule || [];
      const adherence = experiment.adherence || {};
      const days = schedule.map((assignment, index) => {
        const day = dateAdd(experiment.start_day, index);
        const reported = Object.prototype.hasOwnProperty.call(adherence, day);
        const outcomeDate = dateAdd(day, 1);
        const outcome = D.find((record) => record.d === outcomeDate)?.[experiment.outcome];
        return `<li>${day}: <b>${assignment ? "ON" : "OFF"}</b> · next-day ${htmlText(OUTCOME_LABELS[experiment.outcome])} (${outcomeDate}): ${finite(outcome) ? outcome : "missing"} · ${reported ? (adherence[day] ? "followed" : "not followed") : "adherence not reported"}</li>`;
      }).join("");
      const today = localToday();
      const available = schedule.map((_, index) => dateAdd(experiment.start_day, index))
        .filter((day) => day <= today);
      const firstAdherenceDay = available[0];
      const form = available.length && experiment.status !== "withdrawn"
        ? `<div class="adherenceForm"><label>Day <select id="adherence-day-${htmlText(experiment.id)}" onchange="syncExperimentAdherence('${htmlText(experiment.id)}')">${available.map((day) => `<option value="${day}">${day}${Object.prototype.hasOwnProperty.call(adherence, day) ? " (update)" : ""}</option>`).join("")}</select></label><label><input id="adherence-followed-${htmlText(experiment.id)}" type="checkbox" ${adherence[firstAdherenceDay] ? "checked" : ""}> I followed this day’s assignment</label><button class="btn" onclick="recordExperimentAdherence('${htmlText(experiment.id)}')">Save adherence</button></div>`
        : "";
      const result = experiment.result || {};
      const manipulation = result.manipulation_check
        ? `<div class="mut">Manipulation check: factor mean on ON days ${result.manipulation_check.on_mean.toFixed(2)} vs OFF days ${result.manipulation_check.off_mean.toFixed(2)}. Self-report and recorded values do not prove compliance.</div>`
        : "";
      return `<article class="card experimentCard"><div class="ch"><h3>${htmlText(FACTOR_LABELS[experiment.factor]?.[0] || experiment.factor)} · ${experiment.direction > 0 ? "increase" : "decrease"}</h3><span class="sp"></span><b>${htmlText(result.status || "running")}</b></div><p>${htmlText(experiment.plan || "")}</p><p class="mut">${experiment.start_day} to ${experiment.end_day} · outcome ${htmlText(OUTCOME_LABELS[experiment.outcome] || experiment.outcome)} · randomized balanced schedule · ${result.valid_observations || 0} valid outcomes · ${result.missing_observations || 0} missing</p><p>${htmlText(result.message || "Experiment is in progress.")}</p><div class="mut">${result.adherence_percent === null || result.adherence_percent === undefined ? "Adherence not reported" : `${result.adherence_percent}% of reported assignment days followed`} · ${result.unreported_adherence_days || 0} elapsed days without adherence reports</div>${result.estimate !== undefined ? `<div class="mut">ON − OFF estimate ${result.estimate.toFixed(2)} · 95% randomization interval ${result.confidence_interval?.map((value) => value.toFixed(2)).join(" to ") || "unavailable"} · permutation p=${result.p_value.toFixed(3)} · ${result.resamples} permutations. Interval assumes a constant additive effect and no carryover; the estimate adjusts for a linear time trend, not nonlinear trends or nonadherence.</div>` : ""}${manipulation}<details><summary>View immutable assigned schedule</summary><ol>${days}</ol></details>${form}${experiment.status !== "withdrawn" && experiment.end_day >= today ? `<button class="modeBtn" onclick="withdrawExperiment('${htmlText(experiment.id)}')">Withdraw experiment</button>` : ""}</article>`;
    }).join("");
    return shell("experiments", "Personal Experiments", "Randomized schedules are a tracking aid, not a guarantee of statistical power.", `
      <section class="card experimentCreate"><h3>Create a personal habit experiment</h3><p class="mut">A typical plan is six weeks (42 days). ON and OFF are randomized, approximately balanced assignments. Keep your regular routine on OFF days. Do not use this to change medication or treatment. The schedule cannot be edited after it starts.</p>
        <div class="experimentFields"><label>Habit <select id="experiment-factor">${HabitLens.HABITS.map((factor) => `<option value="${factor}">${FACTOR_LABELS[factor][0]}</option>`).join("")}</select></label>
        <label>ON assignment <select id="experiment-direction"><option value="1">Increase the selected factor</option><option value="-1">Decrease the selected factor</option></select></label>
        <label>Outcome <select id="experiment-outcome">${["mood", "energy", "sleep"].map((outcome) => `<option value="${outcome}">${OUTCOME_LABELS[outcome]}</option>`).join("")}</select></label>
        <label>Start date <input id="experiment-start" type="date" min="${localToday()}" value="${isoOffset(1)}"></label>
        <label>Duration (14–70 days) <input id="experiment-days" type="number" min="14" max="70" value="42"></label>
        <label class="experimentPlan">Specific safe plan <textarea id="experiment-plan" minlength="8" maxlength="280" placeholder="Describe the exact habit change for ON days."></textarea></label></div>
        <div id="experiment-message" role="status" class="mut">${htmlText(EXPERIMENT_ERROR)}</div><button class="btn" onclick="createExperiment()">Create randomized schedule</button>
      </section><h2 class="experimentHeading">Your experiments</h2><div class="experimentList">${cards || '<div class="card mut">No local experiments yet.</div>'}</div>
    `);
  };

  window.createExperiment = async function () {
    const plan = document.getElementById("experiment-plan").value.trim();
    const start = document.getElementById("experiment-start").value;
    const days = Number(document.getElementById("experiment-days").value);
    if (plan.length < 8) return showError("experiment-message", "Enter a specific plan of at least 8 characters.");
    if (!localDate(start) || start < localToday()) return showError("experiment-message", "Choose a valid start date no earlier than today.");
    if (!Number.isInteger(days) || days < 14 || days > 70) return showError("experiment-message", "Duration must be between 14 and 70 days; 42 days is typical.");
    const end = dateAdd(start, days - 1);
    if (EXPERIMENTS.some((experiment) => experiment.start_day <= end && experiment.end_day >= start && experiment.status !== "withdrawn")) {
      return showError("experiment-message", "This date range overlaps an existing experiment.");
    }
    const seed = crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fffffff;
    const id = newId("experiment");
    const experiment = {
      id,
      factor: document.getElementById("experiment-factor").value,
      direction: Number(document.getElementById("experiment-direction").value),
      outcome: document.getElementById("experiment-outcome").value,
      start_day: start,
      end_day: end,
      days,
      plan,
      seed,
      schedule: HabitLens.randomizeSchedule(days, seed),
      adherence: {},
      status: "running",
      created_at: new Date().toISOString(),
      result: null,
    };
    try {
      await HabitLensStore.put("experiments", CURRENT_USER_ID, id, experiment);
      await loadExperiments();
      go();
    } catch (error) { showError("experiment-message", error.message); }
  };

  window.recordExperimentAdherence = async function (experimentId) {
    const experiment = EXPERIMENTS.find((item) => item.id === experimentId);
    if (!experiment) return;
    const day = document.getElementById(`adherence-day-${experimentId}`).value;
    const followed = document.getElementById(`adherence-followed-${experimentId}`).checked;
    const adherence = { ...(experiment.adherence || {}), [day]: followed };
    await HabitLensStore.put("experiments", CURRENT_USER_ID, experimentId, { ...experiment, adherence });
    await loadExperiments();
    go();
  };

  window.syncExperimentAdherence = function (experimentId) {
    const experiment = EXPERIMENTS.find((item) => item.id === experimentId);
    if (!experiment) return;
    const day = document.getElementById(`adherence-day-${experimentId}`).value;
    document.getElementById(`adherence-followed-${experimentId}`).checked = Boolean(experiment.adherence?.[day]);
  };

  window.withdrawExperiment = async function (experimentId) {
    const experiment = EXPERIMENTS.find((item) => item.id === experimentId);
    if (!experiment || !confirm("Withdraw this experiment? Its assignment schedule and existing observations will be retained.")) return;
    await HabitLensStore.put("experiments", CURRENT_USER_ID, experimentId, { ...experiment, status: "withdrawn" });
    await loadExperiments();
    go();
  };

  window.loadHabitData = async function () {
    HABIT_ERROR = "";
    if (MODE === "demo") {
      HABIT_ANALYSIS = null; HABIT_DASHBOARD = null; HABIT_GOALS = []; HABIT_RECOMMENDATIONS = [];
      return;
    }
    try {
      const goals = await HabitLensStore.all("goals", CURRENT_USER_ID);
      HABIT_GOALS = goals;
      HABIT_GOALS = await updateGoalsSummary();
      HABIT_RECOMMENDATIONS = recommendationItems();
      HABIT_ANALYSIS = {
        status: LOCAL_ANALYSIS?.status || "insufficient_data",
        outcomes: LOCAL_ANALYSIS?.outcomes || {},
        detected_habits: [],
        summary: { complete_days: completedDayCount() },
      };
      HABIT_DASHBOARD = {
        next_steps: HABIT_RECOMMENDATIONS.length
          ? ["Review the personal evidence and consider a small, reversible test."]
          : ["Continue recording complete check-ins; do not infer a personal effect before sufficient data."],
      };
      if (goals.length !== HABIT_GOALS.length) throw new Error("Local goal data could not be reconciled");
    } catch (error) { HABIT_ERROR = error.message; }
  };

  window.generateRecommendations = async function () {
    await loadHabitData();
    HABIT_NOTICE = HABIT_RECOMMENDATIONS.length
      ? `Generated ${HABIT_RECOMMENDATIONS.length} recommendation${HABIT_RECOMMENDATIONS.length === 1 ? "" : "s"} from personal analysis.`
      : "No recommendation is supported by the available personal evidence. Continue collecting data or consider a randomized experiment.";
    go();
  };

  window.habitPage = function () {
    if (MODE === "demo") return previousHabitPage();
    const recommendations = HABIT_RECOMMENDATIONS.map((item) =>
      `<article class="recommendationCard"><div class="mut">${htmlText(item.pattern)}</div><h3>${htmlText(item.action)}</h3><div><b>Track:</b> ${htmlText(item.measurement)}</div><div class="ci">${htmlText(item.confidence)}</div></article>`
    ).join("") || '<div class="mut">No recommendation currently meets the exploratory evidence rule. More personal data or a randomized experiment may be useful.</div>';
    const goals = HABIT_GOALS.map((goal) =>
      `<article class="habitGoal"><div class="ch"><h3>${htmlText(goal.title)}</h3><span>${htmlText(goal.status)}</span></div><div>${htmlText(goal.target_text)}</div><div class="mut">${goal.adherence_percent === null ? "No adherence entries" : `${goal.adherence_percent}% reported adherence`} · ${goal.missing_observations} unrecorded days</div><div class="mut">${goal.baseline_value === null || goal.latest_value === null ? "Not enough recorded values to compare baseline and progress." : `Descriptive ${goal.outcome_metric} average: baseline ${goal.baseline_value.toFixed(2)}; since goal start ${goal.latest_value.toFixed(2)}. This comparison does not establish cause.`}</div>${goal.status === "active" ? `<div class="adherenceForm"><input id="reason-${htmlText(goal.id)}" placeholder="Optional reason for missed/partial"><button class="btn" onclick="recordGoalCompletion('${htmlText(goal.id)}','completed')">Completed</button><button class="modeBtn" onclick="recordGoalCompletion('${htmlText(goal.id)}','partial')">Partial</button><button class="modeBtn" onclick="recordGoalCompletion('${htmlText(goal.id)}','missed')">Missed</button><button class="modeBtn" onclick="updateGoalStatus('${htmlText(goal.id)}','paused')">Pause</button></div>` : `<button class="modeBtn" onclick="updateGoalStatus('${htmlText(goal.id)}','active')">Resume</button>`}</article>`
    ).join("") || '<div class="mut">No local goals yet.</div>';
    const today = localToday();
    const suggestions = HABIT_RECOMMENDATIONS.map((item) => `<option value="${htmlText(item.habit_key)}">${htmlText(FACTOR_LABELS[item.habit_key]?.[0] || item.habit_key)}</option>`).join("");
    return shell("habits", "Personal Habit Analysis", "Recommendations are tied to your own estimates; goal tracking is not causal evidence.", `
      ${HABIT_ERROR ? `<div class="mut" role="alert">${htmlText(HABIT_ERROR)}</div>` : ""}
      <div class="grid gd1"><section class="card"><div class="ch"><h3>Personal findings</h3><a href="#insights">View effect estimates and uncertainty</a></div><div class="mut">${LOCAL_ANALYSIS?.family?.tests || 0} pre-specified habit/outcome tests; BH correction is applied across available tests.</div></section>
      <section class="card"><h3>Recommended next steps</h3><button class="chp" onclick="generateRecommendations()">Refresh from local findings</button>${recommendations}${HABIT_NOTICE ? `<div class="mut" role="status">${htmlText(HABIT_NOTICE)}</div>` : ""}</section></div>
      <section class="card"><h3>Create a practical goal</h3><div class="goalForm"><label>Habit<select id="goalHabit">${suggestions || HabitLens.HABITS.map((key) => `<option value="${key}">${FACTOR_LABELS[key][0]}</option>`).join("")}</select></label><label>Goal title<input id="goalTitle" value="Try a small, realistic change"></label><label>Target<input id="goalTarget" placeholder="Describe a practical target"></label><label>Start date<input id="goalStart" type="date" value="${today}"></label><label>Duration (days)<input id="goalDuration" type="number" min="1" max="180" value="14"></label><button class="btn" onclick="createHabitGoal()">Save local goal</button></div></section>
      <section class="card"><h3>My goals</h3>${goals}<div class="mut">Progress and before/after comparisons are descriptive. A goal does not establish causality.</div></section>
    `);
  };

  window.createHabitGoal = async function () {
    const title = document.getElementById("goalTitle").value.trim();
    const target = document.getElementById("goalTarget").value.trim();
    const start = document.getElementById("goalStart").value;
    const duration = Number(document.getElementById("goalDuration").value);
    if (title.length < 3 || target.length < 3 || !localDate(start) || !Number.isInteger(duration) || duration < 1 || duration > 180) {
      HABIT_ERROR = "Enter a title, target, valid start date, and duration from 1 to 180 days.";
      go(); return;
    }
    const id = newId("goal");
    const goal = {
      id,
      habit_key: document.getElementById("goalHabit").value,
      title,
      target_text: target,
      start_day: start,
      end_day: dateAdd(start, duration - 1),
      status: "active",
      created_at: new Date().toISOString(),
    };
    await HabitLensStore.put("goals", CURRENT_USER_ID, id, goal);
    await loadHabitData();
    go();
  };

  window.recordGoalCompletion = async function (goalId, status) {
    const id = `${goalId}-${localToday()}`;
    const reason = document.getElementById(`reason-${goalId}`)?.value.trim() || "";
    await HabitLensStore.put("completions", CURRENT_USER_ID, id, {
      id, goal_id: goalId, day: localToday(), status, reason, recorded_at: new Date().toISOString(),
    });
    await loadHabitData();
    go();
  };

  window.updateGoalStatus = async function (goalId, status) {
    const goal = HABIT_GOALS.find((item) => item.id === goalId);
    if (!goal || !["active", "paused", "stopped"].includes(status)) return;
    await HabitLensStore.put("goals", CURRENT_USER_ID, goalId, { ...goal, status, updated_at: new Date().toISOString() });
    await loadHabitData();
    go();
  };

  window.loadChatHistory = async function (selectLatest) {
    try {
      await rebuildConversationList();
      if (selectLatest && !CHAT_CONVERSATION_ID && CHAT_CONVERSATIONS.length) {
        await selectChatConversation(CHAT_CONVERSATIONS[0].id);
        return;
      }
      if (CHAT_CONVERSATION_ID && !CHAT_CONVERSATIONS.some((item) => item.id === CHAT_CONVERSATION_ID)) {
        CHAT_CONVERSATION_ID = null;
        CHAT_MESSAGES = [];
      }
      CHAT_ERROR = "";
    } catch (error) { CHAT_ERROR = error.message; }
  };

  window.selectChatConversation = async function (conversationId) {
    const conversations = await HabitLensStore.all("conversations", CURRENT_USER_ID);
    const conversation = conversations.find((item) => item.id === conversationId);
    if (!conversation) return;
    const allMessages = await HabitLensStore.all("messages", CURRENT_USER_ID);
    const legacyId = String(conversation.id).startsWith("legacy-")
      ? Number(String(conversation.id).slice(7))
      : conversation.id;
    CHAT_CONVERSATION_ID = conversation.id;
    CHAT_MESSAGES = allMessages.filter((message) =>
      message.conversation_id === legacyId || message.conversation_id === conversation.id
    ).sort((a, b) => (a.created_at || "").localeCompare(b.created_at || ""));
    CHAT_PENDING = null;
    CHAT_ERROR = "";
    go();
  };

  window.startNewChat = function () {
    CHAT_CONVERSATION_ID = null;
    CHAT_MESSAGES = [];
    CHAT_PENDING = null;
    CHAT_ERROR = "";
    go();
  };

  window.sendChat = async function () {
    const input = document.getElementById("chatInput");
    const message = input?.value.trim();
    if (!message) return;
    input.value = "";
    CHAT_ERROR = "";
    const conversationId = CHAT_CONVERSATION_ID || newId("chat");
    CHAT_CONVERSATION_ID = conversationId;
    const createdAt = new Date().toISOString();
    const userMessage = { id: newId("message"), conversation_id: conversationId, role: "user", content: message, created_at: createdAt };
    CHAT_MESSAGES.push(userMessage);
    const consent = document.getElementById("chat-external-consent")?.checked === true;
    const externalEligible = !HabitLens.isSupportedQuestion(message) && !HabitLens.isMedicalQuestion(message);
    go();
    try {
      await HabitLensStore.put("messages", CURRENT_USER_ID, userMessage.id, userMessage);
      let answer = localReply(message);
      if (consent && externalEligible) {
        const response = await fetch("/api/chat/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message,
            context: {},
            external_processing_consent: true,
          }),
        });
        const body = await response.json();
        if (!response.ok) throw new Error(responseError(response, body));
        answer = body.answer;
      }
      const assistantMessage = { id: newId("message"), conversation_id: conversationId, role: "assistant", content: answer, created_at: new Date().toISOString() };
      CHAT_MESSAGES.push(assistantMessage);
      await HabitLensStore.put("messages", CURRENT_USER_ID, assistantMessage.id, assistantMessage);
      const existing = (await HabitLensStore.all("conversations", CURRENT_USER_ID)).find((item) => item.id === conversationId);
      await HabitLensStore.put("conversations", CURRENT_USER_ID, conversationId, {
        ...(existing || {}),
        id: conversationId,
        title: existing?.title || message.slice(0, 60),
        created_at: existing?.created_at || createdAt,
        updated_at: new Date().toISOString(),
      });
      await rebuildConversationList();
    } catch (error) {
      CHAT_ERROR = consent && externalEligible
        ? `Gemini request failed; no external answer was accepted: ${error.message}`
        : error.message;
      const fallback = localReply(message);
      const assistantMessage = { id: newId("message"), conversation_id: conversationId, role: "assistant", content: fallback, created_at: new Date().toISOString() };
      CHAT_MESSAGES.push(assistantMessage);
      try {
        await HabitLensStore.put("messages", CURRENT_USER_ID, assistantMessage.id, assistantMessage);
        const existing = (await HabitLensStore.all("conversations", CURRENT_USER_ID)).find((item) => item.id === conversationId);
        await HabitLensStore.put("conversations", CURRENT_USER_ID, conversationId, {
          ...(existing || {}),
          id: conversationId,
          title: existing?.title || message.slice(0, 60),
          created_at: existing?.created_at || createdAt,
          updated_at: assistantMessage.created_at,
        });
        await rebuildConversationList();
      } catch (storageError) {
        CHAT_ERROR += ` The local reply could not be saved: ${storageError.message}`;
      }
    }
    go();
  };

  window.companionPage = function () {
    if (MODE === "demo") return previousCompanionPage();
    if (MODE === "demo") return previousShell("companion", "HabitLens Companion", "Synthetic demo data is not used as personal evidence.", '<div class="card">Switch to Personal mode to use local chat.</div>');
    const messages = CHAT_MESSAGES.map((message) =>
      `<div class="chatMessage ${message.role}">${escapeHtml(message.content)}</div>`
    ).join("") || '<div class="mut">Ask about your recorded trends, analysis, goals, or experiment results.</div>';
    const history = CHAT_CONVERSATIONS.map((conversation) =>
      `<button class="conversationButton ${conversation.id === CHAT_CONVERSATION_ID ? "selected" : ""}" onclick="selectChatConversation('${htmlText(conversation.id)}')"><b>${escapeHtml(conversation.title)}</b><span>${conversation.message_count} messages · ${htmlText(conversation.updated_at || "")}</span></button>`
    ).join("") || '<div class="mut">No local conversations yet.</div>';
    return shell("companion", "HabitLens Companion", "Local answers use your analysis results; external AI is opt-in per message.", `
      <div class="chatLayout"><section class="card chatHistory"><div class="ch"><h3>Previous chats</h3><button class="chp" onclick="startNewChat()">New chat</button></div>${history}</section>
      <section class="card chatCard"><div class="mut">Personal-data, analysis, goal, and experiment questions are answered locally from recorded summaries. They are never sent to Gemini because generated claims cannot be guaranteed to match the statistical evidence. If selected, only an unrelated general question is sent to Gemini, with no personal analysis context or chat history. Do not include identifying details.</div>
        <div class="chatMessages" role="log" aria-label="Conversation messages" aria-live="polite" aria-relevant="additions text" aria-atomic="false">${messages}</div>
        <label class="localExternalConsent"><input id="chat-external-consent" type="checkbox"> For my next unrelated general question only, allow sending that message to Google Gemini.</label>
        <div class="chatInputRow"><input id="chatInput" aria-label="Ask HabitLens a question" placeholder="Ask about your habits or progress…" onkeydown="if(event.key==='Enter')sendChat()"><button class="btn" onclick="sendChat()">Send</button></div>
        ${CHAT_ERROR ? `<div class="mut" role="alert">${htmlText(CHAT_ERROR)}</div>` : ""}
        <div class="mut" style="margin-top:10px">HabitLens does not diagnose conditions or prove causation. This is not medical advice.</div>
      </section></div>
    `);
  };

  window.signOut = async function () {
    try {
      const response = await fetch("/api/auth/logout", { method: "POST" });
      const body = await response.json();
      if (!response.ok) throw new Error(responseError(response, body));
      API_READY = false;
      CURRENT_USER_ID = "";
      clearSessionState();
      showAuth(false);
      go();
    } catch (error) { alert(`Sign out failed: ${error.message}`); }
  };

  window.flushCheckinQueue = async function () {
    // Older queued records lack account identifiers and must not be synced automatically.
  };

  window.exportPersonalData = async function () {
    try {
      const data = await HabitLensStore.exportUser(CURRENT_USER_ID);
      data.legacy_unassigned_offline_checkins = typeof getQueuedCheckins === "function"
        ? (await getQueuedCheckins()).filter((record) => record.user_id !== CURRENT_USER_ID)
        : [];
      const passphrase = prompt("Set a passphrase of at least 12 characters to encrypt this backup. Keep it safe; HabitLens cannot recover it.");
      if (passphrase === null) return;
      if (passphrase.length < 12) throw new Error("Backup passphrase must be at least 12 characters");
      const confirmation = prompt("Re-enter the backup passphrase to confirm.");
      if (confirmation !== passphrase) throw new Error("Backup passphrases did not match");
      if (!crypto.subtle) throw new Error("WebCrypto is unavailable; an encrypted backup cannot be created");
      const salt = crypto.getRandomValues(new Uint8Array(16));
      const iv = crypto.getRandomValues(new Uint8Array(12));
      const key = await deriveBackupKey(passphrase, salt, ["encrypt"]);
      const ciphertext = await crypto.subtle.encrypt(
        { name: "AES-GCM", iv },
        key,
        new TextEncoder().encode(JSON.stringify(data))
      );
      const container = {
        format: "HabitLens encrypted backup",
        version: 1,
        cipher: "AES-GCM-256",
        kdf: "PBKDF2-SHA-256",
        iterations: 310000,
        salt: toBase64(salt),
        iv: toBase64(iv),
        ciphertext: toBase64(ciphertext),
      };
      const blob = new Blob([JSON.stringify(container)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "habitlens-encrypted-backup.json";
      link.click();
      URL.revokeObjectURL(url);
    } catch (error) { alert(`Local export failed: ${error.message}`); }
  };

  window.importPersonalBackup = function () {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = "application/json,.json";
    input.addEventListener("change", async () => {
      const file = input.files?.[0];
      if (!file) return;
      try {
        if (file.size > 20 * 1024 * 1024) throw new Error("Backup exceeds the 20 MB import limit");
        const container = JSON.parse(await file.text());
        if (
          container.format !== "HabitLens encrypted backup"
          || container.version !== 1
          || container.cipher !== "AES-GCM-256"
          || container.kdf !== "PBKDF2-SHA-256"
          || container.iterations !== 310000
        ) throw new Error("Unsupported or invalid encrypted backup format");
        const passphrase = prompt("Enter the backup passphrase.");
        if (passphrase === null) return;
        if (!crypto.subtle) throw new Error("WebCrypto is unavailable; the backup cannot be decrypted");
        const key = await deriveBackupKey(passphrase, fromBase64(container.salt), ["decrypt"]);
        const plaintext = await crypto.subtle.decrypt(
          { name: "AES-GCM", iv: fromBase64(container.iv) },
          key,
          fromBase64(container.ciphertext)
        );
        const backup = JSON.parse(new TextDecoder().decode(plaintext));
        await HabitLensStore.importBackup(CURRENT_USER_ID, backup);
        D = await HabitLensStore.getCheckins(CURRENT_USER_ID);
        await refreshServerInsights();
        await loadExperiments();
        await loadHabitData();
        await loadChatHistory(false);
        alert("Encrypted backup imported. Existing records were kept where dates or IDs already existed.");
        go();
      } catch (error) { alert(`Encrypted backup import failed: ${error.message}`); }
    }, { once: true });
    input.click();
  };

  window.deletePersonalAccount = async function () {
    if (!confirm("Delete this account and all personal data stored in this browser and the legacy server database? This cannot be undone.")) return;
    try {
      const response = await fetch("/api/user", { method: "DELETE" });
      if (!response.ok) throw new Error(responseError(response, await response.json()));
      await HabitLensStore.deleteUser(CURRENT_USER_ID);
      CURRENT_USER_ID = "";
      API_READY = false;
      clearSessionState();
      showAuth(false);
      go();
    } catch (error) { alert(`Account deletion failed: ${error.message}`); }
  };

  window.tryDemo = async function () {
    CURRENT_USER_ID = "";
    LOCAL_ANALYSIS = null;
    return previousTryDemo();
  };

  window.MODEL_METRICS = null;
  window.loadModelData = async function () {
    MODEL_METRICS = null;
    GLOBAL_SHAP = null;
    MODEL_PREDICTION = null;
    MODEL_ERROR = "The public cross-sectional stress model is not used as a personal finding.";
  };

  window.addEventListener("DOMContentLoaded", () => {
    if (typeof HabitLens === "undefined" || typeof HabitLensStore === "undefined") {
      showError("authError", "Local analysis modules could not be loaded.");
      return;
    }
    if (MODE === "personal") {
      loadApiData();
    }
  }, { once: true });
})();
