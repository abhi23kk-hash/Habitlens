importScripts("/habitlens.js");

self.addEventListener("message", (event) => {
  const { id, type, records, options, schedule, outcomes } = event.data || {};
  try {
    let result;
    if (type === "analyze") result = self.HabitLens.analyze(records || [], options || {});
    else if (type === "permutation") result = self.HabitLens.permutationTest(schedule || [], outcomes || [], options || {});
    else throw new Error("Unknown HabitLens worker operation");
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
});
