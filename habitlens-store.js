(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.HabitLensStore = api;
})(typeof globalThis === "object" ? globalThis : this, function () {
  "use strict";

  const DB_NAME = "HabitLensPersonal";
  const DB_VERSION = 1;
  const USER_STORES = [
    "checkins",
    "checkin_history",
    "confirmed_habits",
    "experiments",
    "goals",
    "completions",
    "recommendations",
    "evaluations",
    "conversations",
    "messages",
  ];

  function open() {
    if (typeof indexedDB === "undefined") {
      return Promise.reject(new Error("This browser does not support local IndexedDB storage"));
    }
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        USER_STORES.forEach((name) => {
          if (!db.objectStoreNames.contains(name)) {
            db.createObjectStore(name, { keyPath: "key" });
          }
        });
        if (!db.objectStoreNames.contains("meta")) db.createObjectStore("meta", { keyPath: "key" });
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error("Could not open local data store"));
      request.onblocked = () => reject(new Error("Local data store upgrade is blocked by another open tab"));
    });
  }

  async function transaction(stores, mode, action) {
    const db = await open();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(stores, mode);
        const result = action(tx);
        tx.oncomplete = () => resolve(result);
        tx.onerror = () => reject(tx.error || new Error("Local data transaction failed"));
        tx.onabort = () => reject(tx.error || new Error("Local data transaction was aborted"));
      });
    } finally {
      db.close();
    }
  }

  function scopedKey(userId, key) {
    return `${userId}|${key}`;
  }

  async function all(storeName, userId) {
    const db = await open();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(storeName, "readonly");
        const request = tx.objectStore(storeName).getAll();
        request.onsuccess = () => resolve(request.result.filter((item) => item.user_id === userId));
        request.onerror = () => reject(request.error || new Error(`Could not read ${storeName}`));
      });
    } finally {
      db.close();
    }
  }

  async function put(storeName, userId, key, value) {
    const item = { ...value, user_id: userId, key: scopedKey(userId, key) };
    await transaction([storeName], "readwrite", (tx) => tx.objectStore(storeName).put(item));
    return item;
  }

  async function putIfMissing(storeName, userId, key, value) {
    const recordKey = scopedKey(userId, key);
    await transaction([storeName], "readwrite", (tx) => {
      const store = tx.objectStore(storeName);
      const request = store.get(recordKey);
      request.onsuccess = () => {
        if (!request.result) store.put({ ...value, user_id: userId, key: recordKey });
      };
    });
  }

  async function remove(storeName, userId, key) {
    await transaction([storeName], "readwrite", (tx) =>
      tx.objectStore(storeName).delete(scopedKey(userId, key))
    );
  }

  async function getMeta(key) {
    const db = await open();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction("meta", "readonly");
        const request = tx.objectStore("meta").get(key);
        request.onsuccess = () => resolve(request.result?.value ?? null);
        request.onerror = () => reject(request.error || new Error("Could not read local migration state"));
      });
    } finally {
      db.close();
    }
  }

  async function setMeta(key, value) {
    await transaction(["meta"], "readwrite", (tx) =>
      tx.objectStore("meta").put({ key, value })
    );
  }

  async function getCheckins(userId) {
    return (await all("checkins", userId)).sort((a, b) => a.d.localeCompare(b.d));
  }

  async function saveCheckin(userId, record) {
    if (!record || typeof record.d !== "string") throw new TypeError("A check-in date is required");
    const db = await open();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction("checkins", "readwrite");
        const store = tx.objectStore("checkins");
        const key = scopedKey(userId, record.d);
        const request = store.get(key);
        let saved;
        request.onsuccess = () => {
          saved = { ...(request.result || {}), ...record, user_id: userId, key };
          store.put(saved);
        };
        request.onerror = () => reject(request.error || new Error("Could not save check-in"));
        tx.oncomplete = () => resolve(saved);
        tx.onerror = () => reject(tx.error || new Error("Could not save check-in"));
        tx.onabort = () => reject(tx.error || new Error("Check-in save was aborted"));
      });
    } finally {
      db.close();
    }
  }

  function parseJson(value, fallback) {
    if (value === undefined || value === null) return fallback;
    if (typeof value !== "string") return value;
    try { return JSON.parse(value); }
    catch (error) { throw new Error(`Legacy data contains invalid JSON: ${error.message}`); }
  }

  async function importLegacy(userId, exported) {
    if (!userId || !exported || !Array.isArray(exported.checkins)) {
      throw new TypeError("Legacy export has an invalid shape");
    }
    const marker = `legacy-export-v${exported.export_version || 1}:${userId}`;
    if (await getMeta(marker)) return { imported: false, already_imported: true };
    const existing = new Set((await getCheckins(userId)).map((item) => item.d));
    let checkinsImported = 0;
    for (const record of exported.checkins) {
      const d = record.d || record.day;
      if (!d || existing.has(d)) continue;
      const importedContext = Array.isArray(record.context_tags)
        ? record.context_tags
        : record.context_json != null
          ? parseJson(record.context_json, null)
          : null;
      if (record.context_tags != null && !Array.isArray(record.context_tags)) {
        throw new TypeError("Legacy check-in has invalid context tags");
      }
      if (importedContext !== null && !Array.isArray(importedContext)) {
        throw new TypeError("Legacy check-in context must be a tag list or null");
      }
      await putIfMissing("checkins", userId, d, {
        ...record,
        d,
        context_tags: importedContext,
        context_recorded: importedContext !== null,
        source: "legacy_import",
      });
      checkinsImported++;
    }
    for (const record of exported.checkin_history || []) {
      const id = `${record.day || record.d}:${record.recorded_at || "unknown"}`;
      await putIfMissing("checkin_history", userId, id, {
        ...record,
        d: record.day || record.d,
        key: undefined,
      });
    }
    for (const record of exported.experiments || []) {
      const id = `legacy-${record.id}`;
      const schedule = parseJson(record.schedule_json, []);
      const adherence = parseJson(record.adherence_json, {});
      if (!Array.isArray(schedule) || !adherence || typeof adherence !== "object" || Array.isArray(adherence)) {
        throw new TypeError("Legacy experiment has invalid schedule or adherence data");
      }
      await putIfMissing("experiments", userId, id, {
        ...record,
        id,
        schedule,
        adherence,
        result: null,
        source: "legacy_import",
      });
    }
    for (const record of exported.confirmed_habits || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("confirmed_habits", userId, id, { ...record, id });
    }
    for (const record of exported.habit_goals || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("goals", userId, id, { ...record, id, source: "legacy_import" });
    }
    for (const record of exported.habit_completions || []) {
      const id = `legacy-${record.goal_id}-${record.day}`;
      await putIfMissing("completions", userId, id, { ...record, id, goal_id: `legacy-${record.goal_id}` });
    }
    for (const record of exported.recommendations || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("recommendations", userId, id, { ...record, id });
    }
    for (const record of exported.recommendation_evaluations || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("evaluations", userId, id, { ...record, id });
    }
    for (const record of exported.chat_conversations || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("conversations", userId, id, { ...record, id });
    }
    for (const record of exported.chat_messages || []) {
      const id = `legacy-${record.id}`;
      await putIfMissing("messages", userId, id, { ...record, id });
    }
    await setMeta(marker, { completed_at: new Date().toISOString(), checkins_imported: checkinsImported });
    return { imported: true, checkins_imported: checkinsImported };
  }

  async function deleteUser(userId) {
    await transaction([...USER_STORES, "meta"], "readwrite", (tx) => {
      USER_STORES.forEach((name) => {
        const store = tx.objectStore(name);
        const request = store.openCursor();
        request.onsuccess = () => {
          const cursor = request.result;
          if (!cursor) return;
          if (cursor.value.user_id === userId) cursor.delete();
          cursor.continue();
        };
      });
      const meta = tx.objectStore("meta");
      const request = meta.openCursor();
      request.onsuccess = () => {
        const cursor = request.result;
        if (!cursor) return;
        if (cursor.key.endsWith(`:${userId}`)) cursor.delete();
        cursor.continue();
      };
    });
  }

  async function exportUser(userId) {
    const data = {};
    for (const name of USER_STORES) data[name] = await all(name, userId);
    return {
      export_version: 2,
      exported_at: new Date().toISOString(),
      storage: "browser IndexedDB; data is not synchronized to the server",
      ...data,
    };
  }

  async function importBackup(userId, backup) {
    if (!backup || backup.export_version !== 2) throw new TypeError("Unsupported backup version");
    for (const storeName of USER_STORES) {
      if (!Array.isArray(backup[storeName])) throw new TypeError(`Backup is missing ${storeName}`);
      for (const record of backup[storeName]) {
        const oldKey = typeof record.key === "string" ? record.key.slice(record.key.indexOf("|") + 1) : "";
        const key = storeName === "checkins"
          ? record.d
          : record.id ?? oldKey;
        if (key === undefined || key === null || key === "") {
          throw new TypeError(`Backup contains a ${storeName} record without an identifier`);
        }
        const value = { ...record };
        delete value.key;
        delete value.user_id;
        await putIfMissing(storeName, userId, String(key), value);
      }
    }
    return { imported: true, stores: USER_STORES.length };
  }

  return {
    open,
    all,
    put,
    remove,
    getMeta,
    setMeta,
    getCheckins,
    saveCheckin,
    importLegacy,
    deleteUser,
    exportUser,
    importBackup,
  };
});
