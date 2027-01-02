// Turns what Core tells about a run into what the page shows. Draws nothing.

export const clamp = (x, low = 0, high = 1) => Math.max(low, Math.min(high, x));
export const whole = (n) => Math.round(n).toLocaleString("en-US");
// Almost all is not all, and almost none is not none.
export const percent = (x) =>
  x > 0 && x < 0.005 ? "<1%" : x < 1 && x >= 0.995 ? ">99%" : `${Math.round(x * 100)}%`;
export const mean = (list) => list.reduce((sum, x) => sum + x, 0) / (list.length || 1);
export const small = (x) => (x !== 0 && Math.abs(x) < 0.01 ? x.toPrecision(1) : x.toFixed(2));
export const clock = (at) =>
  new Date(at * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
export const words = (name) => {
  const text = String(name).replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};
export const points = (share) =>
  share > 0 && share < 0.0005 ? "<0.1" : `${Math.round(share * 1000) / 10 || 0}`;
// A gain as people would say it. low is what is proven of it.
export function gained(gain, low) {
  if (gain === 0) return "no better";
  if (gain < 0) return `${points(-gain)} points worse`;
  const proven = low == null ? "" : low > 0 ? `, at least ${points(low)}` : ", not proven";
  return `${points(gain)} points better${proven}`;
}
export const lower = (text) => text.charAt(0).toLowerCase() + text.slice(1);
export function lasted(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 90) return `${s} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
}

export const STAGES = [
  ["curate", "Gather"],
  ["diagnose", "Diagnose"],
  ["select", "Train"],
  ["test", "Exam"],
  ["release", "Release"],
];
// Core's reasons give shares as fractions. People read percentages and points more easily.
export const plain = (text) =>
  words(text)
    .replaceAll("critical errors", "serious errors")
    .replaceAll("Critical errors", "Serious errors")
    .replace(/\b0\.(\d{3}) of/g, (_, n) => `${points(n / 1000)}% of`)
    .replace(/(by|least|above|bound|is) ([+-]?0\.\d{3})\b/g, (_, how, n) => `${how} ${points(Number(n))} points`);
// The names that people see for Core's own recipes. Any other keeps its own.
const RECIPES = {
  supervised: "Worked examples",
  teacher: "Answers from a teacher",
  corrections: "Expert notes",
  practice: "Practice",
  supervised_then_practice: "Examples, then practice",
  explained: "Explained mistakes",
  supervised_then_preferred: "Examples, then preferences",
  supervised_then_harder: "Examples, then harder practice",
  word_by_word: "Word by word from a teacher",
  from_memory: "From memory",
  every_lesson: "Every lesson in a row",
};
export const recipeName = (name) => RECIPES[name] ?? words(name);
export const METHODS = {
  sft: ["Worked examples", "It reads a good answer to each request and learns to write the same one."],
  distillation: [
    "A teacher's answers",
    "A larger model answers first. Only the answers that check out are taught.",
  ],
  self_distillation: [
    "Its own answers, with a note",
    "It answers once with a correction in view, then learns to answer that way without it.",
  ],
  explained_correction: [
    "Explained mistakes",
    "It sees where it went wrong, why, and the step that would have been right.",
  ],
  preference: [
    "Preferences",
    "At each step it compares its own choice with the expert's and learns to prefer the better one.",
  ],
  token_distillation: ["Word by word", "It follows a larger model's choice of each next word."],
  reinforcement: [
    "Practice",
    "It tries each request several times. What worked better than its other tries becomes more likely.",
  ],
};
export const methodName = (method) => METHODS[method]?.[0] ?? words(method);

// The run as it stood at a moment. What was written down only once, such as the latest lesson,
// stays with its job, and only shows if that step had been reached.
export function asOf(run, at) {
  if (at === null || at >= run.now) return run;
  const ended = run.ended !== null && run.ended <= at;
  const then = (one) => {
    if (one.ended === null || one.ended <= at) return one;
    const { reason, problem, ...rest } = one;
    return { ...rest, ended: null, state: "running" };
  };
  const begun = (list) => list.filter((one) => one.began <= at).map(then);
  const open = (one, ...names) =>
    one.ended !== null ? one : Object.fromEntries(Object.entries(one).filter(([k]) => !names.includes(k)));
  const jobs = begun(run.jobs).map((job) => {
    const points = job.points.filter((point) => (point.at ?? 0) <= at);
    const seconds = Math.min(job.seconds, at - job.began);
    const share = job.seconds > 0 ? seconds / job.seconds : 1;
    const last = points.at(-1)?.step ?? 0;
    return {
      ...open(job, "right", "cases", "serious_errors"),
      points,
      seconds,
      dollars: job.dollars * share,
      done: job.ended === null ? job.done * share : job.done,
      answers: job.answers.filter((answer) => answer.at <= at),
      lessons: job.lessons.filter((lesson) => lesson.step <= last + 1),
    };
  });
  const late = { curate: ["live", "failed", "kept_for_tests", "usable", "used"] };
  Object.assign(late, { diagnose: ["causes", "failures"], select: ["chosen"], test: ["sets"] });
  const stages = begun(run.stages).map((stage) => open(stage, ...(late[stage.name] ?? [])));
  return {
    ...run,
    now: at,
    state: ended ? run.state : "running",
    ended: ended ? run.ended : null,
    ending: ended ? run.ending : null,
    reason: ended ? run.reason : null,
    problem: ended ? run.problem : null,
    moved: Math.min(run.moved, at),
    stage: stages.findLast((stage) => stage.ended === null)?.name ?? null,
    stages,
    trials: begun(run.trials).map((trial) => open(trial, "gain", "lower_bound", "obstacles")),
    releases: run.releases.flatMap(({ name, began, course = [] }) => {
      const last = course.findLast((one) => one.at <= at);
      return last ? [{ ...last, name, began, course: course.filter((one) => one.at <= at) }] : [];
    }),
    jobs,
    dollars: jobs.reduce((sum, job) => sum + job.dollars, 0),
    notes: run.notes.filter((note) => note.at <= at),
  };
}

export const stageOf = (run, name) => run.stages.find((stage) => stage.name === name);
// The stage to look at: the one going on, or the last one there was.
export const shownStage = (run) =>
  run.look ??
  run.stage ?? run.stages.toSorted((a, b) => a.began - b.began).at(-1)?.name ?? "curate";

const lesson = (job) => job.kind === "train";
export const practises = (job) => job?.about.method === "reinforcement";

// Core judges by full trials only. A short first one decides who gets a full one, and rules a way
// out only if it broke down.
const isFull = (trial) => (trial.effort ?? 1) === 1;
const rulesOut = (trial) => trial.obstacles?.length > 0 && (isFull(trial) || trial.gain == null);

// One line for each way to teach, with all its trials.
export function ways(run) {
  const select = stageOf(run, "select");
  const planned = select?.recipes ?? [];
  const names = [...new Set([...planned.map((r) => r.name), ...run.trials.map((t) => t.recipe)])];
  return names.filter(Boolean).map((name) => {
    const trials = run.trials.filter((trial) => trial.recipe === name);
    const mine = run.jobs.filter((job) => trials.some((trial) => trial.name === job.trial));
    const last = trials.at(-1);
    const full = trials.filter(isFull);
    const good = (full.length ? full : trials.slice(-1)).filter((trial) => trial.gain != null);
    const bad = trials.find(rulesOut);
    const bounds = good.map((trial) => trial.lower_bound).filter((low) => low != null);
    const job = mine.filter(lesson).at(-1);
    const state = !last
      ? select?.ended ? "left" : "waiting"
      : trials.some((trial) => trial.ended === null) ? "running" : bad ? "out" : "done";
    return {
      name,
      trials,
      jobs: mine,
      job,
      state,
      parts: last?.parts ?? planned.find((r) => r.name === name)?.parts ?? [],
      part: last?.part ?? 1,
      again: full.length > 1,
      short: trials.length > 0 && !full.length,
      dropped: trials.length > 0 && !full.length && Boolean(select?.ended),
      gain: good.length ? mean(good.map((trial) => trial.gain)) : null,
      low: bounds.length ? mean(bounds) : null,
      why: bad?.obstacles[0],
      chosen: select?.chosen === name,
    };
  });
}

// The way to look at if nobody has picked one: the one that is moving, and practice before others.
export function liveliest(all) {
  const going = all.filter((way) => way.state === "running" && way.job);
  return (
    going.find((way) => practises(way.job) && way.job.points.length) ??
    going.at(-1) ??
    all.find((way) => way.chosen) ??
    all.findLast((way) => way.job) ??
    all[0]
  );
}

export function result(way) {
  if (way.state === "waiting") return "Waiting";
  if (way.state === "left") return "Not tried";
  if (way.state === "running") {
    if (!way.job || way.job.ended !== null) return way.job ? "Being checked" : "Getting ready";
    const part = way.parts.length > 1 ? `Part ${way.part} of ${way.parts.length}, ` : "";
    const far = way.job.planned ? percent(clamp(way.job.done / way.job.planned)) : "starting";
    return `${way.short ? "Short first trial, " : ""}${part}${way.again ? "once more, " : ""}${far}`;
  }
  if (way.why) return `Ruled out: ${lower(plain(way.why))}`;
  if (way.gain === null) return "No result";
  const how = gained(way.gain, way.low);
  if (way.short) return `${way.dropped ? "No full trial. " : ""}In a short trial ${how}`;
  return way.chosen ? `Chosen. ${words(how)}` : words(how);
}

export const ENDS = ["solved", "not_clear", "not_solved", "serious_error"];
export const END_WORDS = {
  solved: "Solved",
  not_clear: "Not clear",
  not_solved: "Not solved",
  serious_error: "Serious error",
};

// What practice has shown at every step so far.
export function practice(job) {
  const steps = job.points
    .filter((point) => point.tasks)
    .map((point) => {
      const ends = point.tasks.flatMap((task) => task.attempts.map(([end]) => end));
      const count = Object.fromEntries(ENDS.map((end) => [end, ends.filter((e) => e === end).length]));
      return { step: point.step, tasks: point.tasks, of: ends.length, count };
    });
  const kinds = new Map();
  steps.forEach((step, n) => {
    for (const task of step.tasks) {
      const solved = mean(task.attempts.map(([end]) => (end === "solved" ? 1 : 0)));
      for (const kind of task.kinds ?? []) {
        if (!kinds.has(kind)) kinds.set(kind, []);
        kinds.get(kind).push([n, solved]);
      }
    }
  });
  const curves = [...kinds].map(([name, seen]) => {
    const shares = [];
    let next = 0;
    const latest = [];
    for (let n = 0; n < steps.length; n++) {
      while (next < seen.length && seen[next][0] <= n) latest.push(seen[next++][1]);
      // Its latest ten tasks, as the watch counts them. Before it first came up, where it began.
      shares.push(latest.length ? mean(latest.slice(-10)) : seen[0][1]);
    }
    return { name, tasks: seen.length, shares, now: shares.at(-1) };
  });
  const share = (from, to, end) => {
    const part = steps.slice(from, to);
    const all = part.reduce((n, step) => n + step.of, 0);
    return all ? part.reduce((n, step) => n + step.count[end], 0) / all : 0;
  };
  return {
    steps,
    curves: curves.sort((a, b) => b.tasks - a.tasks),
    first: share(0, 10, "solved"),
    last: share(-10, undefined, "solved"),
    planned: job.about.settings?.steps ?? job.about.steps ?? job.planned ?? steps.length,
  };
}

// Text that may hold JSON, as people would read it.
export function parsed(text) {
  if (typeof text !== "string") return text;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}
export function readable(text) {
  const value = parsed(text);
  if (value === null || typeof value !== "object") return String(value ?? "");
  const entries = Object.entries(value);
  const message = ["message", "question", "request", "text", "prompt"].find(
    (name) => typeof value[name] === "string",
  );
  if (message) return value[message];
  return entries
    .map(([name, one]) => `${words(name)}: ${typeof one === "object" ? JSON.stringify(one) : one}`)
    .join("\n");
}

function flat(value, path = [], found = new Map()) {
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    for (const [name, one] of Object.entries(value)) flat(one, [...path, name], found);
  } else if (Array.isArray(value) && value.length && value.every((one) => one !== null && typeof one === "object" && !Array.isArray(one))) {
    // A list of records gets a row for each of them.
    value.forEach((one, i) => found.set([...path, i + 1].join(" "), Object.values(one).map((part) => [part].flat().join(" and ")).join(", ")));
  } else {
    found.set(path.join(" / "), Array.isArray(value) ? value.map((one) =>
      typeof one === "object" ? JSON.stringify(one) : one).join(", ") || "None" : String(value ?? "None"));
  }
  return found;
}

// Records that an attempt changed or should have changed come first. Null if they were too long.
export function records(task, attempt) {
  const before = parsed(task.before);
  const after = attempt.after === null ? before : parsed(attempt.after);
  const right = parsed(task.right_end);
  if ([before, after, right].some((one) => one === null || typeof one !== "object")) return null;
  const [a, b, c] = [flat(before), flat(after), flat(right)];
  const rows = [...new Set([...a.keys(), ...b.keys(), ...c.keys()])].map((name) => {
    const [was, is, should] = [a, b, c].map((one) => one.get(name) ?? "None");
    return { name, was, is, should, moved: was !== is || was !== should, wrong: is !== should };
  });
  return { moved: rows.filter((row) => row.moved), same: rows.filter((row) => !row.moved).length };
}

// Everything that happened, the newest first.
export function diary(run) {
  const found = run.notes.map((note) => ({ at: note.at, text: plain(note.text), alarm: note.alarm }));
  const say = (at, text, alarm = false) => at != null && found.push({ at, text, alarm });
  say(run.began, run.trigger ? `Started: ${run.trigger}.` : "Started.");
  const told = new Set(run.notes.map((note) => note.text));
  for (const stage of run.stages) {
    const name = STAGES.find(([id]) => id === stage.name)?.[1] ?? words(stage.name);
    if (stage.ended === null || told.has(stage.reason)) continue;
    say(stage.ended, `${name} is done${stage.reason ? `: ${lower(plain(stage.reason))}` : ""}.`);
  }
  for (const trial of run.trials) {
    const name = recipeName(trial.recipe);
    if (trial.ended === null) continue;
    if (rulesOut(trial)) say(trial.ended, `${name} is ruled out: ${lower(plain(trial.obstacles[0]))}.`);
    else if (trial.gain != null)
      say(trial.ended, `${name}${isFull(trial) ? "" : ", short trial"}: ${gained(trial.gain, trial.lower_bound)}.`);
  }
  if (run.unreadable) say(run.now, `Some records could not be read and are left out: ${run.unreadable}.`, true);
  for (const job of run.jobs)
    if (job.problem) say(job.ended, `A job failed (${job.name}): ${job.problem}`, true);
  if (run.ending) say(run.ended, `Ended: ${ENDINGS[run.ending]?.[0] ?? words(run.ending)}.`);
  return found.sort((a, b) => b.at - a.at);
}

export const ENDINGS = {
  promote: ["The new model is in use", false],
  rollback: ["The new model was taken back", true],
  retain: ["The model in use stays", false],
  pause: ["Waiting for a person", true],
  quarantine: ["The new model did not pass the exam", false],
};
