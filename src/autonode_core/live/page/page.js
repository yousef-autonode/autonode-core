// Fetches what Core tells and shows it. What a model or a person wrote only ever becomes text.
import * as data from "./data.js";
import * as scene from "./scene.js";

const { clamp, clock, lasted, percent, points, whole, words } = data;
const EVERY = 5000;
// A whole run in about a minute.
const REPLAY_SECONDS = 60;

const state = { runs: [], run: null, at: null, way: null, pin: null, hover: null, look: null, replay: false, lost: "" };
const put = (id) => document.getElementById(id);

// Building

function el(tag, about = {}, ...inside) {
  const [name, ...classes] = tag.split(".");
  const made = document.createElement(name || "div");
  if (classes.length) made.className = classes.join(" ");
  for (const [key, value] of Object.entries(about)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "style") for (const [rule, set] of Object.entries(value)) made.style.setProperty(rule, set);
    else if (key.startsWith("on")) made.addEventListener(key.slice(2), value);
    else made.setAttribute(key, value === true ? "" : value);
  }
  made.append(...inside.flat(Infinity).filter((one) => one !== null && one !== undefined && one !== false));
  return made;
}

// Put in place only if something changed, so that reading, selecting and typing go on undisturbed.
const drawn = new Map();
function show(id, seen, make) {
  const print = JSON.stringify(seen);
  if (drawn.get(id) === print) return;
  drawn.set(id, print);
  const place = put(id);
  const key = place.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  const open = new Set([...place.querySelectorAll("details[open]")].map((one) => one.dataset.key));
  place.replaceChildren(...[make()].flat(Infinity).filter(Boolean));
  for (const one of place.querySelectorAll("details")) if (open.has(one.dataset.key)) one.open = true;
  if (key) place.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
}
// Some browsers keep nothing for a page. Then it starts at night every time.
function remember(mode) {
  try {
    if (mode) localStorage.setItem("mode", mode);
    return localStorage.getItem("mode");
  } catch {
    return null;
  }
}
const mode = () => document.documentElement.dataset.mode;
const change = (next) => {
  Object.assign(state, next);
  draw();
};

// Fetching

async function ask(path) {
  const answer = await fetch(path, { cache: "no-store" });
  if (!answer.ok) throw new Error(`${answer.status}`);
  return answer.json();
}

async function refresh() {
  try {
    state.runs = await ask("runs");
    const wanted = state.run && state.runs.some((run) => run.cycle === state.run.cycle);
    const cycle = wanted ? state.run.cycle : state.runs[0]?.cycle;
    if (cycle) state.run = await ask(`runs/${encodeURIComponent(cycle)}`);
    state.lost = "";
  } catch (problem) {
    state.lost =
      problem.message === "403"
        ? "This link no longer works. Open the newest one that was printed."
        : "No contact with Core's page server. What you see is from before. Trying again.";
  }
  draw();
  setTimeout(refresh, EVERY);
}

// Drawing

// What is on screen: the run at the chosen moment, with the chosen stage and way to teach.
function looked() {
  const past = data.asOf(state.run, state.at);
  const there = state.look !== null && data.stageOf(past, state.look);
  const then = { ...past, look: there ? state.look : null };
  const ways = data.ways(then);
  return { then, ways, way: ways.find((one) => one.name === state.way) ?? data.liveliest(ways) };
}

function draw() {
  const { run } = state;
  put("alarm").textContent = state.lost || alarm(run);
  show("controls", [mode()], controls);
  if (!run) {
    show("status", "none", () => "No run yet");
    show("words", "none", () =>
      el("h1", {}, "Nothing is running yet", el("span", {}, "The page fills by itself as soon as a run begins.")),
    );
    return;
  }
  const { then, ways, way } = looked();
  const stage = data.shownStage(then);
  show("status", [then.state, state.at !== null, state.runs.map((one) => [one.cycle, one.state]), run.cycle], () =>
    status(then),
  );
  hero(then, way, stage);
  show("stages", [then.stages.map((s) => [s.name, s.ended]), stage, Math.round(then.now / 10)], () => stages(then, stage));
  timeline(then);
  const training = stage === "select";
  lesson(training ? way : null);
  const brief = ways.map((one) => [one.name, data.result(one), one.jobs.length, one.gain, one.why, one.chosen]);
  show("ways", [brief, way?.name, training, Math.round(then.now / 20)], () => lanes(then, ways, training ? way : null));
  show("side", [stage, training ? [brief, way?.name, way?.part, way?.job?.name, way?.job?.about] : [then.stages, then.releases]], () => side(then, stage, way, ways));
  show("watch", [watched(then, way, stage)], () => watch(watched(then, way, stage)));
  const diary = data.diary(then);
  show("log", diary, () => log(diary));
  show("jobs", then.jobs.map((job) => [job.name, job.state, Math.round(job.seconds / 10), job.done]), () => jobs(then));
}

function alarm(run) {
  if (!run || state.at !== null) return "";
  if (run.state === "silent")
    return `No sign of life for ${lasted(run.now - run.seen)}. The computer that leads this run may be off or asleep.`;
  if (run.state === "failed") return `This run broke off: ${run.problem}`;
  return "";
}

function controls() {
  const day = mode() === "day";
  return [
    el("button.pill", {
      "data-key": "mode",
      onclick: () => {
        document.documentElement.dataset.mode = day ? "night" : "day";
        remember(mode());
        drawn.clear();
        draw();
      },
    }, day ? "Night" : "Day"),
    el("button.pill.main", { "data-key": "stop", onclick: stop }, "Pause or stop"),
  ];
}

const STATES = { running: "Live", done: "Ended", failed: "Broke off", silent: "Silent" };
function status(run) {
  const label = state.at !== null && state.run.ended === null ? "Earlier" : STATES[run.state];
  const picks = state.runs.map((one) =>
    el("option", { value: one.cycle, selected: one.cycle === run.cycle },
      `${one.name}, ${new Date(one.began * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}`),
  );
  return [
    el("div.strong", {}, el("span.dot." + run.state), label),
    el("select", {
      "aria-label": "Which run to show",
      "data-key": "run",
      onchange: async (event) => {
        const run = await ask(`runs/${encodeURIComponent(event.target.value)}`);
        change({ run, at: null, look: null, way: null, pin: null, replay: false });
      },
    }, picks),
  ];
}

// The top

function story(run, way, stage) {
  if (run.ending && !run.look) return [data.ENDINGS[run.ending]?.[0] ?? words(run.ending), data.plain(run.reason ?? "")];
  if (stage === "curate") {
    const live = data.stageOf(run, "curate")?.live;
    const used = data.stageOf(run, "curate")?.used;
    if (live === 0 && used) return [`${whole(used)} worked examples gathered`, "This run learns from prepared work, not from live requests."];
    return live === undefined
      ? ["Gathering live work", "Core collects what the model in use did and how it ended."]
      : [`${whole(live)} live requests gathered`, "Every grain is work that was really done."];
  }
  if (stage === "diagnose") {
    const found = data.stageOf(run, "diagnose");
    return found?.causes
      ? [`Why ${whole(found.failures)} requests failed`, data.plain(found.reason ?? "")]
      : ["Finding out why requests failed", "Core tries them again with one thing changed each time. What helps shows what was wrong."];
  }
  if (stage === "test") {
    const all = scene.sets(run);
    const working = run.jobs.findLast((job) => job.ended === null && job.kind === "measure");
    const far = working?.planned ? ` ${percent(clamp(working.done / working.planned))} of the current part is answered.` : "";
    const marked = all.filter(([, set]) => set.new_right !== undefined);
    const right = marked.reduce((n, [, set]) => n + set.new_right, 0);
    const of = marked.reduce((n, [, set]) => n + set.cases, 0);
    const sealed = "The questions stay sealed, so only totals show here.";
    return of ? [`${whole(right)} of ${whole(of)} right${run.stage === "test" ? " so far" : ""}`, sealed + far] : ["Sitting the sealed exam", sealed + far];
  }
  if (stage === "release") {
    const release = run.releases.at(-1);
    if (!release || !release.known) return ["Trying it on copies first", "Nobody sees these answers. Live work follows if they go well."];
    const ended = { promote: "The new model is in use", rollback: "The new model was taken back" }[release.decision];
    if (ended) return [ended, `${whole(release.solved)} of ${whole(release.known)} results on live work were right.`];
    return [
      `The new model answers ${percent(release.share)} of live work`,
      `${whole(release.known)} results are in. ${further(release)}One serious error is enough to take it back.`,
    ];
  }
  if (!way) return ["Getting ready to train", "Core prepares the lessons."];
  const name = data.recipeName(way.name);
  const { job } = way;
  if (way.state === "waiting") return [`${name} is waiting its turn`, "Pick one below that has started."];
  if (!job) return [`${name} is getting ready`, "No training has begun yet. The answers to learn from come first."];
  const over = job.ended !== null;
  if (data.practises(job)) {
    const seen = data.practice(job);
    if (!seen.steps.length) return ["Practice is about to begin", `${name}. The model is loading.`];
    const start = seen.steps.length > 10 ? `It was ${percent(seen.first)} at the start. ` : "";
    return [
      over ? `It practised until ${percent(seen.last)} of attempts were solved` : `Practising. ${percent(seen.last)} of attempts solved`,
      `${start}Step ${seen.steps.at(-1).step} of ${seen.planned}, ${seen.steps.at(-1).of} attempts in each. ${name}.`,
    ];
  }
  const loss = scene.lossAt(job, scene.box(innerWidth));
  if (!loss) return [over ? "No course was written down" : "The lesson is about to begin", `${name}. ${job.about.method ? data.methodName(job.about.method) : "The model is loading"}.`];
  return [
    `${over ? "It learned from examples. Loss ended at" : "Learning from examples. Loss is"} ${data.small(loss.now)}`,
    `It was ${data.small(loss.first)} at the start, and lower is better. ${percent(clamp(loss.far))} of this lesson done. ${name}.`,
  ];
}

const further = (release) =>
  release.decision === "stage"
    ? `${whole(release.counted)} came since its share last grew, and the next step takes at least ${whole(release.needed)}. `
    : "";

function hero(run, way, stage) {
  const [title, more] = story(run, way, stage);
  const spent = run.jobs.reduce((sum, job) => sum + job.seconds, 0);
  const busy = run.jobs.filter((job) => job.ended === null && job.state !== "silent").length;
  const facts = [
    [lasted((run.ended ?? run.now) - run.began), run.ended ? "from start to end" : "since the start"],
    [`$${run.dollars.toFixed(2)}`, run.at_least ? "estimated cost, or more" : "estimated cost"],
    [(spent / 3600).toFixed(1), "machine hours"],
    [String(busy), busy === 1 ? "machine working" : "machines working"],
  ];
  show("words", [title, more, facts], () => [
    el("h1", {}, title, more ? el("span", {}, more) : null),
    el("dl", {}, facts.map(([value, name]) => el("div", {}, el("dt", {}, name), el("dd", {}, value)))),
  ]);
  const width = document.documentElement.clientWidth;
  const canvas = put("scene");
  canvas.setAttribute("aria-label", `${title}. ${more ?? ""}`);
  const look = [width, mode(), stage, run.ending, state.hover, stage === "select" ? [way?.name, way?.job?.points.length, way?.job?.name] : [run.stages, run.releases]];
  const print = JSON.stringify(look);
  if (drawn.get("scene") !== print) {
    drawn.set("scene", print);
    scene.paint(canvas, run, way, mode() === "day", width, state.hover);
  }
  show("labels", [look, "labels"], () => labels(run, way, stage, scene.box(width)));
  show("keys", [stage, mode(), data.practises(way?.job)], () => keys(stage, way));
  tip(way, stage, scene.box(width));
}

function labels(run, way, stage, b) {
  const label = (x, y, value, name, kind = "") => {
    const shift = kind.includes("center") ? "-50%" : kind.includes("right") ? "-100%" : "0";
    const place = { left: `${x}px`, top: `${y}px`, transform: `translate(${shift}, -50%)` };
    return el(`div${kind}`, { style: place }, el("b", {}, value), ` ${name}`);
  };
  if (stage === "curate" || stage === "diagnose") {
    const list = scene.piles(run);
    const found = list.map((pile, i) =>
      label(scene.pileAt(list, i) * b.w, b.horizon + (b.wide ? 62 : 46 + (i % 3) * 42), whole(pile.n), pile.name, ".center.big"),
    );
    const each = scene.grainOf(list);
    return each > 1 ? [...found, label(b.pad, b.horizon + (b.wide ? 120 : 176), "", `One grain stands for ${each} requests`)] : found;
  }
  if (!b.wide) return [];
  if (stage === "select" && way?.job) {
    if (data.practises(way.job)) {
      const seen = data.practice(way.job);
      const shown = seen.curves.slice(0, scene.KINDS_SHOWN).sort((p, q) => q.now - p.now);
      const x = clamp(seen.steps.length / Math.max(seen.planned, 1)) * b.right + 106;
      const places = shown.map((curve, k) => b.horizon - (shown.length - 1 - k) * b.lift - curve.now * b.tall * 0.86);
      // Two that are as good as each other must not cover each other.
      for (let k = 1; k < places.length; k++) places[k] = Math.max(places[k], places[k - 1] + 21);
      return shown.map((curve, k) => label(x, places[k], percent(curve.now), words(curve.name)));
    }
    const loss = scene.lossAt(way.job, b);
    return loss ? [label(loss.dots.at(-1)[0] + 30, b.horizon - 24, data.small(loss.now), "loss")] : [];
  }
  if (stage === "test") {
    const sum = (key) => scene.sets(run).reduce((n, [, set]) => n + (set[key] ?? 0), 0);
    const marked = (who) => scene.sets(run).reduce((n, [, set]) => n + (set[`${who}_right`] === undefined ? 0 : set.cases), 0);
    const row = (who, y, name) =>
      marked(who) ? label(b.pad, y, `${whole(sum(`${who}_right`))} right`, `of ${whole(marked(who))}, ${name}`) : null;
    return [row("new", b.horizon - 152, "new model"), row("old", b.horizon + 153, "model in use")];
  }
  const release = run.releases.at(-1);
  if (stage === "release" && release) {
    const share = release.decision === "promote" ? 1 : release.decision === "rollback" ? 0 : release.share;
    return [
      label(b.w - b.pad, b.horizon - 70, percent(share), "new model", ".right"),
      label(b.w - b.pad, b.horizon + 70, percent(1 - share), "earlier model", ".right"),
    ];
  }
  return [];
}

function keys(stage, way) {
  const day = mode() === "day";
  const lit = day ? "#0A303C" : "#98F4E9";
  const dim = day ? "#6FAFB3" : "#2E5F6A";
  const bad = day ? "#F45223" : "#FF6A3A";
  const sand = day ? "#E2A63E" : "#F9D99A";
  const list = {
    select: data.practises(way?.job)
      ? [["Solved attempt", lit], ["Not clear", sand], ["Not solved", dim], ["Serious error", bad]]
      : [],
    test: [["Right", lit], ["Wrong, or not marked yet", dim], ["Serious error", bad]],
    release: [["Solved by the model in use", lit], ["Not solved by it", dim], ["Solved by the new model", day ? "#0A303C" : "#FFF1CF"], ["Not solved by the new model", bad]],
  };
  return (list[stage] ?? []).map(([name, color]) => el("span", {}, el("i", { style: { background: color } }), name));
}

function tip(way, stage, b) {
  const box = put("tip");
  const seen = stage === "select" && data.practises(way?.job) ? data.practice(way.job) : null;
  const step = seen?.steps[state.hover];
  box.hidden = !step;
  if (!step) return;
  const x = ((state.hover + 0.5) / Math.max(seen.planned, seen.steps.length)) * b.right;
  box.style.left = `${clamp(x + 16, 8, b.w - 250)}px`;
  box.style.top = `${b.horizon - 190}px`;
  const row = (name, value) => el("div.pair", {}, el("span.soft", {}, name), el("span", {}, value));
  box.replaceChildren(
    el("div.strong", {}, `Step ${step.step}`),
    ...seen.curves.slice(0, scene.KINDS_SHOWN).map((curve) => row(words(curve.name), percent(curve.shares[state.hover]))),
    ...data.ENDS.filter((end) => step.count[end]).map((end) => row(data.END_WORDS[end], `${step.count[end]} of ${step.of}`)),
  );
}

// Stages and time

function stages(run, now) {
  return data.STAGES.map(([id, name]) => {
    const stage = data.stageOf(run, id);
    const done = stage?.ended != null;
    const note = !stage ? (run.ending ? "Not reached" : "Later") : done ? lasted(stage.ended - stage.began) : run.ended !== null ? "Broke off" : stage.state === "failed" ? "Trying again" : "Now";
    return el("button", {
      "data-key": id,
      disabled: !stage,
      "aria-current": id === now ? "step" : null,
      onclick: () => change({ look: id, pin: null, replay: false }),
    }, el("span.bar", { "aria-hidden": true }, el("i", { style: { width: done ? "100%" : stage ? "50%" : "0" } })), name, el("small", {}, note));
  });
}

function timeline(run) {
  const { began } = state.run;
  const end = state.run.ended ?? state.run.now;
  const far = ((state.at ?? end) - began) / Math.max(end - began, 1);
  const place = put("timeline");
  if (!place.firstChild) {
    const go = (event) => change({ at: at(Number(event.target.value)), look: null, pin: null, replay: false });
    const at = (value) => {
      const end = state.run.ended ?? state.run.now;
      return value >= 1000 ? null : state.run.began + (value / 1000) * (end - state.run.began);
    };
    place.append(
      el("button.pill", { id: "follow", onclick: () => change({ at: null, look: null, way: null, pin: null, replay: false }) }),
      el("button.pill", { id: "replay", onclick: replay }),
      el("label", {}, el("span.soft", {}, "Go to any moment"), el("input", { id: "moment", type: "range", min: 0, max: 1000, oninput: go })),
      el("span.soft", { id: "when" }),
    );
  }
  const live = state.run.ended === null;
  put("follow").textContent = state.at === null && state.look === null ? (live ? "Following live" : "At the end") : live ? "Go to live" : "Go to the end";
  put("follow").classList.toggle("on", state.at !== null || state.look !== null);
  put("replay").textContent = state.replay ? "Hold" : "Replay";
  if (document.activeElement !== put("moment") || state.at === null || state.replay) put("moment").value = far * 1000;
  put("when").textContent = `${clock(state.at ?? end)}, started ${clock(began)}`;
}

function replay() {
  if (state.replay) return change({ replay: false });
  change({ replay: true, at: state.at ?? state.run.began, look: null, pin: null });
  let before = performance.now();
  const tick = (now) => {
    if (!state.replay) return;
    if (now - before > 100) {
      const end = state.run.ended ?? state.run.now;
      const next = state.at + ((now - before) / 1000) * ((end - state.run.began) / REPLAY_SECONDS);
      before = now;
      change(next >= end ? { at: null, replay: false } : { at: next });
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// Inside the lesson

function lesson(way) {
  const job = way?.job;
  const held = job && state.pin?.job === job.name ? state.pin : null;
  const rl = data.practises(job);
  const kept = new Map((job?.lessons ?? []).map((one) => [one.step, one]));
  const steps = rl ? job.points.filter((point) => point.tasks).map((point) => point.step) : [...kept.keys()];
  if (!steps.length) {
    show("lesson", null, () => null);
    show("place", null, () => null);
    return;
  }
  const step = held && steps.includes(held.step) ? held.step : steps.at(-1);
  const full = kept.get(step);
  const told = job.points.find((point) => point.step === step);
  const items = full?.items ?? told.tasks.map((task) => ({ ...task, attempts: task.attempts.map(([ended, reward]) => ({ ended, reward })) }));
  // At first the request whose attempts differ most, because that one teaches most.
  const mixed = items.map((task) => {
    const solved = (task.attempts ?? []).filter((one) => one.ended === "solved").length;
    return Math.min(solved, (task.attempts?.length ?? 0) - solved);
  });
  const item = clamp(held?.item ?? (rl ? mixed.indexOf(Math.max(...mixed)) : 0), 0, items.length - 1);
  const attempts = items[item].attempts;
  const wrong = attempts?.findIndex((one) => one.ended !== "solved") ?? -1;
  const attempt = attempts ? clamp(held?.attempt ?? Math.max(wrong, 0), 0, attempts.length - 1) : 0;
  const pick = (next) => change({ pin: { job: job.name, step, item, attempt, ...next } });
  const now = { job, steps, step, full, items, item, attempt, held, rl, pick };
  show("lesson", [items, steps, step, item, attempt, held !== null, job.ended, mode()], () => inside(now));
  const environment = job.about.environment;
  show("place", [rl && full && [items[item], attempt, environment]], () => rl && full ? practised(now, environment) : null);
}

function inside({ job, steps, step, full, items, item, attempt, held, rl, pick }) {
  const at = steps.indexOf(step);
  const over = job.ended !== null;
  const title = rl ? (over ? "Requests it practised on last" : "Requests it is practising on now") : over ? "Examples it learned from last" : "Examples it is learning from now";
  const planned = job.about.steps ?? job.about.settings?.steps;
  const move = (name, by) =>
    el("button.pill", { "data-key": name, disabled: !steps[at + by], onclick: () => pick({ step: steps[at + by], item: undefined, attempt: undefined }) }, name);
  const rows = items.map((one, i) => {
    const ends = one.attempts?.map((a) => a.ended);
    return el("button.rows", { "data-key": `item${i}`, "aria-pressed": String(i === item), onclick: () => pick({ item: i, attempt: undefined }) },
      el("span.asked", {}, one.asked === undefined ? `Request ${i + 1}` : data.readable(one.asked)),
      el("span.meta", {},
        ends ? el("span.dots", { "aria-hidden": true }, ends.map((end) => el(`i.${end}`))) : null,
        ends ? el("span", {}, `${ends.filter((end) => end === "solved").length} of ${ends.length} solved`) : null,
        one.kinds?.length ? el("span", {}, one.kinds.map(words).join(", ")) : null));
  });
  const one = items[item];
  return [
    el("div.head", {}, el("h2", {}, held ? (rl ? "Requests it practised on" : "Examples it learned from") : title), el("span.soft", {}, `Step ${step}${planned ? ` of ${planned}` : ""}`),
      move("Earlier", -1), move("Later", 1),
      held ? el("button.pill.on", { "data-key": "newest", onclick: () => change({ pin: null }) }, "Newest") : null),
    el("div.two", {}, el("div", {}, rows),
      el("div.card", {}, full ? el("p.quote.text", {}, data.readable(one.asked)) : el("p.quote", {}, "Words and steps are kept for the latest two steps. Older steps keep only their results."),
        rl ? tried(one, attempt, pick) : taught(one, job))),
  ];
}

function taught(one, job) {
  return [
    el("h3", {}, "The answer it learns"),
    el("p.text.long", {}, one.taught),
    one.note ? el("p.text.line.small", {}, el("b", {}, "The note it saw: "), one.note) : null,
    job.about.taught_by ? el("p.soft.small.line", {}, `Comes from: ${job.about.taught_by}.`) : null,
  ];
}

function tried(task, number, pick) {
  const one = task.attempts[number];
  const earned = one.reward === null ? "earns the average of the others" : `earns ${Math.round(one.reward * 100) / 100}`;
  return [
    el("div.tries", {}, task.attempts.map((a, i) =>
      el(`button.${a.ended}`, { "data-key": `try${i}`, "aria-label": `Try ${i + 1}, ${data.END_WORDS[a.ended]}`, "aria-pressed": String(i === number), onclick: () => pick({ attempt: i }) }, String(i + 1)))),
    el("div.pair.strong", {}, el("span", {}, `Try ${number + 1} of ${task.attempts.length}`),
      el(`span${one.ended === "serious_error" ? ".hot" : one.ended === "solved" ? ".go" : ""}`, {}, `${data.END_WORDS[one.ended]}, ${earned}`)),
    one.did ? el("ol.steps", {}, one.did.map((step, i) =>
      el("li.line", {}, el("span.soft", {}, String(i + 1)), el("div.text.long", {}, step.call, el("div.soft.small", {}, step.got))))) : null,
    one.said ? el("p.line.text.long", {}, el("b", {}, "It said: "), one.said) : null,
    one.errors?.length ? el("p.line.hot", {}, one.errors.map(words).join(", ")) : null,
    one.missing?.length ? el("p.line", {}, el("b", {}, "Left out: "), one.missing.map(words).join(", ")) : null,
  ];
}

function practised({ items, item, attempt }, environment = {}) {
  const task = items[item];
  const one = task.attempts[attempt];
  const found = data.records(task, one);
  const used = (name) => one.did.filter((step) => step.call.startsWith(`${name}(`)).length;
  const table = found
    ? el("table.records", {},
        el("thead", {}, el("tr", {}, ["Record", "Before", "After this try", "Should be"].map((name) => el("th", { scope: "col" }, name)))),
        el("tbody", {}, found.moved.slice(0, 12).map((row) =>
          el("tr", {}, el("td.soft", {}, words(row.name)), el("td", {}, row.was), el(`td.strong.${row.wrong ? "hot" : "go"}`, {}, row.is), el("td", {}, row.should)))))
    : el("p.soft", {}, "These records are too long to compare here.");
  const faults = Object.entries(task.faults ?? {});
  return [
    el("div.head", {}, el("h2", {}, "The environment it practises in"), el("span.soft", {}, `${words(environment.simulator ?? "")}, reset before every try`)),
    el("div.thirds", {},
      el("div", {}, el("h3", {}, "Records, before and after"), table,
        el("p.line.soft.small", {}, `${found?.same ? `${found.same} more stay as they are. ` : ""}What they should be is for the judge. The model never sees it.`)),
      el("div", {}, el("h3", {}, "What it can do there"), (environment.tools ?? []).map((tool) =>
        el(`div.line.pair${used(tool.name) ? "" : ".soft"}`, { title: tool.about }, el("span", {}, words(tool.name)), el("span", {}, used(tool.name) ? `${used(tool.name)}×` : "Not used"))),
        el("p.line.soft.small", {}, `At most ${environment.most_steps} turns in a try.`)),
      el("div", {}, el("h3", {}, "What goes wrong on purpose"),
        faults.length ? faults.map(([tool, fault]) => el("p.line", {}, `${words(tool)}: ${words(fault).toLowerCase()}`)) : el("p.line", {}, "Nothing for this request."),
        el("h3", { style: { "margin-top": "20px" } }, "What a try earns"), el("p.line", {}, words(environment.reward ?? "Not told"), "."),
        environment.agent ? el("p.line.soft.small", {}, `Works through the customer's own agent: ${environment.agent}`) : null)),
  ];
}

// The ways to teach

function lanes(run, all, picked) {
  const select = data.stageOf(run, "select");
  const count = (...names) => all.filter((way) => names.includes(way.state)).length;
  const note = !select ? "Starts after the diagnosis" : select.chosen ? "One chosen" : select.ended ? "None chosen"
    : `${count("done", "out")} finished, ${count("running")} working, ${count("waiting")} waiting`;
  const from = select?.began ?? 0;
  const span = Math.max((select?.ended ?? run.now) - from, 1);
  const rows = all.map((way) =>
    el(`button.rows.lane${way.state === "out" ? ".out" : ""}`, {
      "data-key": way.name,
      "aria-pressed": String(way.name === picked?.name),
      onclick: () => {
        change({ way: way.name, look: run.stage === "select" ? null : "select", pin: null, replay: false });
      },
    },
    el(way.chosen ? "span.strong" : "span", {}, data.recipeName(way.name)),
    el("span.track", { "aria-hidden": true }, way.jobs.map((job) => {
      const kind = job.kind !== "train" ? "" : data.practises(job) ? ".practising" : ".learning";
      return el(`i${kind}`, { style: { left: `${clamp((job.began - from) / span) * 100}%`, width: `${clamp(job.seconds / span) * 100}%` } });
    })),
    el(`span.small${way.state === "out" ? ".hot" : way.state === "waiting" ? ".soft" : ""}`, {}, data.result(way))));
  const left = Object.entries(select?.left_out ?? {});
  if (!all.length) return null;
  return [
    el("div.head", {}, el("h2", {}, all.length > 1 ? `${all.length} ways to teach it` : "Ways to teach it"), el("span.soft", {}, note)),
    rows,
    el("div.legend", {}, el("span", {}, el("i.learning"), "Learning from examples"), el("span", {}, el("i.practising"), "Practising"), el("span", {}, el("i"), "Preparing or checking"),
      el("span", {}, "“At least” is the gain that is proven.")),
    left.length ? el("details", { "data-key": "left" }, el("summary", {}, `${left.length} not tried`),
      left.map(([name, why]) => el("p.line", {}, el("b", {}, `${data.recipeName(name)}: `), [why].flat().join("; ")))) : null,
  ];
}

const SETTINGS = {
  steps: "Steps", cases_per_step: "Requests in each step", attempts: "Tries at each request", max_turns: "Turns allowed in a try",
  epochs: "Times through the data", batch_size: "Examples in each step", learning_rate: "Learning rate", lora_rank: "LoRA rank",
};
function method(way) {
  const about = way.job?.about ?? {};
  const now = about.method ?? way.parts[way.part - 1];
  const settings = about.settings ?? way.trials.at(-1)?.settings ?? {};
  const practising = now === "reinforcement";
  const skip = practising ? ["epochs", "batch_size"] : ["steps"];
  const main = Object.keys(SETTINGS).filter((name) => settings[name] !== undefined && !skip.includes(name));
  const far = way.job ? clamp(way.job.done / (way.job.planned || 1)) : 0;
  return [
    el("div.head", {}, el("h2", {}, "The method now"), el("span.soft", {}, data.recipeName(way.name))),
    now ? el("p", {}, el("b", {}, `${data.methodName(now)}. `), data.METHODS[now]?.[1] ?? "") : el("p.soft", {}, "Nothing has begun yet."),
    way.parts.length > 1 ? el("div.parts", {}, way.parts.map((part, i) =>
      el("div", {}, el("span.bar", { "aria-hidden": true }, el("i", { style: { width: `${(i + 1 < way.part || way.state !== "running" ? 1 : i + 1 === way.part ? far : 0) * 100}%` } })), `${i + 1}. ${data.methodName(part)}`))) : null,
    el("dl.settings", {}, main.map((name) => el("div.line.pair", {}, el("dt.soft", {}, SETTINGS[name]), el("dd.strong", {}, String(settings[name])))),
      about.examples ? el("div.line.pair", {}, el("dt.soft", {}, "To learn from"), el("dd.strong", {}, whole(about.examples))) : null),
    Object.keys(settings).length ? el("details", { "data-key": "settings" }, el("summary", {}, "All settings"), el("dl", {}, Object.entries(settings).map(([name, value]) =>
      el("div.line.pair.small", {}, el("dt.soft", {}, words(name)), el("dd", {}, String(value)))))) : null,
  ];
}

function race(run, ways) {
  const done = ways
    .filter((way) => way.gain !== null && !way.short)
    .map((way) => ({ ...way, low: way.low ?? way.gain }))
    .sort((a, b) => b.low - a.low);
  if (!done.length) return null;
  const goal = state.run.marks?.minimum_gain;
  const values = done.flatMap((way) => [way.low, way.gain]).concat(goal ?? 0, 0);
  const [low, high] = [Math.min(...values), Math.max(...values, 0.01)];
  const x = (value) => ((value - low) / (high - low)) * 96 + 2;
  return [
    el("h3", { style: { "margin-top": "30px" } }, "How much better, so far"),
    el("p.soft.small", {}, "Points gained over the model in use. The line runs from the proven gain to the measured one."),
    done.map((way) => el(`div.race${way.why ? ".no" : ""}`, {}, el("span", {}, data.recipeName(way.name)),
      el("span.track", { "aria-hidden": true }, goal !== undefined ? el("i.mark", { style: { left: `${x(goal)}%` } }) : null,
        el("i.span", { style: { left: `${x(way.low)}%`, width: `${x(way.gain) - x(way.low)}%` } }), el("i.end", { style: { left: `${x(way.gain)}%` } })),
      el("span", {}, el("b", {}, `${way.gain >= 0 ? "+" : ""}${points(way.gain)}`), way.why ? " ruled out" : way.chosen ? " chosen" : " can go on"))),
    goal !== undefined ? el("p.soft.small", {}, `The upright mark is the ${points(goal)} points that the pass marks ask for.`) : null,
  ];
}

// The side panel

function gauge(name, value, share, note, over = false, mark = null) {
  return el("div.line", {}, el("div.pair", {}, el("span", {}, name), el(`span.strong${over ? ".hot" : ""}`, {}, value)),
    share === null ? null : el("div.gauge", { "aria-hidden": true }, el(`i${over ? ".over" : ""}`, { style: { width: `${clamp(share) * 100}%` } }), mark === null ? null : el("u", { style: { left: `${clamp(mark) * 100}%` } })),
    note ? el("div.soft.small", {}, note) : null);
}

function side(run, stage, way, ways) {
  const head = (title, note) => el("div.head", {}, el("h2", {}, title), note ? el("span.soft", {}, note) : null);
  if (stage === "select") return way ? [...method(way), race(run, ways)].flat().filter(Boolean) : null;
  if (stage === "curate") {
    const found = data.stageOf(run, "curate");
    if (found?.live === undefined) return [head("Why it started"), el("p", {}, run.trigger ?? "Somebody started it.")];
    const part = (name, n, note) => gauge(name, whole(n), n / Math.max(found.live, 1), note);
    return [head("What it found", run.trigger), part("Live requests with a known result", found.live), part("Missed", found.failed),
      part("Kept for a later test", found.kept_for_tests, "Never used for training"), part("May be learned from", found.usable),
      el("div.line.pair", {}, el("span", {}, "Lessons in all, with practice cases"), el("b", {}, whole(found.used)))];
  }
  if (stage === "diagnose") {
    const list = scene.piles(run);
    const all = data.stageOf(run, "diagnose")?.failures || 1;
    return [head("What was wrong"), ...(list.length ? list.map((pile) => gauge(words(pile.name), whole(pile.n), pile.n / all)) : [el("p.soft", {}, "Still looking.")])];
  }
  if (stage === "test") return exam(run, head);
  const release = run.releases.at(-1);
  if (release?.known === undefined) return [head("On live work"), el("p.soft", {}, "No results yet.")];
  const share = (n, of) => (of ? `${percent(n / of)}` : "None yet");
  return [head("On live work", release.decision === "stage" ? "Going on" : words(release.decision ?? "")),
    gauge("Results known", whole(release.known), null),
    release.decision === "stage" ? gauge("Since its share last grew", whole(release.counted), release.counted / release.needed, `The next step takes at least ${whole(release.needed)}`) : null,
    gauge("Solved by the new model", share(release.solved, release.known), release.solved / (release.known || 1), `${whole(release.solved)} of ${whole(release.known)}`),
    gauge("Solved by the model in use", share(release.solved_by_old, release.known_of_old), release.solved_by_old / (release.known_of_old || 1), `${whole(release.solved_by_old)} of ${whole(release.known_of_old)}`)].filter(Boolean);
}

function exam(run, head) {
  const marks = state.run.marks ?? {};
  const list = scene.sets(run);
  const worst = (key, pick) => {
    const found = list.map(([, set]) => set[key]).filter((value) => value !== undefined);
    return found.length === list.length && found.length ? pick(...found) : null;
  };
  const errors = list.every(([, set]) => set.new_errors !== undefined) && list.length ? Math.max(...list.map(([, set]) => set.new_errors / set.cases)) : null;
  const row = (name, value, limit, says, tell, least = false) => {
    if (limit === undefined || limit === null) return null;
    const over = value !== null && (least ? value <= limit : value > limit);
    const top = Math.max(limit * 2, value ?? 0) || 1;
    return gauge(name, value === null ? "Waiting" : tell(value), (value ?? 0) / top, says, over, limit / top);
  };
  const held = (name, mark, limit, says) => {
    if (limit === undefined || limit === null) return null;
    const known = list.length > 0 && list.every(([, set]) => set.missed);
    const broken = list.some(([, set]) => set.missed?.includes(mark));
    return gauge(name, broken ? "Over the limit" : known ? "Within the limit" : "Waiting", null, says(limit), broken);
  };
  const reason = data.stageOf(run, "test")?.reason;
  return [head("Pass marks", "The worst of all parts counts"),
    row("Better than the model in use, proven", worst("proven", Math.min), marks.minimum_gain, `More than ${points(marks.minimum_gain)} points`, (x) => `at least ${points(x)} points`, true),
    row("Serious errors", errors, marks.maximum_unacceptable_rate, `At most ${points(marks.maximum_unacceptable_rate)}%`, (x) => `${points(x)}%`),
    held("Serious errors within each kind", "errors_in_one_kind", marks.maximum_unacceptable_rate, (x) => `At most ${points(x)}%. The numbers stay sealed.`),
    held("Loss within each kind", "one_kind", marks.maximum_slice_loss, (x) => `At most ${points(x)} points. The numbers stay sealed.`),
    row("95% of replies within", worst("slowest_ms", Math.max), marks.maximum_latency_ms, `${marks.maximum_latency_ms / 1000} seconds`, (x) => `${(x / 1000).toFixed(1)} seconds`),
    row("Invalid answers", worst("invalid", Math.max), marks.maximum_invalid_output_rate, `At most ${points(marks.maximum_invalid_output_rate)}%`, (x) => `${points(x)}%`),
    reason ? el("p.line.text", {}, data.plain(reason)) : null].filter(Boolean);
}

// What stops it, what was said, every job

function watched(run, way, stage) {
  const found = [];
  const job = stage === "select" ? way?.job : run.jobs.findLast((one) => one.ended === null);
  if (stage === "select" && data.practises(job)) {
    const latest = job.points.findLast((point) => point.watch)?.watch ?? {};
    const names = Object.keys(latest).filter((name) => latest[name].every(Number.isFinite));
    if (!names.length) found.push({ name: "Falling results", value: "Not yet", share: 0, limit: "Compares the first ten steps with the latest ten, so from step 20" });
    for (const name of names) {
      const [now, most] = latest[name];
      const share = most <= 1;
      found.push({
        name: words(name), share: now / most, over: now > most,
        value: share ? (now > 0.0005 ? `${points(now)} points` : "None") : `${now.toFixed(1)} times`,
        limit: share ? `Stops above ${points(most)} points` : `Stops above ${most} times`,
      });
    }
    if (job.about.stopped) found.push({ name: "Practice stopped itself", value: "Stopped", share: 1, over: true, limit: String(job.about.stopped) });
  }
  if (job && job.ended === null && state.at === null) {
    const still = run.now - job.moved;
    const most = job.about.most_still_seconds;
    found.push({ name: "Last progress", value: still < 15 ? "Just now" : `${lasted(still)} ago`, share: most ? still / most : 0, over: most && still > most * 0.8, limit: most ? `Cancels the job after ${lasted(most)}` : "Nothing cancels it on this computer" });
  }
  const select = data.stageOf(run, "select");
  if (run.limit && select) {
    const spent = run.trials.reduce((sum, trial) => sum + (trial.compute ?? 0), 0);
    found.push({ name: "Training time used by finished ways", value: lasted(spent), share: spent / run.limit, limit: `At most ${lasted(run.limit)} for the whole run` });
  }
  return found;
}

const watch = (found) => found.length ? [
  el("div.head", {}, el("h2", {}, "What would stop it by itself")),
  el("div.grid", {}, found.map((one) => el("div", {}, el(`div.value${one.over ? ".hot" : ""}`, {}, one.value),
    el("div.gauge", { "aria-hidden": true }, el(`i${one.over || one.share > 0.8 ? ".over" : ""}`, { style: { width: `${clamp(one.share) * 100}%` } }), el("u", { style: { left: "100%" } })),
    el("div", {}, one.name), el("div.soft.small.text", {}, one.limit)))),
] : null;

function log(all) {
  const line = (one) => el("li.line", {}, el("span.soft", {}, clock(one.at)), el(`span.text${one.alarm ? ".hot" : ""}`, {}, one.text));
  return [
    el("div.head", {}, el("h2", {}, "What Core said")),
    el("ol.log", {}, all.slice(0, 6).map(line)),
    all.length > 6 ? el("details", { "data-key": "earlier" }, el("summary", {}, `${all.length - 6} earlier`), el("ol.log", {}, all.slice(6).map(line))) : null,
  ];
}

const KIND = { train: "Training", attempt: "Trying requests", measure: "Marking a model", question: "Asking the teacher", serving: "Answering live work" };
function jobs(run) {
  if (!run.jobs.length) return null;
  const row = (job) => el("tr", {},
    el("td", {}, KIND[job.kind] ?? words(job.kind), job.trial ? el("div.soft", {}, data.recipeName(job.trial.split(" ")[0])) : null),
    el("td", {}, { running: "Working", done: "Done", failed: "Failed", silent: "Silent" }[job.state], job.problem ? el("div.hot.text", {}, job.problem) : null),
    el("td", {}, clock(job.began)), el("td", {}, lasted(job.seconds)), el("td", {}, `$${job.dollars.toFixed(2)}`),
    el("td", {}, job.cases ? `${whole(job.right)} of ${whole(job.cases)} right` : job.planned ? `${whole(job.done)} of ${whole(job.planned)} done` : ""),
    el("td", {}, job.about.card ?? "This computer"));
  return el("details", { "data-key": "jobs" }, el("summary", {}, el("h2", {}, "Every job"), el("span.soft", {}, `${run.jobs.length} so far`)),
    el("div.wide", {}, el("table.list", {}, el("thead", {}, el("tr", {}, ["What", "State", "Began", "Took", "Cost", "Result", "Machine"].map((name) => el("th", { scope: "col" }, name)))),
      el("tbody", {}, run.jobs.toReversed().map(row)))));
}

// Stopping. This page only reads, so it shows the command and leaves the rest to a person.

function stop() {
  const quote = (text) => `'${String(text).replaceAll("'", "'\\''")}'`;
  const journal = quote(state.run?.journal ?? "FOLDER/journal.sqlite");
  const command = (to) => `autonode control ${journal} ${quote(state.run?.name ?? "NAME")} --set ${to} --by "your name" --reason "why"`;
  const part = (title, about, to) => [el("h3", {}, title), el("p", {}, about), el("code", {}, command(to))];
  const box = put("stop");
  box.replaceChildren(
    el("h2", { id: "stop-title" }, "Pause or stop this run"),
    el("p.soft", {}, "This page only shows. Type one of these on the computer that leads the run. What was spent so far stays spent."),
    ...part("Pause", "No new stage starts. You can carry on later.", "suspended"),
    ...part("Carry on", "After a pause this run goes on. After a stop, new runs may start again.", "running"),
    ...part("Stop for good", "Its jobs are cancelled, and a model that is being released is taken back.", "stopped"),
    el("button.pill", { style: { "margin-top": "16px" }, onclick: () => box.close() }, "Close"),
  );
  box.showModal();
}

// Starting

const scenePlace = put("scene");
scenePlace.addEventListener("mousemove", (event) => {
  const { run } = state;
  if (!run) return;
  const { then, way } = looked();
  let hover = null;
  if (data.shownStage(then) === "select" && data.practises(way?.job)) {
    const seen = data.practice(way.job);
    const b = scene.box(document.documentElement.clientWidth);
    const step = Math.floor((event.offsetX / b.right) * Math.max(seen.planned, seen.steps.length));
    hover = step < seen.steps.length ? step : null;
  }
  if (hover !== state.hover) change({ hover });
});
scenePlace.addEventListener("mouseleave", () => state.hover !== null && change({ hover: null }));
addEventListener("resize", () => draw());
document.documentElement.dataset.mode = remember() ?? "night";
refresh();
