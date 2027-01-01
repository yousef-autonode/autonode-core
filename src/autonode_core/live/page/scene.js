// The picture at the top. Dunes and sea are drawn from the run's own numbers, nothing is made up
// but the stars and the grain.
import { ENDS, clamp, practice, practises, shownStage, stageOf } from "./data.js";

const rough = (n) => {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
};
const mix = (a, b, k) => a + (b - a) * k;
const ease = (k) => k * k * (3 - 2 * k);
const GRAINS = 600;
export const KINDS_SHOWN = 5;

export function box(width) {
  const wide = width >= 900;
  return {
    w: width,
    wide,
    pad: wide ? 48 : 18,
    height: wide ? 756 : 960,
    horizon: wide ? 548 : 740,
    right: wide ? width - 330 : width - 12,
    sea: wide ? 156 : 138,
    lift: wide ? 42 : 24,
    tall: wide ? 138 : 84,
    orb: wide ? 300 : 530,
  };
}

// The piles of the first two stages, each with its share of the width.
export function piles(run) {
  const stage = shownStage(run);
  const found = stageOf(run, stage);
  const live = stageOf(run, "curate")?.live;
  if (stage === "curate") {
    if (live === undefined) return [];
    const { failed, kept_for_tests: kept } = found;
    return [
      { n: live - failed, name: "solved", tone: "lit" },
      { n: failed, name: "missed", tone: "bad" },
      ...(kept ? [{ n: kept, name: "of all, kept for a later test", tone: "sand", apart: true }] : []),
    ];
  }
  const NAMES = { model_behaviour: "the model's own mistakes", unexplained: "no clear cause" };
  return Object.entries(found?.causes ?? {})
    .filter(([, n]) => n > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([name, n]) => ({
      n,
      name: NAMES[name] ?? name.replaceAll("_", " "),
      tone: name === "model_behaviour" ? "bad" : "sand",
    }));
}

function heap(count) {
  const out = [];
  let base = Math.max(3, Math.ceil(Math.sqrt(5.4 * count)));
  for (let row = 0; out.length < count; row++) {
    for (let i = 0; i < base && out.length < count; i++) out.push([i - (base - 1) / 2, row]);
    base = Math.max(1, base - 3 + (row % 2));
  }
  return out;
}

export function lossAt(job, b) {
  const seen = job.points.filter((point) => point.loss !== undefined);
  if (!seen.length) return null;
  const most = Math.max(...seen.map((point) => point.loss), 1e-9);
  const planned = job.about.steps ?? job.planned ?? seen.at(-1).step;
  const tall = b.wide ? 190 : 130;
  const dots = seen.map((point) => [
    clamp(point.step / Math.max(planned, 1)) * b.right,
    b.horizon - clamp(point.loss / most, 0, 1) * tall,
  ]);
  return { seen, dots, first: seen[0].loss, now: seen.at(-1).loss, far: seen.at(-1).step / planned };
}

export function paint(canvas, run, way, day, width, hover) {
  const b = box(width);
  const scale = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(b.w * scale);
  canvas.height = Math.round(b.height * scale);
  const g = canvas.getContext("2d");
  g.setTransform(scale, 0, 0, scale, 0, 0);
  const fade = (top, bottom, stops) => {
    const made = g.createLinearGradient(0, top, 0, bottom);
    for (const [at, color] of stops) made.addColorStop(at, color);
    return made;
  };
  g.fillStyle = fade(0, b.horizon, day
    ? [[0, "#85CED1"], [0.55, "#A6DEDD"], [1, "#F9F1E1"]]
    : [[0, "#05202B"], [0.45, "#0A303C"], [0.85, "#14616A"], [1, "#2C8A8C"]]);
  g.fillRect(0, 0, b.w, b.horizon);
  g.fillStyle = fade(b.horizon, b.height, day
    ? [[0, "#F7B48C"], [0.12, "#9AD6D6"], [1, "#85CED1"]]
    : [[0, "#6E2A12"], [0.1, "#173F48"], [0.4, "#0A303C"], [1, "#061F29"]]);
  g.fillRect(0, b.horizon, b.w, b.height - b.horizon);
  if (!day)
    for (let i = 0; i < 34; i++) {
      g.fillStyle = `rgba(249,241,225,${0.15 + rough(i + 90) * 0.4})`;
      g.fillRect(rough(i) * b.w, rough(i + 50) * b.horizon * 0.5, 1.4, 1.4);
    }
  const tone = {
    day,
    fade,
    lit: day ? "#0A303C" : "#98F4E9",
    dim: day ? "rgba(10,48,60,.22)" : "rgba(133,206,209,.2)",
    bad: day ? "#F45223" : "#FF6A3A",
    sand: day ? "#E2A63E" : "#F9D99A",
    line: day ? "#0A303C" : "#F9F1E1",
  };
  const stage = shownStage(run);
  if (stage === "select") paintLesson(g, b, tone, way, hover);
  else if (stage === "test") paintExam(g, b, tone, run);
  else if (stage === "release") paintRelease(g, b, tone, run);
  else paintPiles(g, b, tone, run);
  grain(g, b);
}

let noise = null;
function grain(g, b) {
  if (!noise) {
    noise = document.createElement("canvas");
    noise.width = noise.height = 160;
    const q = noise.getContext("2d");
    const image = q.createImageData(160, 160);
    for (let i = 0; i < image.data.length; i += 4) {
      image.data.fill(rough(i) * 255, i, i + 3);
      image.data[i + 3] = 20;
    }
    q.putImageData(image, 0, 0);
  }
  g.globalCompositeOperation = "overlay";
  g.fillStyle = g.createPattern(noise, "repeat");
  g.fillRect(0, 0, b.w, b.height);
  g.globalCompositeOperation = "source-over";
}

function orb(g, x, y, day) {
  const glow = g.createRadialGradient(x, y, 4, x, y, 90);
  glow.addColorStop(0, day ? "rgba(255,250,235,.95)" : "rgba(249,217,154,.55)");
  glow.addColorStop(1, "rgba(249,217,154,0)");
  g.fillStyle = glow;
  g.fillRect(x - 90, y - 90, 180, 180);
  g.fillStyle = day ? "#FFFDF4" : "#FCE9BE";
  g.beginPath();
  g.arc(x, y, 13, 0, 7);
  g.fill();
}

function dune(g, dots, base, top, depth, tone) {
  g.beginPath();
  g.moveTo(dots[0][0], base);
  for (const [x, y] of dots) g.lineTo(x, y);
  g.lineTo(dots.at(-1)[0], base);
  g.closePath();
  const near = depth > 0.5;
  g.fillStyle = tone.fade(top, base, tone.day
    ? [[0, "#FFE9C4"], [0.25, near ? "#FF8A55" : "#F7B98F"], [0.75, near ? "#F45223" : "#F08B5E"], [1, near ? "#E2663A" : "#F2A47C"]]
    : [[0, "#F9C987"], [0.12, near ? "#F0683A" : "#C9683F"], [0.55, near ? "#C14913" : "#8A3A1C"], [1, near ? "#6A200C" : "#4A2418"]]);
  g.fill();
  g.beginPath();
  dots.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  g.strokeStyle = tone.day ? "#FFF6E2" : "#FCE0A8";
  g.lineWidth = 1.6;
  g.stroke();
}

function paintLesson(g, b, tone, way, hover) {
  const job = way?.job;
  if (!job || (!job.points.length && !practises(job))) {
    orb(g, 60, b.orb - 150 > 0 ? b.orb - 70 : 150, tone.day);
    return;
  }
  if (!practises(job)) {
    const loss = lossAt(job, b);
    if (!loss) return;
    orb(g, clamp(loss.dots.at(-1)[0], 30, b.w - 30), b.orb - (b.wide ? 70 : 0), tone.day);
    const dots = [[0, loss.dots[0][1]], ...loss.dots];
    dots.push([dots.at(-1)[0] + 18, b.horizon]);
    dune(g, dots, b.horizon, b.horizon - (b.wide ? 190 : 130), 1, tone);
    return;
  }
  const { steps, curves, planned } = practice(job);
  const wide = b.right / Math.max(planned, steps.length, 1);
  const now = steps.length * wide;
  orb(g, clamp(now, 30, b.w - 30), b.orb - (b.wide ? 70 : 0), tone.day);
  const shown = curves.slice(0, KINDS_SHOWN).sort((p, q) => q.now - p.now);
  shown.forEach((curve, k) => {
    const back = shown.length - 1 - k;
    const base = b.horizon - back * b.lift;
    const dots = curve.shares.map((share, n) => [(n + 0.5) * wide, base - share * b.tall]);
    dots.unshift([0, dots[0][1]]);
    const [x, y] = dots.at(-1);
    for (let i = 1; i <= 12; i++) dots.push([x + (i / 12) * (30 + back * 15), mix(y, b.horizon, ease(i / 12))]);
    dune(g, dots, b.horizon + 1, base - b.tall, shown.length > 1 ? k / (shown.length - 1) : 1, tone);
  });
  const colors = { solved: tone.lit, not_clear: tone.sand, not_solved: tone.dim, serious_error: tone.bad };
  steps.forEach((step, n) => {
    const height = b.sea / Math.max(step.of, 1);
    let row = 0;
    for (const end of ENDS)
      for (let i = 0; i < step.count[end]; i++, row++) {
        g.fillStyle = colors[end];
        const thick = Math.min(end === "serious_error" ? 3.2 : 2.2, height * 0.8);
        g.fillRect(n * wide + 0.5, b.horizon + 10 + row * height, Math.max(1, wide - 1.6), thick);
      }
  });
  if (hover !== null && steps[hover]) {
    g.globalAlpha = 0.7;
    g.fillStyle = tone.line;
    const top = b.horizon - b.lift * 4 - b.tall;
    g.fillRect((hover + 0.5) * wide, top, 1, b.horizon + b.sea + 10 - top);
    g.globalAlpha = 1;
  }
}

export function pileAt(list, index) {
  // Wide piles get more room than small ones.
  const room = list.map((pile) => Math.sqrt(pile.n) + 6);
  const all = room.reduce((sum, x) => sum + x, 0);
  const before = room.slice(0, index).reduce((sum, x) => sum + x, 0);
  return (before + room[index] / 2) / all;
}

export const grainOf = (list) => Math.max(1, Math.ceil(list.reduce((n, pile) => n + pile.n, 0) / GRAINS));

function paintPiles(g, b, tone, run) {
  orb(g, b.w * 0.82, b.orb + (b.wide ? 30 : 0), tone.day);
  const list = piles(run);
  const each = grainOf(list);
  const size = b.wide ? 9.4 : 4.6;
  list.forEach((pile, index) => {
    for (const [i, row] of heap(Math.max(1, Math.round(pile.n / each)))) {
      const x = pileAt(list, index) * b.w + i * size;
      const y = b.horizon - 4 - row * size * 0.94;
      g.fillStyle = tone[pile.tone];
      g.beginPath();
      g.arc(x, y, size * 0.4, 0, 7);
      g.fill();
      g.globalAlpha = 0.16;
      g.beginPath();
      g.ellipse(x, 2 * b.horizon - y + 6, size * 0.5, size * 0.24, 0, 0, 7);
      g.fill();
      g.globalAlpha = 1;
    }
  });
}

export const sets = (run) => Object.entries(stageOf(run, "test")?.sets ?? {});

function paintExam(g, b, tone, run) {
  orb(g, b.w * 0.9, b.orb, tone.day);
  const list = sets(run);
  const all = list.reduce((n, [, set]) => n + set.cases, 0);
  if (!all) return;
  const each = Math.ceil(all / 2400);
  const gap = b.wide ? 34 : 12;
  const rows = all / each < 200 ? 6 : b.wide ? 12 : 20;
  const counts = list.map(([, set]) => Math.ceil(set.cases / each));
  const columns = counts.reduce((n, count) => n + Math.ceil(count / rows), 0);
  const wide = Math.min(40, (b.w - 2 * b.pad - gap * (list.length - 1)) / columns);
  const high = (b.wide ? 126 : 130) / rows;
  let column = 0;
  list.forEach(([, set], index) => {
    for (const [who, up] of [["new", true], ["old", false]]) {
      const right = set[`${who}_right`];
      const count = counts[index];
      for (let i = 0; i < count; i++) {
        const place = (i + 0.5) * each;
        g.fillStyle = right === undefined || (place >= right && place < set.cases - set[`${who}_errors`])
          ? tone.dim : place < right ? tone.lit : tone.bad;
        const row = i % rows;
        const y = up ? b.horizon - 8 - (row + 1) * high : b.horizon + 10 + row * high;
        const x = b.pad + (column + Math.floor(i / rows)) * wide + index * gap;
        g.fillRect(x, y, Math.max(1, wide - (b.wide ? 2 : 0.7)), high - (b.wide ? 2.4 : 1.4));
      }
    }
    column += Math.ceil(counts[index] / rows);
  });
}

function paintRelease(g, b, tone, run) {
  const release = run.releases.at(-1);
  const back = release?.decision === "rollback" || run.ending === "rollback";
  const far = !release ? 0 : release.decision === "promote" ? 1 : clamp(release.counted / Math.max(release.needed, 1));
  const x = far * b.right;
  const tall = (b.wide ? 190 : 130) * (release?.decision === "promote" ? 1 : release?.share ?? 0);
  orb(g, clamp(x, 30, b.w - 30), b.orb, tone.day);
  if (!release) return;
  if (x > 4 && !back) {
    const dots = [];
    for (let at = 0; at <= x; at += 3)
      dots.push([at, b.horizon - tall * ease(clamp(at / 40)) - Math.sin(at / 60) * 5 * clamp(at / 40)]);
    dots.push([x + 24, b.horizon]);
    dune(g, dots, b.horizon + 1, b.horizon - tall, 1, tone);
  }
  const dashes = (known, solved, up) => {
    for (let i = 0; i < Math.min(known, 1000); i++) {
      // Spread evenly, so that the share that was solved shows at a glance.
      const good = Math.floor(((i + 1) * solved) / known) > Math.floor((i * solved) / known);
      g.fillStyle = good ? (up ? (tone.day ? "#0A303C" : "#FFF1CF") : tone.lit) : up ? tone.bad : tone.dim;
      const at = Math.min(44, x / 2) + ((i + 0.5) / Math.max(known, 1)) * Math.max(x - 56, x / 2);
      const y = up ? b.horizon - 12 - rough(i + 200) * Math.max(tall - 34, 40) : b.horizon + 12 + rough(i) * b.sea;
      g.fillRect(at, y, b.wide ? 10 : 5, 2.4);
    }
  };
  dashes(release.known_of_old, release.solved_by_old, false);
  dashes(release.known, release.solved, true);
  if (back) {
    const at = Math.max(x, 60);
    const y = b.horizon - 80;
    const glow = g.createRadialGradient(at, y, 2, at, y, 70);
    glow.addColorStop(0, "rgba(255,120,70,1)");
    glow.addColorStop(0.2, "rgba(244,82,35,.6)");
    glow.addColorStop(1, "rgba(244,82,35,0)");
    g.fillStyle = glow;
    g.fillRect(at - 70, y - 70, 140, 140);
  }
}
