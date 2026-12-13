// The plan: what gets mixed and how. A's section (`at`, a bar of the deck
// going out), track B (the incoming deck's, or a pick not loaded yet), B's
// section (`entry`: where B is parked, or the pick's chosen one) and the
// transition (kind and length). The engine runs it once armed (zig/plan.zig).
import type { DeckId, PlanKind } from './protocol';
import { DECKS, other } from './protocol';
import { S, onState, send } from './live.svelte';
import { barBeat, barNow, barOf, beatAt, decks, peeks, phraseOf, Track } from './track.svelte';
import { redraw } from './ui.svelte';
import { trOf } from './transitions.svelte';
import { store, stored } from './util';

export const KINDS: { id: Exclude<PlanKind, 'custom'>; lens: number[]; len: number }[] = [
  { id: 'cut', lens: [], len: 0 },
  { id: 'blend', lens: [8, 16, 32], len: 32 },
  { id: 'echo', lens: [1, 2, 4], len: 2 },
  { id: 'stems', lens: [8, 16, 32], len: 32 },
  // How long A rolls before the bar B drops on.
  { id: 'roll', lens: [1, 2, 4], len: 1 },
  // How long B's sound is scratched over A before it is let go on the bar.
  { id: 'scratch', lens: [1, 2], len: 1 },
];
/** Kinds that end on their bar: the outgoing deck stops there. */
export const endsOnBar = (kind: PlanKind) => kind === 'cut' || kind === 'roll' || kind === 'scratch';
/** Kinds that play before their bar, `len` bars: a roll on A, a scratch of B over it. */
export const playsBefore = (kind: PlanKind) => kind === 'roll' || kind === 'scratch';
type Pend = { id: number; to: DeckId; entry: number; arm: boolean; t: number };

export const PL = $state({
  kind: 'blend' as PlanKind,
  /** Kind custom: which of the transitions from Settings. */
  tr: null as string | null,
  len: 32,
  /** The outgoing deck's bar it starts on; null: as late as the track lets it play out. */
  at: null as number | null,
  /** The pick's bar heard first. */
  entry: 1,
  out: 'a' as DeckId,
  /** The engine's track number on the incoming deck, last seen. */
  inTrack: null as number | null,
  /** The library track chosen to come in, not on the incoming deck yet (null: the deck's own). */
  pick: null as number | null,
  /** Picked off the rows under the deck: the dock shows. */
  chosen: false,
  /** The pick on its way onto the incoming deck. */
  pend: null as Pend | null,
  /** The engine picked the next bar to start on. */
  follow: false,
  /** Kind scratch: the techniques B's sound is scratched with, in turn (zig/scratch.zig). */
  session: stored<string[]>('seyir.session', ['baby', 'chirp']),
});
// What this page last sent, so the engine's echo of it is not taken back in.
let sent = '', sentAt = 0;

export type Shown = {
  out: DeckId;
  to: DeckId;
  /** The track going out, and the one coming in (a pick, or the incoming deck's). */
  A: Track;
  B: Track | null;
  /** B is a pick, not loaded yet. */
  peek: boolean;
  state: 'plan' | 'armed' | 'running';
  kind: PlanKind;
  /** Kind custom: the transition's id. */
  tr: string | null;
  len: number;
  at: number;
  entry: number;
  inOk: boolean;
};

/** The bar deck `d` comes in on, if loaded and gridded: where it is parked, or cued while it plays. */
export function cueBar(d: DeckId): number | null {
  const k = S()?.decks[d], t = decks[d];
  const secs = k?.playing ? k.cue_secs : k?.position_secs;
  if (!k?.loaded || !t?.gridOk || secs == null) return null;
  const b = beatAt(t, secs);
  return b == null ? null : Math.max(1, Math.round(barOf(t, b)));
}

/** The plan shown: the engine's once armed, else the one being made. */
export function planShown(): Shown | null {
  const out = PL.out, to = other(out), A = decks[out];
  if (!A?.gridOk) return null;
  // A custom one deleted since: a blend.
  const tr = PL.kind === 'custom' ? PL.tr : null, gone = tr != null && !trOf(tr) && S()?.plan?.transition !== tr;
  const p = S()?.plan, kind = gone ? 'blend' : PL.kind, len = kind === 'cut' ? 0 : PL.len;
  let at: number;
  // Armed or running: where the engine starts it.
  if (p?.at != null) at = Math.round(barOf(A, p.at));
  // A bar chosen: while it is still ahead.
  else if (PL.at != null && PL.at >= nearest(out)) at = PL.at;
  else at = PL.at != null ? Math.max(PL.at, soonest(out)) : latestAt(A, out, endsOnBar(kind) ? 0 : len);
  const B = PL.pick != null ? (peeks.get(PL.pick)?.track ?? null) : decks[to];
  // Running, B plays from where the engine started it.
  const entry = PL.pick != null ? PL.entry : p?.state === 'running' && B?.gridOk ? Math.round(barOf(B, p.entry)) : (cueBar(to) ?? 1);
  return { out, to, A, B, peek: PL.pick != null, state: p ? p.state : 'plan', kind, tr: kind === 'custom' ? tr : null, len, at, entry, inOk: !!B?.gridOk };
}

// Not before the phrase after the next bar.
const soonest = (out: DeckId) => phraseOf(barNow(out) + 1) + 8;
/** The bar a plan `len` bars long starts on when none is chosen: as late as A lets it play out. */
export const latestAt = (A: Track, out: DeckId, len: number) => Math.max(phraseOf(Math.floor(A.barsIn) + 1 - Math.max(len, 1)), soonest(out));

/** Worth showing: a deck to mix into, a pick to bring in, or the engine's plan. */
export function planUseful(): boolean {
  const P = planShown();
  return !!P && (P.inOk || P.peek || P.state !== 'plan');
}

/** The first bar of deck `d` a plan can still start on. */
const nearest = (d: DeckId) => Math.floor(barNow(d)) + 2;

const planKey = (kind: string, tr: string | null, to: DeckId, entry: number, beats: number, session: string[] | null) =>
  `${kind}|${tr ?? ''}|${to}|${Math.round(entry * 4)}|${Math.round(beats)}|${kind === 'scratch' ? (session ?? []).join(',') : ''}`;

/** The plan to the engine, starting on A's bar `at` (null: the next bar),
 * B coming in on bar `entry` (else as shown). */
export function planSend(at: number | null, entryBar?: number) {
  const P = planShown(), B = P && decks[P.to];
  if (!P?.inOk || !B?.gridOk) return;
  const beats = P.kind === 'cut' ? 0 : P.len * 4, entry = barBeat(B, entryBar ?? P.entry);
  const session = P.kind === 'scratch' ? PL.session : undefined;
  send({ type: 'plan', kind: P.kind, deck: P.to, at: at === null ? undefined : barBeat(P.A, at), entry, beats, transition: P.tr ?? undefined, session });
  sent = planKey(P.kind, P.tr, P.to, entry, beats, session ?? null);
  sentAt = performance.now();
  PL.follow = at === null;
  if (at !== null) PL.at = at;
}

/** A change to an armed plan goes to the engine at once. */
export function planChanged(entryBar?: number) {
  if (S()?.plan?.state === 'armed') planSend(planShown()!.at, entryBar);
  redraw();
}

// What the engine has, taken in unless it is what this page just sent.
onState((s) => {
  const p = s.plan;
  if (p) {
    const to = p.to, out = other(to), A = decks[out], B = decks[to];
    // The engine has the techniques sent repeated to take up the plan's beats.
    const session = p.session && p.session.every((n, i) => n === PL.session[i % PL.session.length]) ? PL.session : p.session;
    const key = planKey(p.kind, p.transition, to, p.entry, p.beats, session);
    if (!PL.pend) PL.pick = null;
    if (key !== sent && performance.now() - sentAt > 400 && A?.gridOk && B?.gridOk) {
      PL.out = out;
      PL.kind = p.kind;
      PL.tr = p.transition;
      if (session?.length) PL.session = session;
      PL.len = p.kind === 'cut' ? 0 : p.beats / 4;
      PL.entry = Math.round(barOf(B, p.entry));
      PL.follow = p.at == null;
      if (p.at != null) PL.at = Math.round(barOf(A, p.at));
      PL.inTrack = s.decks[to].track;
      sent = key;
    }
    // Armed, B cued elsewhere (its pads): B comes in there.
    const c = cueBar(to);
    if (p.state === 'armed' && PL.pick == null && !PL.pend && c != null && B?.gridOk && c !== Math.round(barOf(B, p.entry)) && performance.now() - sentAt > 400) planSend(p.at == null ? null : Math.round(barOf(A!, p.at)), c);
    return;
  }
  sent = '';
  PL.follow = false;
  const pa = s.decks.a.playing, pb = s.decks.b.playing;
  if (pa !== pb && (pa ? 'a' : 'b') !== PL.out) {
    Object.assign(PL, { out: pa ? 'a' : 'b', at: null, entry: 1, pick: null, chosen: false, pend: null });
  }
  const to = other(PL.out), t = s.decks[to].track, x = PL.pend;
  if (x && (x.to !== to || performance.now() - x.t > 30000)) PL.pend = null;
  else if (x) {
    // The pick is on the deck, its grid in: it comes in where chosen.
    const B = decks[to];
    if (s.library?.decks[DECKS.indexOf(to)] === x.id && B?.gridOk && B.key === `${to}:${t}`) {
      Object.assign(PL, { pend: null, inTrack: t, pick: null, entry: x.entry });
      send({ type: 'jump', deck: to, at: barBeat(B, x.entry) });
      const P = planShown();
      if (x.arm && P) planSend(P.at, x.entry);
    }
  } else if (t !== PL.inTrack) Object.assign(PL, { inTrack: t, entry: 1, pick: null, chosen: false });
});

/** A kind built in, or `tr`, one from Settings. */
export function setKind(id: PlanKind, tr: string | null = null) {
  if (id === PL.kind && tr === (id === 'custom' ? PL.tr : null)) return;
  PL.kind = id;
  PL.tr = tr;
  PL.len = id === 'custom' ? (trOf(tr)?.bars ?? 16) : KINDS.find((k) => k.id === id)!.len;
  planChanged();
}
/** Technique `name` in the scratch session, or out of it; never none. */
export function toggleTechnique(name: string) {
  const s = PL.session.includes(name) ? PL.session.filter((x) => x !== name) : [...PL.session, name].slice(-8);
  if (!s.length) return;
  PL.session = s;
  store('seyir.session', JSON.stringify(s));
  planChanged();
}
export function setLen(v: number) {
  if (v === PL.len) return;
  PL.len = v;
  planChanged();
}
export function setAt(v: number) {
  if (v === PL.at && !PL.follow) return;
  PL.at = v;
  PL.follow = false;
  planChanged();
}
