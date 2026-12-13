// The engine as the page sees it: its state over /ws at 30 Hz, the pieces of
// its tracks as they come, and commands back.
import type { Command, DeckId, State } from './protocol';

const BUILD = document.querySelector<HTMLMetaElement>('meta[name="seyir-build"]')?.content ?? '__BUILD__';

export const live = $state({
  connected: false,
  /** Bumped on each (re)connection: what was fetched may be stale. */
  epoch: 0,
  /** This browser may drive seyir: its own computer's, or a phone paired with it. */
  paired: true,
  /** Why the last pairing failed. */
  pairErr: '',
  /** On seyir's own computer, not a phone: it may quit seyir. */
  desk: false,
  /** Quit from this page: nothing to reconnect to. */
  stopped: false,
});

// The last state, replaced whole at each message: raw, as a new object 30
// times a second is not worth proxying.
let raw = $state.raw<State | null>(null);
export const S = () => raw;

let ws: WebSocket | null = null;
// performance.now() when the last state came: what the playheads move on from.
let sAt = 0;
const listeners = new Set<(s: State) => void>();
/** Called on each state message, after `S()` has it. */
export function onState(f: (s: State) => void) {
  listeners.add(f);
  return () => listeners.delete(f);
}
const pieceListeners = new Set<(b: ArrayBuffer) => void>();
/** Called on each binary message: a piece of a track, after the state that shows it. */
export function onPiece(f: (b: ArrayBuffer) => void) {
  pieceListeners.add(f);
  return () => pieceListeners.delete(f);
}

export async function connect() {
  const p = await pairedNow().catch(() => null);
  if (p == null) return void setTimeout(connect, 1000);
  live.paired = p;
  if (!p) return;
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    live.connected = true;
    live.epoch++;
  };
  ws.onclose = () => {
    live.connected = false;
    if (!live.stopped) setTimeout(connect, 1000);
  };
  ws.onmessage = (e) => {
    if (e.data instanceof ArrayBuffer) {
      for (const f of pieceListeners) f(e.data);
      return;
    }
    const s = JSON.parse(e.data) as State;
    raw = s;
    sAt = performance.now();
    for (const f of listeners) f(s);
    reloadIfStale(s);
  };
}

// The code in the address seyir's QR code opens is tried first.
async function pairedNow(): Promise<boolean> {
  const q = new URLSearchParams(location.search), code = q.get('pair');
  if (code) {
    q.delete('pair');
    history.replaceState(null, '', location.pathname + (q.size ? `?${q}` : '') + location.hash);
    if (await pair(code)) return true;
  }
  const r = await fetch('/api/pair');
  if (!r.ok) return false;
  const p = await r.json();
  live.desk = !!p.desk;
  return p.paired;
}

/** Stops seyir, as its menu bar item's Quit does; false if it would not. */
export async function quit(): Promise<boolean> {
  live.stopped = true;
  const r = await fetch('/api/quit', { method: 'POST' }).catch(() => null);
  if (!r?.ok) live.stopped = false;
  return live.stopped;
}

/** Pairs this browser with the code seyir shows; false, and `live.pairErr` says why. */
export async function pair(code: string): Promise<boolean> {
  const r = await fetch('/api/pair', { method: 'POST', body: JSON.stringify({ code }) }).catch(() => null);
  live.pairErr = r?.ok ? '' : r ? await r.text() : 'seyir did not answer';
  return !!r?.ok;
}

export const send = (c: Command) => ws?.readyState === 1 && ws.send(JSON.stringify(c));

// A page older than the engine reloads, once per engine build.
function reloadIfStale(s: State) {
  if (s.build && !BUILD.startsWith('__') && s.build !== BUILD && sessionStorage.getItem('seyir-build') !== s.build) {
    sessionStorage.setItem('seyir-build', s.build);
    location.reload();
  }
}

/** Where deck `d` plays now: the last position moved on at its rate since (a held record: 0). */
export function pos(d: DeckId): number {
  const s = raw;
  if (!s) return 0;
  const k = s.decks[d];
  if (!k.loaded) return 0;
  const extra = (k.rate || 0) * Math.min(performance.now() - sAt, 250) / 1000;
  // A record can take a deck before its start or past its end.
  const p = k.position_secs + extra;
  return k.position_secs > k.duration_secs ? p : Math.min(p, k.duration_secs);
}

export const moving = () => !!raw && !!(raw.decks.a.rate || raw.decks.b.rate);
