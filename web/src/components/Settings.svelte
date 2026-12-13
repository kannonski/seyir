<script lang="ts">
  // Settings: a drawer on the Mac, a sheet on a phone.
  import { S, live, quit, send } from '../lib/live.svelte';
  import { FX_GROUPS, FX_KINDS, isFav, type Pass } from '../lib/protocol';
  import { LAYOUT_NAME, LAYOUTS, phoneView, SECS, setLayout, setPhase, setPicks, setRack, setSec, setWave, toast, ui, type Layout, type PhaseLook, type PicksLook, type Sec } from '../lib/ui.svelte';
  import { KEY_ROWS, keyName } from '../lib/keys.svelte';
  import { COL } from '../lib/wave';
  import { qr } from '../lib/qr';
  import { dim, drawer } from '../lib/motion';
  import TransitionEditor from './TransitionEditor.svelte';
  import ServerForm from './ServerForm.svelte';
  import { SRC, showServer, sourcesFetch } from '../lib/library.svelte';
  import type { Server } from '../lib/protocol';
  import type { IconName } from '../lib/icons';
  import Icon from './Icon.svelte';

  type Info = { library: string | null; address: string; name: string; controller: string | null };
  let info = $state<Info | null>(null);
  let devs = $state<{ devices: string[]; current: string } | null>(null);
  let devErr = $state('');
  let part = $state('plat');
  type Place = { path: string; name: string; where: string; tracks: number | null; here: boolean; on: boolean };
  let places = $state<Place[]>([]);
  /** The folder seyir is starting again on. */
  let switching = $state<string | null>(null);
  let adding = $state(false);
  const srvState = (x: Server) =>
    x.state === 'refused' ? 'wrong password' : x.state === 'offline' ? 'offline' : x.state === 'connecting' ? 'connecting…' : x.read < x.end ? `reading ${Math.floor((100 * x.read) / x.end)}%` : !x.shown ? 'hidden' : `${x.tracks.toLocaleString()} tracks`;

  const ICON: Record<Sec, IconName> = {
    audio: 'volume-2',
    ctrl: 'keyboard',
    lib: 'library',
    look: 'eye',
    fx: 'wand-sparkles',
    mix: 'arrow-right-left',
    phones: 'smartphone',
  };
  const NAME: Record<Sec, string> = { audio: 'Audio', ctrl: 'Controls', lib: 'Library', look: 'Display', fx: 'Effects', mix: 'Transitions', phones: 'Phones' };
  // A second press within a few seconds quits.
  let sure = $state(false), sureT = 0;
  function quitPress() {
    if (sure) return void quit();
    sure = true;
    clearTimeout(sureT);
    sureT = setTimeout(() => (sure = false), 4000);
  }
  const rk = $derived(S()?.rack);
  const C = $derived(S()?.computer);
  const ENGINE: Record<string, string> = { mlx: 'Apple GPU', cuda: 'NVIDIA GPU', directml: 'GPU', coreml: 'Mac GPU', cpu: 'CPU' };
  const times = (x: number) => `${x >= 10 ? x.toFixed(0) : x.toFixed(1)}×`;
  const compName = $derived(C ? [ENGINE[C.engine] ?? 'No stems engine', C.speed ? times(C.speed) : '', `${C.memory_gb} GB`].filter(Boolean).join(' · ') : '');
  /** What it falls short of. */
  const compShort = $derived(
    C?.tier === 'offline' ? [(C.speed ?? 0) < C.need ? `${times(C.speed ?? 0)} of ${C.need}×` : '', C.memory_gb < C.light_gb ? `${C.memory_gb} of ${C.light_gb} GB` : ''].filter(Boolean).join(' · ') : '',
  );
  const favs = $derived(rk ? FX_KINDS.filter((k) => isFav(rk, k)).length : 0);
  // The keyboard's map is for the desk; on a phone, only a controller's.
  const shown = $derived(SECS.filter((s) => s !== 'ctrl' || info?.controller || !phoneView()));
  const sec = $derived(shown.includes(ui.sec) ? ui.sec : 'audio');

  async function loadInfo() {
    const r = await fetch('/api/settings').catch(() => null);
    if (r?.ok) info = await r.json();
  }
  async function loadDevs() {
    const r = await fetch('/api/devices').catch(() => null);
    if (r?.ok) (devs = await r.json()), (devErr = '');
    else devErr = r ? await r.text() : 'no answer';
  }
  async function pick(name: string) {
    if (devs) devs.current = name;
    await fetch('/api/device', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ device: name }) });
    setTimeout(loadDevs, 600);
  }
  $effect(() => {
    if (ui.settings) loadPlaces(), sourcesFetch(), loadImport();
  });

  // From Serato and rekordbox: only what seyir has no say on yet.
  type Report = { crates: number; added: number; tracks: number; hot: number; cues: number; loops: number; bar_ones: number; missing: number };
  let serato = $state<{ dir: string; crates: number }[]>([]);
  let importing = $state<'serato' | 'rekordbox' | null>(null);
  let grid = $state(false);
  let imported = $state('');
  const seratoCrates = $derived(serato.reduce((n, x) => n + x.crates, 0));
  const plural = (n: number, w: string) => `${n.toLocaleString()} ${w}${n === 1 ? '' : 's'}`;
  async function loadImport() {
    const r = await fetch('/api/import').catch(() => null);
    if (r?.ok) serato = (await r.json()).serato;
  }
  async function runImport(from: 'serato' | 'rekordbox', body?: File) {
    if (importing) return;
    importing = from;
    imported = '';
    const r = await fetch(`/api/import?from=${from}&grid=${grid ? 1 : 0}`, { method: 'POST', body }).catch(() => null);
    importing = null;
    if (!r?.ok) return toast(r ? await r.text() : 'no answer');
    const x: Report = await r.json();
    const marks = [x.hot && plural(x.hot, 'hot cue'), x.cues && plural(x.cues, 'cue'), x.loops && plural(x.loops, 'loop'), x.bar_ones && `bar 1 on ${plural(x.bar_ones, 'track')}`].filter(Boolean).join(', ');
    imported = [
      `${from === 'serato' ? 'Serato' : 'rekordbox'}: ${plural(x.crates, 'crate')}${x.added ? ` (${plural(x.added, 'track')} added)` : ''}`,
      x.tracks ? `${plural(x.tracks, 'track')} given ${marks}` : 'nothing new to mark',
      x.missing ? `${plural(x.missing, 'track')} not in the library` : '',
    ]
      .filter(Boolean)
      .join(' · ');
  }
  function pickXml(el: HTMLInputElement) {
    const f = el.files?.[0];
    el.value = '';
    if (f) runImport('rekordbox', f);
  }
  // Again when the output moves: the Rane taking it or letting it go.
  const device = $derived(S()?.device);
  $effect(() => {
    if (!ui.settings) return;
    void device;
    loadInfo();
    loadDevs();
  });
  async function loadPlaces() {
    const r = await fetch('/api/places').catch(() => null);
    if (r?.ok) places = (await r.json()).places;
  }
  async function switchTo(body: { path?: string; choose?: boolean }) {
    if (switching != null) return;
    switching = body.path ?? '';
    const r = await fetch('/api/places', { method: 'POST', body: JSON.stringify(body) }).catch(() => null);
    const j = r?.ok ? await r.json() : null;
    if (!j?.restart) {
      switching = null;
      if (r && !r.ok) toast(await r.text());
      return;
    }
    // Back on the new library once the state stream is.
    const e0 = live.epoch;
    const t = setInterval(() => live.epoch !== e0 && live.connected && (clearInterval(t), location.reload()), 300);
  }

  // Drawn in the miniature: two rows, two lines of chips, two rows with sections.
  const LOOKS: { id: PicksLook; name: string; rects: [number, number, number, number, number][] }[] = [
    { id: 'rows', name: 'Rows', rects: [[10, 7, 150, 11, 0], [170, 7, 60, 11, 1], [10, 22, 120, 11, 0], [170, 22, 60, 11, 1]] },
    { id: 'chips', name: 'Chips', rects: [[10, 6, 66, 13, 2], [84, 6, 66, 13, 2], [158, 6, 72, 13, 2], [10, 22, 66, 13, 2], [84, 22, 66, 13, 2], [158, 22, 72, 13, 2]] },
    { id: 'sections', name: 'Sections', rects: [[10, 7, 60, 11, 0], [76, 7, 40, 11, 3], [120, 7, 70, 11, 4], [194, 7, 36, 11, 3], [10, 22, 60, 11, 0], [76, 22, 64, 11, 4], [144, 22, 86, 11, 3]] },
  ];
  // Two lanes over the list; two strips over it; the list beside the waves.
  const LAYS: Record<Layout, [number, number, number, number, number][]> = {
    lanes: [[10, 3, 34, 10, 0], [48, 3, 142, 10, 1], [194, 3, 36, 10, 6], [10, 15, 34, 10, 0], [48, 15, 142, 10, 1], [194, 15, 36, 10, 6], [10, 29, 220, 3, 2], [10, 35, 220, 3, 2]],
    mixdig: [[10, 3, 220, 5, 0], [10, 10, 220, 5, 0], [10, 19, 220, 3, 2], [10, 25, 220, 3, 2], [10, 31, 220, 3, 2], [10, 37, 220, 2, 2]],
    side: [[10, 3, 84, 3, 2], [10, 9, 84, 3, 2], [10, 15, 84, 3, 2], [10, 21, 84, 3, 2], [10, 27, 84, 3, 2], [10, 33, 84, 3, 2], [102, 3, 128, 8, 1], [102, 13, 128, 8, 1], [102, 25, 62, 12, 0], [168, 25, 62, 12, 0]],
    mixer: [[10, 3, 220, 5, 1], [10, 10, 220, 5, 1], [10, 18, 86, 12, 0], [100, 18, 5, 12, 6], [109, 18, 22, 12, 4], [135, 18, 5, 12, 6], [144, 18, 86, 12, 0], [10, 33, 220, 2, 2], [10, 37, 220, 2, 2]],
  };
  const INK = ['#ffffff40', '#34d39966', '#ffffff24', '#93c5fd55', '#fbbf2455', '#ffb020', '#ffb02088', '#4f8cff', '#4f8cff88', '#ececf0'];
  const PHASES: { id: PhaseLook; name: string; rects: [number, number, number, number, number][] }[] = [
    { id: 'rows', name: 'Rows', rects: [[30, 7, 3, 12, 5], [56, 9, 2, 8, 6], [82, 9, 2, 8, 6], [108, 9, 2, 8, 6], [134, 7, 3, 12, 5], [160, 9, 2, 8, 6], [186, 9, 2, 8, 6], [212, 9, 2, 8, 6], [36, 22, 3, 12, 7], [62, 24, 2, 8, 8], [88, 24, 2, 8, 8], [114, 24, 2, 8, 8], [140, 22, 3, 12, 7], [166, 24, 2, 8, 8], [192, 24, 2, 8, 8], [218, 24, 2, 8, 8], [24, 4, 2, 32, 9]] },
    { id: 'boxes', name: 'Boxes', rects: [[10, 7, 52, 11, 2], [66, 7, 52, 11, 5], [122, 7, 52, 11, 2], [178, 7, 52, 11, 2], [10, 22, 52, 11, 2], [66, 22, 52, 11, 2], [74, 22, 44, 11, 7], [122, 22, 10, 11, 7], [132, 22, 42, 11, 2], [178, 22, 52, 11, 2]] },
    { id: 'needle', name: 'Needle', rects: [[10, 15, 220, 10, 2], [108, 15, 24, 10, 1], [129, 6, 4, 28, 5]] },
  ];
  const close = () => (ui.settings = false);
  const L = $derived(S()?.library);
  // Sounds like comes with the styles: one run finds both.
  const done = $derived(
    L
      ? ([
          ['BPM & key', L.analysed, 'analysis'],
          ['Sounds like', L.embedded, 'styles'],
          ['Styles', L.styled, 'styles'],
          ['Beats', L.beats, 'beats'],
          ['Sections', L.sections, 'sections'],
        ].filter(([, n]) => n != null) as [string, number, Pass][])
      : [],
  );

  // At least an octave: the other end moves to keep one.
  function bpmRange(i: 0 | 1, el: HTMLInputElement) {
    if (!L?.bpm) return;
    const r: [number, number] = [L.bpm[0], L.bpm[1]];
    const v = Math.round(Number(el.value));
    if (!(v >= 20 && v <= 400)) return void (el.value = String(r[i]));
    r[i] = v;
    if (r[1] + 1 < 2 * r[0]) {
      if (i === 0) r[1] = Math.min(400, 2 * r[0] - 1);
      else r[0] = Math.max(20, Math.floor((r[1] + 1) / 2));
    }
    if (r[1] + 1 < 2 * r[0]) return void (el.value = String(L.bpm[i]));
    send({ type: 'bpm_range', range: r });
  }

  // The Rane, drawn: [part, path].
  const circle = (cx: number, cy: number, r: number) => `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
  const rect = (x: number, y: number, w: number, h: number) => `M${x} ${y}h${w}v${h}h${-w}Z`;
  const pads = (x0: number) => [0, 1].map((r) => [0, 1, 2, 3].map((c) => rect(x0 + c * 31, 186 + r * 18, 27, 14)).join('')).join('');
  const RANE: [string, string][] = [
    ['plat', circle(104, 98, 74) + circle(104, 98, 18) + circle(336, 98, 74) + circle(336, 98, 18)],
    ['pads', pads(44) + pads(276)],
    ['tempo', rect(12, 52, 8, 104) + rect(420, 52, 8, 104)],
    ['play', circle(18, 192, 7) + circle(18, 212, 7) + circle(422, 192, 7) + circle(422, 212, 7)],
    ['browse', circle(220, 20, 9)],
    ['mixer', [204, 236].map((x) => circle(x, 48, 7) + circle(x, 70, 7) + circle(x, 92, 7) + rect(x - 4, 112, 8, 56)).join('') + rect(194, 202, 52, 9)],
  ];
  const MAP: [string, string, string][] = [
    ['plat', 'Platters', 'scratch, nudge'],
    ['play', 'Play · Cue', 'hold Cue, press Play: it plays on'],
    ['tempo', 'Tempo', 'its button: ±8, 16, 50 %'],
    ['pads', 'HOT CUE', 'cues 1–8 · Shift clears'],
    ['pads', 'SAVED LOOP', 'the sections 1–8'],
    ['pads', 'STEMS mode', 'vocals, melody, bass, drums · acapella, inst, beat, all (echo out)'],
    ['browse', 'Browse · Load', 'the library · onto the deck'],
    ['sync', 'Sync', 'to the other deck'],
    ['loop', 'Loop · ½ · ×2', '4 beats, halved, doubled'],
    ['bend', 'Pitch bend', '±4 % while held'],
    ['stems', 'Acapella · Instrumental', 'vocals or the rest'],
    ['cfx', 'CFX · Filter', 'lit: the knob filters the deck · blinks while filtering'],
    ['bar', 'Shift + Param ◂ ▸', 'bar 1 a beat earlier, later'],
    ['mixer', 'EQ · Faders · Crossfader', 'in the Rane'],
    ['fx', 'HW / SW FX', 'SW: the FX section plays seyir’s rack'],
    ['fx', 'FX 1–6 · Paddles', 'arm a slot · the armed effects on the deck'],
    ['fx', 'Hold FX + Parameter', 'that slot’s next favourite'],
    ['fx', 'Depth · Joystick ▴ ▾', 'the armed effects’ amount · beats'],
  ];

  // Phones pair from this computer's page; each code pairs one.
  // `address` for the QR (https once seyir has a certificate), `plain` to type.
  type Pairing = { address: string; plain?: string; code: string; phones: { id: string; name: string; since: number }[] };
  let pairing = $state<Pairing | null>(null);
  async function loadPairing() {
    const r = await fetch('/api/phones').catch(() => null);
    pairing = r?.ok ? await r.json() : null;
  }
  $effect(() => {
    if (!ui.settings || sec !== 'phones') return;
    loadPairing();
    const t = setInterval(loadPairing, 2000);
    return () => clearInterval(t);
  });
  async function forget(id: string) {
    await fetch('/api/phones', { method: 'POST', body: JSON.stringify({ forget: id }) }).catch(() => null);
    loadPairing();
  }
  const since = (t: number) => new Date(t * 1000).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
  const code = $derived(pairing ? qr(`${pairing.address}/?pair=${pairing.code}`) : null);
  const qrPath = $derived(code ? code.flatMap((row, y) => row.map((d, x) => (d ? `M${x + 4} ${y + 4}h1v1h-1Z` : ''))).join('') : '');
</script>

<svelte:window onkeydown={(e) => ui.settings && e.key === 'Escape' && close()} />

{#if ui.settings}
  <div class="sdim" role="presentation" onclick={close} transition:dim></div>
  <aside class="sset" aria-label="Settings" transition:drawer>
    <div class="shead">
      <nav class="snav">
        {#each shown as s}
          <button class:on={sec === s} onclick={() => setSec(s)}><Icon name={ICON[s]} />{NAME[s]}</button>
        {/each}
      </nav>
      <button class="sx" aria-label="Close" onclick={close}><Icon name="x" /></button>
    </div>

    {#key sec}<div class="sbody" in:dim>
      {#if sec === 'audio'}
        <h3>Output</h3>
        <div class="scards">
          {#if devErr}<p class="serr">{devErr}</p>{/if}
          {#each devs?.devices ?? [] as name}
            {@const on = name === (devs?.current || S()?.device)}
            <button class="scard" class:on onclick={() => pick(name)}>
              <Icon name="volume-2" />
              <b>{name}</b>
              {#if on && S()}<span class="sval">{S()!.sample_rate / 1000} kHz</span>{/if}
            </button>
          {/each}
        </div>
        <h3>Levels: each load and mix</h3>
        <div class="stwo">
          {#each [true, false] as on}
            <button class="swave" class:on={S()?.level_match === on} onclick={() => send({ type: 'level_match', on })}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                {#each [[30, 14, 9], on ? [30, 14, 9] : [22, 19, 15]] as hs, t}
                  {#each hs as h, j}<rect x={(t ? 128 : 22) + j * 30} y={36 - h} width="24" height={h} rx="2" fill={INK[t ? 7 : 5]} />{/each}
                {/each}
              </svg>{on ? 'Match levels' : 'As they are'}
            </button>
          {/each}
        </div>
      {:else if sec === 'ctrl'}
        {#if info?.controller}
          <div class="scard on static">
            <Icon name="disc-3" /><b>{info.controller}</b><span class="sdot"></span>
          </div>
          <svg class="rane" viewBox="0 0 440 230" aria-hidden="true">
            <rect x="1" y="1" width="438" height="228" rx="16" />
            {#each RANE as [id, d]}<path class:on={part === id} {d} role="presentation" onclick={() => (part = id)} />{/each}
          </svg>
          <div class="smap">
            {#each MAP as [id, what, does]}
              <button class:on={part === id} onclick={() => (part = id)}><b>{what}</b><span>{does}</span></button>
            {/each}
          </div>
        {/if}
        {#if !phoneView()}
          <h3>Keyboard</h3>
          <table class="kmap">
            <thead><tr><th></th><th>Deck A</th><th>Deck B</th></tr></thead>
            <tbody>
              {#each KEY_ROWS as [what, keys] (what)}
                <tr>
                  <td>{what}</td>
                  {#each ['a', 'b'] as const as d (d)}<td>{#each keys(d) as c (c)}<kbd>{keyName(c)}</kbd>{/each}</td>{/each}
                </tr>
              {/each}
            </tbody>
          </table>
          <small class="shint">Keys by where they sit, whatever the layout: deck A under the left hand, B under the right. <kbd>?</kbd> opens this page.</small>
        {/if}
      {:else if sec === 'lib'}
        <h3>Folder</h3>
        <div class="scards">
          {#each places as x}
            <button class="scard" class:on={x.on || switching === x.path} class:off={!x.here} disabled={!x.here} onclick={() => !x.on && switchTo({ path: x.path })}>
              <Icon name={x.path.startsWith('/Volumes/') ? 'hard-drive' : 'folder'} />
              <span class="sname"><b>{x.name}</b><small>{x.where}</small></span>
              <span class="sval">
                {#if switching === x.path}starting…{:else if !x.here}not connected{:else if x.on && L}{(SRC.folder?.tracks ?? L.total).toLocaleString()} tracks{#if L.missing} · {L.missing} missing{/if}{:else if x.tracks != null}{x.tracks.toLocaleString()} tracks{/if}
              </span>
            </button>
          {/each}
          <button class="scard add" onclick={() => switchTo({ choose: true })}>
            <Icon name="folder-plus" />
            <span class="sname"><b>{switching === '' ? 'starting…' : 'Other folder…'}</b></span>
          </button>
        </div>
        <h3>Servers</h3>
        <div class="scards">
          {#each SRC.servers as x (x.name)}
            <div class="scard static srv" class:off={!x.shown}>
              <Icon name={x.state === 'offline' || x.state === 'refused' ? 'cloud-off' : 'cloud'} />
              <span class="sname"><b>{x.name}</b><small>{x.url.replace(/^https:\/\//, '')}</small></span>
              <span class="sval" class:warn={x.state === 'refused' || x.state === 'offline'}>{srvState(x)}</span>
              <button class="seye" title={x.shown ? 'Hide its tracks' : 'Show its tracks'} onclick={() => showServer(x.name, !x.shown)}><Icon name={x.shown ? 'eye' : 'eye-off'} /></button>
            </div>
          {/each}
          {#if adding}
            <div class="scard static"><ServerForm onDone={() => (adding = false)} /></div>
          {:else}
            <button class="scard add" onclick={() => (adding = true)}><Icon name="plus" /><span class="sname"><b>Server…</b></span></button>
          {/if}
        </div>
        <h3>Import</h3>
        <div class="scards">
          <button class="scard" class:off={!serato.length} disabled={!serato.length || !!importing} onclick={() => runImport('serato')}>
            <Icon name="disc-3" />
            <span class="sname"><b>Serato DJ</b><small>{serato.length ? `${plural(seratoCrates, 'crate')} · hot cues, loops` : 'No Serato library on this computer'}</small></span>
            <span class="sval">{importing === 'serato' ? 'importing…' : serato.length ? 'Import' : ''}</span>
          </button>
          <label class="scard add" class:off={!!importing}>
            <Icon name="arrow-up-from-line" />
            <span class="sname"><b>{importing === 'rekordbox' ? 'importing…' : 'rekordbox.xml…'}</b><small>In rekordbox: File › Export Collection in xml format</small></span>
            <input type="file" accept=".xml,text/xml,application/xml" hidden disabled={!!importing} onchange={(e) => pickXml(e.currentTarget)} />
          </label>
          <button class="acard" class:on={grid} aria-pressed={grid} onclick={() => (grid = !grid)}>
            <b>Bar 1 from their beat grids</b><span class="sval">{grid ? 'on' : 'off'}</span>
          </button>
        </div>
        <small class="shint">Cues, loops and bar 1 only where seyir has none yet; crates of the same name take the tracks they lack.</small>
        {#if imported}<p class="simp">{imported}</p>{/if}
        <h3>Analysis{#if L?.scanning}<span class="spill">scanning</span>{/if}</h3>
        {#if C}
          <div class="scard static comp">
            <Icon name="cpu" />
            {#if C.tier === 'measuring'}
              <span class="sname"><b>Measuring this computer…</b></span>
            {:else}
              <span class="sname">
                <b>{compName}</b>
                {#if C.tier === 'live'}
                  <small>Stems, beats and sections as tracks load</small>
                {:else if C.tier === 'stems'}
                  <small>Stems and beats as tracks load · <span class="warn">sections and styles while nothing plays</span></small>
                {:else}
                  <small><span class="warn">Only while nothing plays</span>{compShort ? ` · ${compShort}` : ''}</small>
                {/if}
              </span>
              {#if C.tier !== 'offline'}<span class="sdot"></span>{/if}
            {/if}
          </div>
        {/if}
        <div class="acards">
          {#each done as [what, n, pass]}
            {@const k = L && L.total ? n / L.total : 0}
            {@const on = !L?.off?.[pass]}
            <button class="acard" class:on aria-pressed={on} onclick={() => send({ type: 'analysis', pass, on: !on })}>
              <b>{what}</b><span class="sval">{on ? '' : 'off · '}{k >= 1 ? '✓' : `${n.toLocaleString()} / ${L!.total.toLocaleString()}`}</span><i><u style:width="{k * 100}%" class:full={k >= 1}></u></i>
            </button>
          {/each}
        </div>
        {#if L?.bpm}
          <h3>BPM</h3>
          <div class="sbpm">
            <input type="number" inputmode="numeric" min="20" max="400" aria-label="Lowest BPM" value={L.bpm[0]} onchange={(e) => bpmRange(0, e.currentTarget)} />
            <span>–</span>
            <input type="number" inputmode="numeric" min="20" max="400" aria-label="Highest BPM" value={L.bpm[1]} onchange={(e) => bpmRange(1, e.currentTarget)} />
          </div>
        {/if}
      {:else if sec === 'fx'}
        <h3>FX rack</h3>
        <div class="stwo">
          {#each [true, false] as on}
            <button class="swave" class:on={ui.rack === on} onclick={() => setRack(on)}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                <rect x="10" y="4" width="220" height="9" rx="2" fill={INK[2]} />
                <rect x="10" y="15" width="220" height="9" rx="2" fill={INK[2]} />
                {#if on}{#each [0, 1, 2, 3, 4, 5] as j}<rect x={30 + j * 31} y="27" width="27" height="9" rx="2" fill={INK[j === 0 || j === 2 ? 5 : 0]} />{/each}<rect x="10" y="27" width="16" height="9" rx="2" fill={INK[6]} /><rect x="214" y="27" width="16" height="9" rx="2" fill={INK[0]} />{/if}
              </svg>{on ? 'Shown' : 'Hidden'}
            </button>
          {/each}
        </div>
        <h3>Stem presets</h3>
        <div class="stwo">
          {#each [true, false] as on}
            <button class="swave" class:on={S()?.stem_echo === on} onclick={() => send({ type: 'stem_echo', on })}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                <rect x="10" y="8" width="96" height="24" rx="3" fill={INK[1]} />
                {#if on}{#each [0.6, 0.36, 0.22, 0.13] as v, j}<rect x={112 + j * 30} y={20 - 12 * v} width="24" height={24 * v} rx="2" fill={INK[1]} />{/each}{/if}
              </svg>{on ? 'Echo out' : 'Cut'}
            </button>
          {/each}
        </div>
        {#if rk}
          <h3>Favourites<span class="spill">{favs} of {FX_KINDS.length}</span></h3>
          <div class="sfx">
            <span class="cl">Rack</span>
            <div class="spc">
              {#each rk.kinds as k, i (i)}<span class="sty sslot"><em>{i + 1}</em>{k}</span>{/each}
            </div>
            {#each FX_GROUPS as [name, g] (name)}
              <span class="cl">{name}</span>
              <div class="spc">
                {#each g as k (k)}
                  {@const on = isFav(rk, k)}
                  {@const j = rk.kinds.indexOf(k)}
                  <button class="sty sfav" class:on aria-pressed={on} onclick={() => send({ type: 'rack', fx: k, fav: !on })}
                    >{#if on}<i>★</i>{/if}{k}{#if j >= 0}<em>{j + 1}</em>{/if}</button
                  >
                {/each}
              </div>
            {/each}
          </div>
        {/if}
      {:else if sec === 'mix'}
        <TransitionEditor />
      {:else if sec === 'look'}
        <h3>Layout</h3>
        <div class="sthree">
          {#each LAYOUTS as l (l)}
            <button class="swave" class:on={ui.layout === l} onclick={() => setLayout(l)}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                {#each LAYS[l] as [x, y, w, h, c]}<rect {x} {y} width={w} height={h} rx="2" fill={INK[c]} />{/each}
              </svg>{LAYOUT_NAME[l]}
            </button>
          {/each}
        </div>
        {#if ui.layout === 'mixer'}<p class="snote">For playing without a controller: with the Rane, its own mixer and pitch faders are the ones to use.</p>{/if}
        <h3>Waveform</h3>
        <div class="stwo">
          <button class="swave" class:on={ui.wave === 'stems'} onclick={() => setWave('stems')}>
            <svg viewBox="0 0 240 40" aria-hidden="true">
              {#each ['vocals', 'other', 'bass', 'drums'] as n, k}<rect x="10" y={5 + k * 8} width={[220, 180, 150, 120][k]} height="6" rx="3" fill={COL[n as keyof typeof COL]} />{/each}
            </svg>Stems
          </button>
          <button class="swave" class:on={ui.wave === 'freq'} onclick={() => setWave('freq')}>
            <svg viewBox="0 0 240 40" aria-hidden="true">
              {#each [COL.low, COL.mid, COL.high] as c, k}<rect x="10" y={6 + k * 10} width={[220, 160, 110][k]} height="8" rx="4" fill={c} />{/each}
            </svg>Frequency
          </button>
        </div>
        <h3>Picks</h3>
        <div class="sthree">
          {#each LOOKS as l (l.id)}
            <button class="swave" class:on={ui.picks === l.id} onclick={() => setPicks(l.id)}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                {#each l.rects as [x, y, w, h, c]}<rect {x} {y} width={w} height={h} rx="3" fill={INK[c]} />{/each}
              </svg>{l.name}
            </button>
          {/each}
        </div>
        <h3>Phase meter</h3>
        <div class="sthree">
          {#each PHASES as l (l.id)}
            <button class="swave" class:on={ui.phase === l.id} onclick={() => setPhase(l.id)}>
              <svg viewBox="0 0 240 40" aria-hidden="true">
                {#each l.rects as [x, y, w, h, c]}<rect {x} {y} width={w} height={h} rx="1.5" fill={INK[c]} />{/each}
              </svg>{l.name}
            </button>
          {/each}
        </div>
      {:else if sec === 'phones'}
        {#if pairing}
          <div class="sphone">
            {#if code}
              <svg class="sqr" viewBox="0 0 {code.length + 8} {code.length + 8}" role="img" aria-label="Pairing code {pairing.code}">
                <rect width="100%" height="100%" fill="#fff" /><path d={qrPath} fill="#000" />
              </svg>
            {/if}
            <b class="spcode">{pairing.code.slice(0, 3)} {pairing.code.slice(3)}</b>
            <small>Scan it with the phone's camera, or open {(pairing.plain ?? pairing.address).replace(/^http:\/\//, '')} there and type the code.</small>
          </div>
          <h3>Paired</h3>
          <div class="scards">
            {#each pairing.phones as x (x.id)}
              <div class="scard static">
                <Icon name="smartphone" />
                <span class="sname"><b>{x.name}</b><small>since {since(x.since)}</small></span>
                <button class="sforget" onclick={() => forget(x.id)}>Forget</button>
              </div>
            {:else}
              <p class="snote">None yet: only this computer drives seyir.</p>
            {/each}
          </div>
        {:else if info?.address}
          <div class="sphone">
            <b>{info.address.replace(/^http:\/\//, '')}</b>
            <small>Phones are paired in Settings on seyir's own computer.</small>
          </div>
        {/if}
      {/if}
    </div>{/key}
    <div class="sfoot">
      <span class="vled" class:on={live.connected}></span>
      {S() ? `seyir ${S()!.version} · ${S()!.build}` : '…'}
      {#if live.desk}<button class="squit" class:sure onclick={quitPress}><Icon name="power" />{sure ? 'Quit seyir?' : 'Quit seyir'}</button>{/if}
    </div>
  </aside>
{/if}
