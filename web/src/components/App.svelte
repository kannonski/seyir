<script lang="ts">
  import { fold, rise } from '../lib/motion';
  import { DECKS } from '../lib/protocol';
  import { S, live } from '../lib/live.svelte';
  import { JY } from '../lib/journey.svelte';
  import { planUseful } from '../lib/plan.svelte';
  import { phoneView, setDesk, PHONE, setLibW, ui } from '../lib/ui.svelte';
  import ViewBar from './ViewBar.svelte';
  import Settings from './Settings.svelte';
  import TrackInfo from './TrackInfo.svelte';
  import Scratch from './Scratch.svelte';
  import Zoom from './Zoom.svelte';
  import Mix from './Mix.svelte';
  import Deck from './Deck.svelte';
  import Tree from './Tree.svelte';
  import LibList from './LibList.svelte';
  import Journey from './Journey.svelte';
  import Rack from './Rack.svelte';
  import Mixer from './Mixer.svelte';
  import PitchFader from './PitchFader.svelte';
  import Phone from './Phone.svelte';
  import Pair from './Pair.svelte';
  import Icon from './Icon.svelte';
  import { keyDown, keyUp, letGo } from '../lib/keys.svelte';

  const phone = $derived(phoneView());
  $effect(() => void document.body.classList.toggle('phone', phone));
  const L = $derived(ui.layout);
  const dig = $derived(L === 'mixdig' && ui.dig);
  const look = $derived(L === 'side' ? 'card' : dig ? 'strip' : 'lane');
  // Digging, a transition still shows while it runs.
  const plan = $derived(planUseful() && (!dig || S()?.plan?.state === 'running'));
  const rack = $derived(ui.rack && !dig);

  function grab(e: PointerEvent) {
    const el = e.currentTarget as HTMLElement, x0 = e.clientX, w0 = ui.libW;
    el.setPointerCapture(e.pointerId);
    const move = (m: PointerEvent) => setLibW(w0 + m.clientX - x0);
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', () => el.removeEventListener('pointermove', move), { once: true });
  }
</script>

{#snippet library()}
  <section class="panel lib" style="grid-area:lib">
    <Tree />
    {#if JY.on}<Journey />{:else}<LibList />{/if}
    {#if L === 'side' && ui.wide}<span class="libgrip" role="separator" aria-label="Library width" onpointerdown={grab}></span>{/if}
  </section>
{/snippet}

{#if live.stopped}
  <main class="pair">
    <img src="/icon.svg" width="72" height="72" alt="" />
    <h1>seyir has stopped</h1>
    <p>Open it again to play.</p>
  </main>
{:else if !live.paired}
  <Pair />
{:else if phone}
  <Phone />
{:else}
  {#if PHONE.narrow}<button class="ph-back" onclick={() => setDesk(false)}><Icon name="smartphone" />Conduct</button>{/if}
  <div class="board {L}" class:dig style:--libw="{ui.libW}px">
    {#if L === 'side'}
      {@render library()}
      <section class="panel waves" style="grid-area:w">
        <ViewBar />
        {#each DECKS as d}<Zoom {d} />{/each}
        {#if plan}<div transition:fold><Mix /></div>{/if}
      </section>
      {#each DECKS as d}<Deck {d} />{/each}
      {#if rack}{#if ui.scratch}<Scratch />{:else}<Rack />{/if}{/if}
    {:else if L === 'mixer'}
      <div class="vtop"><ViewBar /></div>
      <section class="panel waves">{#each DECKS as d}<Zoom {d} />{/each}</section>
      <div class="mxrow">
        {#each DECKS as d}<Deck {d} look="card" /><PitchFader {d} />{/each}
        <Mixer />
      </div>
      {#if rack}{#if ui.scratch}<Scratch />{:else}<Rack />{/if}{/if}
      {#if plan}<section class="panel planp" transition:fold><Mix /></section>{/if}
      {@render library()}
    {:else}
      <div class="vtop"><ViewBar /></div>
      {#each DECKS as d}<Deck {d} {look} />{/each}
      {#if rack}{#if ui.scratch}<Scratch />{:else}<Rack />{/if}{/if}
      {#if plan}<section class="panel planp" transition:fold><Mix /></section>{/if}
      {@render library()}
    {/if}
  </div>
{/if}
<svelte:window onkeydown={(e) => !phone && keyDown(e)} onkeyup={keyUp} onblur={letGo} />
<Settings />
<TrackInfo />
{#if ui.toast}<div id="toast" class:ok={ui.toastOk} transition:rise>{ui.toast}</div>{/if}
