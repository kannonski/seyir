<script lang="ts">
  // On top: the name, tonight's gig, the master, the time, the link to seyir, the
  // layout (a press goes to the next), full screen and the settings.
  import { S, live, quit } from '../lib/live.svelte';
  import { pop } from '../lib/motion';
  import { cycleLayout, LAYOUT_NAME, LAYOUTS, setDig, ui, type Layout } from '../lib/ui.svelte';
  import { clockNow, gigTonight } from '../lib/tonight.svelte';
  import Master from './Master.svelte';
  import Phase from './Phase.svelte';
  import Rec from './Rec.svelte';
  import type { IconName } from '../lib/icons';
  import Icon from './Icon.svelte';

  const conn = $derived(live.connected ? (S() ? `live · v${S()!.version}` : 'live') : live.epoch ? 'reconnecting' : 'connecting');
  let full = $state(!!document.fullscreenElement);
  const canFull = document.fullscreenEnabled;
  const toggleFull = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {});

  const ICON: Record<Layout, IconName> = { lanes: 'rows-2', mixdig: 'panel-bottom', side: 'layout-panel-left', mixer: 'sliders-vertical' };
  const nextOne = $derived(LAYOUTS[(LAYOUTS.indexOf(ui.layout) + 1) % LAYOUTS.length]);
  const gig = $derived(gigTonight());
  const clock = $derived(clockNow());
  // The logo, on seyir's own computer: its menu quits seyir.
  let menu = $state<{ left: number; top: number } | null>(null);
  function openMenu(e: MouseEvent) {
    const r = (e.currentTarget as Element).getBoundingClientRect();
    menu = menu ? null : { left: r.left, top: r.bottom + 6 };
  }
</script>

<svelte:document onfullscreenchange={() => (full = !!document.fullscreenElement)} />
<svelte:window
  onpointerdown={(e) => menu && !(e.target as Element).closest('.cmenu, .vbrand') && (menu = null)}
  onkeydown={(e) => menu && e.key === 'Escape' && (menu = null)}
/>

<div class="vbar">
  {#if live.desk}
    <button class="vbrand" aria-haspopup="menu" aria-expanded={!!menu} onclick={openMenu}><img src="/icon.svg" alt="" />seyir</button>
  {:else}
    <span class="vbrand"><img src="/icon.svg" alt="" />seyir</span>
  {/if}
  {#if gig}<span class="tlc tgig"><b>{gig}</b></span>{/if}
  <span class="tgap"></span>
  <Phase />
  <span class="tgap"></span>
  {#if ui.layout === 'mixdig'}
    <span class="vseg" role="group" aria-label="Mix or dig">
      <button class:on={!ui.dig} aria-pressed={!ui.dig} onclick={() => setDig(false)}>Mix</button>
      <button class:on={ui.dig} aria-pressed={ui.dig} onclick={() => setDig(true)}>Dig</button>
    </span>
  {/if}
  <Master />
  <Rec />
  <span class="tclock">{clock}</span>
  <span class="vled" class:on={live.connected} title={conn}></span>
  <button class="vgear" aria-label="Layout: {LAYOUT_NAME[ui.layout]}, next {LAYOUT_NAME[nextOne]}" title="{LAYOUT_NAME[ui.layout]} → {LAYOUT_NAME[nextOne]}" onclick={cycleLayout}>
    <Icon name={ICON[ui.layout]} />
  </button>
  {#if canFull}
    <button class="vgear" class:on={full} aria-label="Full screen" onclick={toggleFull}>
      <Icon name={full ? 'minimize' : 'maximize'} />
    </button>
  {/if}
  <button class="vgear" class:on={ui.settings} aria-label="Settings" onclick={() => (ui.settings = !ui.settings)}>
    <Icon name="sliders-horizontal" />
  </button>
</div>

{#if menu}
  <div class="cmenu" role="menu" style:left="{menu.left}px" style:top="{menu.top}px" transition:pop>
    <button role="menuitem" onclick={() => ((menu = null), quit())}><Icon name="power" />Quit seyir</button>
  </div>
{/if}
