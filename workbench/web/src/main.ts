// The page owns the address, the one structure document and the workspace. Views
// receive a host and plain data, so they need no access to this page's globals.
import './page.css'
import { inspect, type Inspection } from './core/inspection'
import { scopeHref, scopeLink, scopePath, scopeTrail } from './core/navigation'
import { blockName, projectScope, ROOT } from './core/scene'
import { readStructure, StructureError } from './core/structure'
import { trace } from './core/trace'
import { drawnBlock, EMPTY_WORKSPACE, reduce, visibleAncestor, type Intent, type Workspace } from './core/workspace'
import { scopeDrawings, type Drawing } from './layout/drawing'
import { elkLayered } from './layout/elk'
import { sizeScene } from './layout/metrics'
import { scopeClick, singleClick } from './views/activation'
import { mountDiagram } from './views/diagram'
import type { ViewHost } from './views/host'
import { mountInspector } from './views/inspector'
import { textMeasure } from './views/measure'

const status = document.querySelector<HTMLElement>('#status')!
const views = document.querySelector<HTMLElement>('#workspace')!
const host: ViewHost = { window, container: document.querySelector<HTMLElement>('#diagram')! }
const panel: ViewHost = { window, container: document.querySelector<HTMLElement>('#inspector')! }
const nav = document.querySelector('nav')!
const crumbs = nav.querySelector('ol')!

function revealScope() {
  crumbs.scrollLeft = crumbs.scrollWidth
}

function breadcrumbs(trail: string[], send: (intent: Intent) => void) {
  const scope = trail.at(-1)!
  const current = document.createElement('button')
  current.type = 'button'
  current.setAttribute('aria-current', 'page')
  current.setAttribute('aria-label', `Inspect ${blockName(scope)}`)
  // Navigation and Clear move focus here while Enter may still be held.
  current.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && event.repeat) event.preventDefault()
  })
  current.addEventListener(
    'click',
    singleClick(() => send({ type: 'select', item: { kind: 'block', path: scope } })),
  )
  const items = trail.map((path, index) => {
    const item = document.createElement('li')
    const label = index === trail.length - 1 ? current : document.createElement('a')
    if (label instanceof HTMLAnchorElement) {
      label.href = scopeHref(path)
      label.addEventListener('click', scopeClick(send, { type: 'up', path }))
    }
    label.textContent = blockName(path)
    item.append(label)
    return item
  })
  crumbs.replaceChildren(...items)
  // The link that had focus has gone. Tab continues into the new diagram.
  if (!nav.hidden) current.focus({ preventScroll: true })
  nav.hidden = false
  revealScope()
}

function report(error: unknown, recover?: () => void) {
  // Keep the current breadcrumb focusable so Shift+Tab still reaches the way back.
  const current = crumbs.querySelector('button')
  current?.setAttribute('aria-disabled', 'true')
  current?.focus()
  views.hidden = true
  status.hidden = false
  status.setAttribute('role', 'alert')
  status.textContent = error instanceof Error ? error.message : String(error)
  if (recover) {
    const back = document.createElement('button')
    back.type = 'button'
    back.textContent = 'Back to diagram'
    back.addEventListener('click', singleClick(recover))
    status.append(back)
  }
}

async function open(): Promise<void> {
  const response = await fetch('structure.json')
  if (!response.ok) throw new Error(`The Workbench server answered ${response.status} for the structure document.`)
  const structure = readStructure(await response.json())
  const definition = structure.description.blocks[0]?.definition.qualname ?? ROOT
  nav.querySelector('#model')!.textContent = definition

  // Views ask and the reducer answers. Nothing else writes the workspace.
  let workspace = EMPTY_WORKSPACE
  let drawnScope: string | undefined
  // Combine successive disclosures while layout runs. The last good drawing
  // and its workspace stay usable even if the new contents cannot be drawn.
  let pendingExpansion: Workspace | undefined
  let facts: Inspection | null = null
  function restoreDiagram() {
    status.hidden = true
    views.hidden = false
    const current = crumbs.querySelector('button')!
    current.removeAttribute('aria-disabled')
    current.focus()
  }
  function navigate(next: Workspace, reveal?: string) {
    // Back, Forward and pasted links already have an entry and use readAddress.
    window.history.pushState(null, '', scopeHref(next.scope))
    workspace = next
    void drawScope(undefined, reveal).catch(report)
  }
  function revealHop(id: string) {
    // Trust only hops of the current selection, never a path from the view.
    const hop = facts?.trace?.flatMap((chain) => chain.hops).find((candidate) => candidate.id === id)
    if (!hop || views.hidden || drawnScope !== workspace.scope) return
    if (diagram.reveal(id)) return
    // A name with ill-formed Unicode cannot be entered. Open its nearest
    // addressable ancestor and expose the remaining levels in place.
    const trail = scopeTrail(hop.owner)
    const parent = trail.findLastIndex((path) => scopeLink(path) !== null)
    let next = reduce(structure, workspace, { type: 'enter', path: trail[parent]! })
    const expand = trail.slice(parent + 1)
    for (const path of expand) next = reduce(structure, next, { type: 'expand', path })
    if (next.scope !== workspace.scope) navigate(next, id)
    else if (next !== workspace) {
      pendingExpansion = next
      void drawScope(expand[0], id).catch(report)
    }
  }
  function send(intent: Intent) {
    const toggle = intent.type === 'expand' || intent.type === 'collapse'
    // A button in the outgoing scope cannot anchor a new one.
    if (toggle && drawnScope !== workspace.scope) return
    const base = toggle && pendingExpansion ? pendingExpansion : workspace
    const next = reduce(structure, base, intent)
    if (next === base) return
    if (next.scope !== workspace.scope) {
      navigate(next)
      return
    }
    // Selection and Clear are unavailable while an error replaces the views.
    if (views.hidden) return
    if (toggle) {
      pendingExpansion = next
      void drawScope(intent.path).catch(report)
      return
    }
    try {
      // Read the facts before anything changes, so that a record nobody can read
      // leaves the workspace and every view as they were.
      const item = next.selection && inspect(structure, next.selection)
      facts = item && { ...item, trace: trace(structure, item.selection) }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error)
      // An unreadable item leaves a working drawing and the last good facts.
      // At the root there is no ancestor link to get back to them.
      report(new StructureError(`The description's record of the selected item cannot be read. ${reason}`), restoreDiagram)
      return
    }
    // Clearing hides the inspector on narrow screens. Move focus before its
    // controls disappear, and leave a reader working in the diagram alone.
    if (!next.selection && panel.container.contains(document.activeElement)) {
      crumbs.querySelector('button')?.focus()
    }
    workspace = next
    if (pendingExpansion) pendingExpansion = reduce(structure, pendingExpansion, intent)
    showSelection()
  }
  const diagram = mountDiagram(host, { linkTo: scopeLink, send })
  const inspector = mountInspector(panel, { linkTo: scopeLink, send, revealHop })
  // The selection belongs to the snapshot, not to a scope. It goes to the views
  // beside the drawing, and navigation leaves it alone.
  function showSelection() {
    diagram.select(workspace.selection, visibleAncestor(structure, workspace), facts?.trace)
    const { scope, expanded } = workspace
    const path = facts?.composite
    if (facts && path === scope) inspector.update({ ...facts, composite: null })
    else if (facts && path && drawnBlock(scope, expanded, path))
      inspector.update({ ...facts, expanded: expanded.includes(path) })
    else inspector.update(facts)
    panel.container.classList.toggle('empty', !facts)
  }
  showSelection()
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') send({ type: 'clear' })
  })

  const measure = textMeasure(host)
  const layout = elkLayered()
  const requestDrawing = scopeDrawings((scope, expanded) =>
    layout(sizeScene(projectScope(structure, scope, expanded), measure)),
  )

  function readAddress() {
    const path = scopePath(window.location.hash)
    const next = path === null ? null : reduce(structure, workspace, { type: 'enter', path })
    if (!next || next.scope !== path) {
      workspace = reduce(structure, workspace, { type: 'enter', path: ROOT })
      window.history.replaceState(null, '', scopeHref(ROOT))
    } else {
      workspace = next
    }
    return drawScope()
  }

  async function drawScope(anchor?: string, reveal?: string) {
    if (!anchor) pendingExpansion = undefined
    const selection = workspace.selection
    const trail = scopeTrail(workspace.scope)
    document.title = `${trail.map(blockName).join(' / ')} · ${definition} · Graphion Workbench`
    let drawing: Drawing | undefined
    try {
      drawing = await requestDrawing(workspace.scope, (pendingExpansion ?? workspace).expanded)
    } catch (error) {
      pendingExpansion = undefined
      if (anchor) {
        report(error, restoreDiagram)
        return
      }
      breadcrumbs(trail, send)
      report(error)
      return
    }
    if (!drawing) return
    drawnScope = drawing.scope
    status.hidden = true
    views.hidden = false
    if (!anchor) breadcrumbs(trail, send)
    if (pendingExpansion) {
      workspace = pendingExpansion
      pendingExpansion = undefined
    }
    diagram.update(drawing, anchor)
    showSelection()
    if (reveal && selection === workspace.selection) diagram.reveal(reveal)
  }

  // A later scope that cannot open says why in the page, as the first one does.
  window.addEventListener('hashchange', () => void readAddress().catch(report))
  window.addEventListener('resize', revealScope)
  await readAddress()
}

open().catch(report)
