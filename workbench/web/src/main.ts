// The page owns the address, the one structure document and the workspace. Views
// receive a host and plain data, so they need no access to this page's globals.
import './page.css'
import { inspect, type Inspection } from './core/inspection'
import { scopeHref, scopeLink, scopeTrail } from './core/navigation'
import { blockName, projectScope, ROOT } from './core/scene'
import { readStructure, StructureError } from './core/structure'
import { EMPTY_WORKSPACE, reduce, type Intent } from './core/workspace'
import { scopeDrawings, type Drawing } from './layout/drawing'
import { elkLayered } from './layout/elk'
import { sizeScene } from './layout/metrics'
import { singleClick } from './views/activation'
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
      label.addEventListener('click', singleClick())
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

function report(error: unknown) {
  // Keep the current breadcrumb focusable so Shift+Tab still reaches the way back.
  const current = crumbs.querySelector('button')
  current?.setAttribute('aria-disabled', 'true')
  current?.focus()
  views.hidden = true
  status.hidden = false
  status.setAttribute('role', 'alert')
  status.textContent = error instanceof Error ? error.message : String(error)
}

async function open(): Promise<void> {
  const response = await fetch('structure.json')
  if (!response.ok) throw new Error(`The Workbench server answered ${response.status} for the structure document.`)
  const structure = readStructure(await response.json())
  const definition = structure.description.blocks[0]?.definition.qualname
  if (definition) document.title = `${definition} · Graphion Workbench`
  nav.querySelector('#model')!.textContent = definition ?? ROOT

  // Views ask and the reducer answers. Nothing else writes the workspace.
  let workspace = EMPTY_WORKSPACE
  let facts: Inspection | null = null
  /** The scope on screen, once one has been drawn. */
  let shown: string | undefined
  function send(intent: Intent) {
    // No selection or clear can be shown during an error, including a global Escape.
    if (views.hidden) return
    const next = reduce(structure, workspace, intent)
    if (next === workspace) return
    try {
      // Read the facts before anything changes, so that a record nobody can read
      // leaves the workspace and every view as they were.
      facts = next.selection && inspect(structure, next.selection)
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error)
      report(new StructureError(`The description's record of the selected item cannot be read. ${reason}`))
      return
    }
    // Clearing hides the inspector on narrow screens. Move focus before its
    // controls disappear, and leave a reader working in the diagram alone.
    if (!next.selection && panel.container.contains(document.activeElement)) {
      crumbs.querySelector('button')?.focus()
    }
    workspace = next
    showSelection()
  }
  const diagram = mountDiagram(host, { linkTo: scopeLink, send })
  const inspector = mountInspector(panel, { linkTo: scopeLink, send })
  // The selection belongs to the snapshot, not to a scope. It goes to the views
  // beside the drawing, and navigation leaves it alone.
  function showSelection() {
    diagram.select(workspace.selection)
    // A composite that is already on screen has no further way in.
    inspector.update(facts && facts.composite === shown ? { ...facts, composite: null } : facts)
    panel.container.classList.toggle('empty', !facts)
  }
  showSelection()
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') send({ type: 'clear' })
  })

  const measure = textMeasure(host)
  const layout = elkLayered()
  const requestDrawing = scopeDrawings((scope) => layout(sizeScene(projectScope(structure, scope), measure)))

  async function navigate() {
    let trail = scopeTrail(structure, window.location.hash)
    if (!trail) {
      window.history.replaceState(null, '', scopeHref(ROOT))
      trail = [ROOT]
    }
    const scope = trail.at(-1)!
    let drawing: Drawing | undefined
    try {
      drawing = await requestDrawing(scope)
    } catch (error) {
      breadcrumbs(trail, send)
      report(error)
      return
    }
    if (!drawing) return
    status.hidden = true
    views.hidden = false
    breadcrumbs(trail, send)
    diagram.update(drawing)
    shown = scope
    showSelection()
  }

  // A later scope that cannot open says why in the page, as the first one does.
  window.addEventListener('hashchange', () => void navigate().catch(report))
  window.addEventListener('resize', revealScope)
  await navigate()
}

open().catch(report)
