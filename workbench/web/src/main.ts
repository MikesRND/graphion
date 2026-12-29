// The page owns the address and the one structure document. Views receive a host
// and a drawing, so they need no access to this page's globals.
import './page.css'
import { scopeHref, scopeLink, scopeTrail } from './core/navigation'
import { blockName, projectScope, ROOT } from './core/scene'
import { readStructure } from './core/structure'
import type { Drawing } from './layout/drawing'
import { elkLayered } from './layout/elk'
import { sizeScene } from './layout/metrics'
import { mountDiagram } from './views/diagram'
import type { ViewHost } from './views/host'
import { textMeasure } from './views/measure'

const status = document.querySelector<HTMLElement>('#status')!
const host: ViewHost = { window, container: document.querySelector<HTMLElement>('#diagram')! }
const nav = document.querySelector('nav')!
const crumbs = nav.querySelector('ol')!

function revealScope() {
  crumbs.scrollLeft = crumbs.scrollWidth
}

function breadcrumbs(trail: string[]) {
  const current = document.createElement('span')
  current.setAttribute('aria-current', 'page')
  current.tabIndex = -1
  const items = trail.map((path, index) => {
    const item = document.createElement('li')
    const label = index === trail.length - 1 ? current : document.createElement('a')
    if (label instanceof HTMLAnchorElement) label.href = scopeHref(path)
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
  host.container.hidden = true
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

  const diagram = mountDiagram(host, scopeLink)
  const measure = textMeasure(host)
  const layout = elkLayered()
  const drawings = new Map<string, Drawing>()
  let request = 0

  async function navigate() {
    const ticket = ++request
    let trail = scopeTrail(structure, window.location.hash)
    if (!trail) {
      window.history.replaceState(null, '', scopeHref(ROOT))
      trail = [ROOT]
    }
    const scope = trail.at(-1)!
    let drawing = drawings.get(scope)
    try {
      if (!drawing) {
        drawing = await layout(sizeScene(projectScope(structure, scope), measure))
        drawings.set(scope, drawing)
      }
    } catch (error) {
      if (ticket !== request) return
      breadcrumbs(trail)
      report(error)
      return
    }
    // Back or another link may have overtaken an unfinished layout.
    if (ticket !== request) return
    status.hidden = true
    host.container.hidden = false
    breadcrumbs(trail)
    diagram.update(drawing)
  }

  // A later scope that cannot open says why in the page, as the first one does.
  window.addEventListener('hashchange', () => void navigate().catch(report))
  window.addEventListener('resize', revealScope)
  await navigate()
}

open().catch(report)
