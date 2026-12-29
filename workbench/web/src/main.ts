// The Workbench page. It reads the one structure document its server holds and
// shows the root scope. This file is the only place that names the page's own
// window: everything below it is handed a host.
import './page.css'
import { projectScope, ROOT } from './core/scene'
import { readStructure } from './core/structure'
import { elkLayered } from './layout/elk'
import { sizeScene } from './layout/metrics'
import { mountDiagram } from './views/diagram'
import type { ViewHost } from './views/host'
import { textMeasure } from './views/measure'

const status = document.querySelector<HTMLElement>('#status')!
const host: ViewHost = { window, container: document.querySelector<HTMLElement>('#diagram')! }

async function open(): Promise<void> {
  const response = await fetch('structure.json')
  if (!response.ok) throw new Error(`The Workbench server answered ${response.status} for the structure document.`)
  const structure = readStructure(await response.json())
  const scene = projectScope(structure, ROOT)
  const drawing = await elkLayered()(sizeScene(scene, textMeasure(host)))
  const definition = structure.description.blocks[0]?.definition.qualname
  if (definition) document.title = `${definition} · Graphion Workbench`
  mountDiagram(host).update(drawing)
}

open().then(
  () => {
    status.hidden = true
  },
  (error: unknown) => {
    // Say what went wrong in the page. A blank tab would leave the reader guessing.
    status.setAttribute('role', 'alert')
    status.textContent = error instanceof Error ? error.message : String(error)
  },
)
