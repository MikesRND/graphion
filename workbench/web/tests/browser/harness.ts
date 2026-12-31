// The parent page of the browser checks. It does the core's part: it reads a
// structure document, lays it out, hands plain data to a diagram view and answers
// what the view asks for. The view lives in a frame, so its window and document are
// not this page's, and every message between the two crosses as a copy.
import { projectScope } from '../../src/core/scene'
import { readStructure, type StructureDocument } from '../../src/core/structure'
import { trace } from '../../src/core/trace'
import { EMPTY_WORKSPACE, reduce, visibleAncestor, type Intent, type Selection, type Workspace } from '../../src/core/workspace'
import type { Drawing } from '../../src/layout/drawing'
import { elkLayered } from '../../src/layout/elk'
import { sizeScene } from '../../src/layout/metrics'
import type { DiagramView, mountDiagram } from '../../src/views/diagram'
import { textMeasure } from '../../src/views/measure'

declare global {
  interface Window {
    workbenchViews?: { mountDiagram: typeof mountDiagram }
    harness: typeof harness
  }
}

let frame: HTMLIFrameElement | undefined
let selectable = true
let view: DiagramView | undefined
let drawing: Drawing | undefined
let model: StructureDocument | undefined
let workspace: Workspace = EMPTY_WORKSPACE
/** Every intent the view sent, as it arrived. */
const intents: unknown[] = []

// An intent is copied on its way in and the selection on its way out, as they
// would be between two windows.
function send(intent: Intent): void {
  const arrived = JSON.parse(JSON.stringify(intent)) as Intent
  intents.push(arrived)
  workspace = reduce(model!, workspace, arrived)
  showSelection()
}

function showSelection() {
  const chains = trace(model!, workspace.selection)
  view!.select(structuredClone(workspace.selection), visibleAncestor(model!, workspace), structuredClone(chains))
}

async function build(data: Drawing): Promise<void> {
  const next = document.createElement('iframe')
  next.title = 'Diagram host'
  next.src = './frame.html'
  await new Promise((loaded) => {
    next.addEventListener('load', loaded, { once: true })
    document.body.append(next)
  })
  const hostWindow = next.contentWindow as Window & typeof globalThis
  const container = hostWindow.document.querySelector<HTMLElement>('#host')!
  view = hostWindow.workbenchViews!.mountDiagram({ window: hostWindow, container }, selectable ? { send } : {})
  view.update(data)
  showSelection()
  frame = next
}

const harness = {
  /**
   * Show one scope of a structure document in a new frame. Pass `inert` for a
   * diagram that is given no way to send, which only shows its drawing.
   */
  async open(structure: unknown, scope?: string, mode?: 'inert'): Promise<void> {
    model = readStructure(structure)
    workspace = EMPTY_WORKSPACE
    selectable = mode !== 'inert'
    if (scope) workspace = reduce(model, workspace, { type: 'enter', path: scope })
    const scene = projectScope(model, workspace.scope)
    drawing = await elkLayered()(sizeScene(scene, textMeasure({ window, container: document.body })))
    await build(structuredClone(drawing))
  },
  /** Give the view a drawing of another scope, in the frame it already has. */
  async update(structure: unknown, scope: string): Promise<void> {
    model = readStructure(structure)
    workspace = reduce(model, workspace, { type: 'enter', path: scope })
    const scene = projectScope(model, workspace.scope)
    drawing = await elkLayered()(sizeScene(scene, textMeasure({ window, container: document.body })))
    view!.update(structuredClone(drawing))
    showSelection()
  },
  /** Ask the reducer for a selection, as another view of the same workspace would. */
  select(item: Selection | null): void {
    send(item ? { type: 'select', item } : { type: 'clear' })
  },
  selection: (): Selection | null => workspace.selection,
  intents: (): unknown[] => intents,
  /**
   * Move the view the only way a view moves: destroy it, then build it again in a
   * new frame from a JSON copy. Returns how many elements the old view left behind.
   */
  async rebuild(): Promise<number> {
    const old = frame!
    view!.destroy()
    const left = old.contentDocument!.querySelector('#host')!.childElementCount
    old.remove()
    await build(JSON.parse(JSON.stringify(drawing)) as Drawing)
    return left
  },
  resize(width: number, height: number): void {
    frame!.style.width = `${width}px`
    frame!.style.height = `${height}px`
  },
}

window.harness = harness
