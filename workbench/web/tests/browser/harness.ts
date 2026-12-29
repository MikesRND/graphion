// The parent page of the browser checks. It does the core's part: it reads a
// structure document, lays it out and hands plain data to a diagram view. The view
// lives in a frame, so its window and document are not this page's.
import { projectScope } from '../../src/core/scene'
import { readStructure } from '../../src/core/structure'
import type { Drawing } from '../../src/layout/drawing'
import { elkLayered } from '../../src/layout/elk'
import { sizeScene } from '../../src/layout/metrics'
import type { MountView, View } from '../../src/views/host'
import { textMeasure } from '../../src/views/measure'

declare global {
  interface Window {
    workbenchViews?: { mountDiagram: MountView<Drawing> }
    harness: typeof harness
  }
}

let frame: HTMLIFrameElement | undefined
let view: View<Drawing> | undefined
let drawing: Drawing | undefined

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
  view = hostWindow.workbenchViews!.mountDiagram({ window: hostWindow, container })
  view.update(data)
  frame = next
}

const harness = {
  /** Show one scope of a structure document in a new frame. */
  async open(structure: unknown, scope?: string): Promise<void> {
    const scene = projectScope(readStructure(structure), scope)
    drawing = await elkLayered()(sizeScene(scene, textMeasure({ window, container: document.body })))
    await build(structuredClone(drawing))
  },
  /** Give the view a drawing of another scope, in the frame it already has. */
  async update(structure: unknown, scope: string): Promise<void> {
    const scene = projectScope(readStructure(structure), scope)
    drawing = await elkLayered()(sizeScene(scene, textMeasure({ window, container: document.body })))
    view!.update(structuredClone(drawing))
  },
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
