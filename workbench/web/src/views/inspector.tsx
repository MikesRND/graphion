// The inspector view. It draws the facts of the selected item as it is given them
// and sends what the reader asks for. It reads no structure and decides nothing.
import { useRef } from 'react'
import { createRoot } from 'react-dom/client'
import './inspector.css'
import type { Fact, Inspection } from '../core/inspection'
import type { Intent, Selection } from '../core/workspace'
import type { View, ViewHost } from './host'

export interface InspectorOptions {
  /** Receive what the reader asks for as plain data. */
  send: (intent: Intent) => void
  /**
   * Supply a link builder when the host navigates scopes. A selected composite then
   * offers the same link as its enter control in the diagram, at a size no zoom changes.
   */
  linkTo?: (scope: string) => string | null
}

// A path or a module name is one long word. Let it break after a separator before
// it has to break in the middle of a name.
function breakable(text: string) {
  return text.split(/(?<=[./])/).flatMap((part, index) => (index ? [<wbr key={index} />, part] : [part]))
}

// The button's name is the fact it shows. This says what pressing it does.
function action(item: Selection): string {
  if (item.kind === 'block') return `Inspect ${item.path}`
  return item.kind === 'port' ? `Inspect port ${item.path}.${item.port}` : 'Inspect this connection'
}

function FactRow({ fact, send }: { fact: Fact; send: InspectorOptions['send'] }) {
  const { select } = fact
  return (
    <div className="wb-fact">
      <dt>{fact.label}</dt>
      <dd>
        {select ? (
          <button
            type="button"
            className="wb-fact-value"
            title={action(select)}
            onClick={() => send({ type: 'select', item: select })}
          >
            {breakable(fact.value)}
          </button>
        ) : (
          <span className="wb-fact-value">{breakable(fact.value)}</span>
        )}
        {fact.note && <small>{fact.note}</small>}
      </dd>
    </div>
  )
}

interface InspectorProps extends InspectorOptions {
  host: ViewHost
  inspection: Inspection | null
}

function Inspector({ host, inspection, send, linkTo }: InspectorProps) {
  const panel = useRef<HTMLDivElement>(null)
  // What the reader asks for from here replaces these rows, and often the pressed
  // button with them. Focus would then fall back to the top of the page. Put it on
  // the new title instead, or on the inspector itself once nothing is selected.
  const ask = (intent: Intent) => {
    const within = panel.current?.contains(panel.current.ownerDocument.activeElement)
    send(intent)
    if (!within) return
    host.window.requestAnimationFrame(() => {
      const current = panel.current
      if (!current || current.contains(current.ownerDocument.activeElement)) return
      ;(current.querySelector('h2') ?? current).focus()
    })
  }
  const href = inspection?.composite && linkTo?.(inspection.composite)
  return (
    <div className="wb-inspector" data-kind={inspection?.selection.kind} tabIndex={-1} ref={panel}>
      {/* Here before any selection, so that the first one is announced like the rest. */}
      <p className="wb-inspector-said" aria-live="polite">
        {inspection && `${inspection.title}, ${inspection.subtitle}`}
      </p>
      {inspection ? (
        <>
          <header>
            <div>
              <h2 tabIndex={-1}>{inspection.title}</h2>
              <p>{inspection.subtitle}</p>
            </div>
            <button
              type="button"
              className="wb-inspector-close"
              title="Clear the selection"
              aria-label="Clear the selection"
              onClick={() => ask({ type: 'clear' })}
            >
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="m4 4 8 8m0-8-8 8" fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
            </button>
          </header>
          {href && (
            <a className="wb-inspector-open" href={href} aria-label={`Open ${inspection.title}`}>
              Open
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
            </a>
          )}
          {inspection.groups.map((group) => (
            <section key={group.title} aria-label={group.title}>
              <h3>{group.title}</h3>
              <dl>
                {group.facts.map((fact, index) => (
                  // Two connections of one port can share a label and a value. Their order is fixed.
                  <FactRow key={index} fact={fact} send={ask} />
                ))}
              </dl>
            </section>
          ))}
        </>
      ) : (
        <p className="wb-inspector-empty">Select a block, a port or a wire to see its facts.</p>
      )}
    </div>
  )
}

/** Draw the facts of one selected item, or a hint when nothing is selected. */
export function mountInspector(host: ViewHost, options: InspectorOptions): View<Inspection | null> {
  const root = createRoot(host.container)
  return {
    update: (inspection) => root.render(<Inspector host={host} inspection={inspection} {...options} />),
    destroy: () => root.unmount(),
  }
}
