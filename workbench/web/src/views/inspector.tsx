// The inspector view. It draws the facts of the selected item as it is given them
// and sends what the reader asks for. It reads no structure and decides nothing.
import { Fragment, useLayoutEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import './inspector.css'
import type { Fact, Inspection } from '../core/inspection'
import { displayName } from '../core/scene'
import type { TraceChain, TracePort } from '../core/trace'
import { sameItem, type Intent, type Selection } from '../core/workspace'
import { scopeClick, singleClick } from './activation'
import type { View, ViewHost } from './host'

export interface InspectorOptions {
  /** Receive what the reader asks for as plain data. */
  send: (intent: Intent) => void
  /** Ask the host to show an upstream connection without changing the selection. */
  revealHop?: (id: string) => void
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

// The tooltip names the destination. The button's accessible name also
// includes the visible label so ports with the same shape remain distinct.
function action(item: Selection): string {
  if (item.kind === 'block') return `Inspect ${displayName(item.path)}`
  return item.kind === 'port' ? `Inspect port ${displayName(item.path)}.${item.port}` : 'Inspect this connection'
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
            aria-label={`${fact.label} ${fact.value}`}
            onClick={singleClick(() => send({ type: 'select', item: select }))}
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

function TracePoint({ point, terminal }: { point: TracePort; terminal: string | undefined }) {
  const { path, port, rows } = point
  return (
    <>
      <span>{breakable(displayName(path) + '.' + port)}{terminal && <small>{terminal}</small>}</span>
      <span className="wb-trace-rows">{rows ? `[${rows[0]}:${rows[1]}]` : 'all'}</span>
    </>
  )
}

function Upstream({ chains, reveal }: { chains: TraceChain[]; reveal: InspectorOptions['revealHop'] }) {
  return (
    <section className="wb-trace" aria-label="Upstream trace">
      <h3>Upstream trace</h3>
      {chains.map(({ start, hops, terminal }, index) => (
        <ol key={index}>
          <li>
            <div className="wb-trace-point">
              <TracePoint point={start} terminal={hops.length === 0 ? terminal : undefined} />
            </div>
          </li>
          {hops.map(({ id, source }, i) => (
            <li key={id}>
              <button
                className="wb-trace-point"
                type="button"
                data-hop={id}
                disabled={!reveal}
                title="Reveal connection in diagram"
                onClick={singleClick(() => reveal?.(id))}
              >
                <span className="wb-inspector-said">Reveal </span>
                <TracePoint point={source} terminal={i === hops.length - 1 ? terminal : undefined} />
              </button>
            </li>
          ))}
        </ol>
      ))}
    </section>
  )
}

interface InspectorProps extends InspectorOptions {
  host: ViewHost
  inspection: Inspection | null
  focusTitle: boolean
}

function Inspector({ host, inspection, focusTitle, send, linkTo, revealHop }: InspectorProps) {
  const title = useRef<HTMLHeadingElement>(null)
  const previous = useRef<Selection | null>(null)
  useLayoutEffect(() => {
    const item = inspection?.selection ?? null
    // A scope change may update the Open link without changing the selection.
    if (item && !sameItem(item, previous.current)) {
      host.container.scrollTop = 0
      if (focusTitle) title.current?.focus({ preventScroll: true })
    }
    previous.current = item
  }, [host, inspection, focusTitle])

  const href = inspection?.composite && linkTo?.(inspection.composite)
  return (
    <div className="wb-inspector" data-kind={inspection?.selection.kind}>
      {/* Here before any selection, so that the first one is announced like the rest. */}
      <p className="wb-inspector-said" aria-live="polite">
        {inspection && `${inspection.title}, ${inspection.subtitle}`}
      </p>
      {inspection ? (
        <>
          <header>
            <div>
              <h2 tabIndex={-1} ref={title}>
                {inspection.title}
              </h2>
              <p>{inspection.subtitle}</p>
            </div>
            <button
              type="button"
              className="wb-inspector-close"
              title="Clear the selection"
              aria-label="Clear the selection"
              onClick={singleClick(() => send({ type: 'clear' }))}
            >
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="m4 4 8 8m0-8-8 8" fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
            </button>
          </header>
          {href && inspection.composite && (
            <a
              className="wb-inspector-open"
              href={href}
              aria-label={`Open ${inspection.title}`}
              onClick={scopeClick(send, { type: 'enter', path: inspection.composite })}
            >
              Open
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                <path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.8" />
              </svg>
            </a>
          )}
          {inspection.composite && inspection.expanded !== undefined && (
            <button
              type="button"
              className="wb-inspector-toggle"
              aria-expanded={inspection.expanded}
              aria-label={`${inspection.expanded ? 'Collapse' : 'Expand'} ${inspection.title}`}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && event.repeat) event.preventDefault()
              }}
              onClick={singleClick(() =>
                send({ type: inspection.expanded ? 'collapse' : 'expand', path: inspection.composite! }),
              )}
            >
              {inspection.expanded ? 'Collapse' : 'Expand'}
            </button>
          )}
          {inspection.groups.map((group, position) => (
            <Fragment key={group.title}>
              <section className="wb-facts" aria-label={group.title}>
                <h3>{group.title}</h3>
                <dl>
                  {group.facts.map((fact, index) => (
                    // The rows of a selected item have a fixed order.
                    <FactRow key={index} fact={fact} send={send} />
                  ))}
                </dl>
              </section>
              {/* Keep the trace beside the item's own facts, ahead of a long list of readers. */}
              {position === 0 && inspection.trace && inspection.trace.length > 0 && (
                <Upstream chains={inspection.trace} reveal={revealHop} />
              )}
            </Fragment>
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
    update(inspection) {
      // Sample focus when the page accepts an update, before React replaces the rows.
      // A rejected request must leave no pending focus change for the next selection.
      const focusTitle = host.container.contains(host.window.document.activeElement)
      root.render(<Inspector host={host} inspection={inspection} focusTitle={focusTitle} {...options} />)
    },
    destroy: () => root.unmount(),
  }
}
