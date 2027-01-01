// The diagram view. It draws a finished drawing with React Flow and lets the reader
// follow links, pan, zoom and fit, and ask for a block, a port or a wire to be selected.
// Nothing in it can move a block or change a connection.
import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FocusEvent,
} from 'react'
import { createRoot } from 'react-dom/client'
import {
  ControlButton,
  ConnectionMode,
  Controls,
  EdgeLabelRenderer,
  getViewportForBounds,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
  useReactFlow,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import './diagram.css'
import { displayName } from '../core/scene'
import type { TraceChain } from '../core/trace'
import { sameItem, type Intent, type Selection } from '../core/workspace'
import type { Drawing, DrawnNode, DrawnWire, GraphPort } from '../layout/drawing'
import { BLOCK, FONTS, LABEL } from '../layout/metrics'
import { panToShow, panToWire, showsNode, type Viewport } from '../layout/viewport'
import { scopeClick, singleClick } from './activation'
import type { View, ViewHost } from './host'
import { wirePath } from './path'

interface Navigation {
  linkTo: (scope: string) => string | null
  viewports: Map<string, Viewport>
}

/** What the reader may ask for and what the workspace has answered, for every node and wire. */
interface Interaction {
  scope: string
  selection: Selection | null
  ancestor: string | null
  traced: ReadonlySet<string>
  /** Absent in a diagram that only shows a drawing. Nothing in it can then be selected. */
  send: ((intent: Intent) => void) | undefined
}

const InteractionContext = createContext<Interaction>({
  scope: '', selection: null, ancestor: null, traced: new Set(), send: undefined,
})

// Port names can contain punctuation. A pair stays distinct from a wire id.
const portKey = (path: string, port: string) => JSON.stringify([path, port])

function traceMarks(chains: TraceChain[]): Set<string> {
  const marked = new Set<string>()
  for (const { start, hops } of chains) {
    marked.add(portKey(start.path, start.port))
    for (const { id, source } of hops) {
      marked.add(id)
      marked.add(portKey(source.path, source.port))
    }
  }
  return marked
}

type DiagramNode = Node<{ node: DrawnNode; name: string; href: string | null }, 'node'>
type DiagramWire = Edge<{ wire: DrawnWire }, 'wire'>

// Reserve 48 px for the 32 px controls and their 15 px inset on the left, and
// 20 px for the attribution below.
function frame(container: Element) {
  const width = Math.max(1, container.clientWidth)
  const height = Math.max(1, container.clientHeight)
  return { width, height, left: Math.min(48, width - 1), bottom: Math.min(20, height - 1) }
}

// ELK includes the outer routes, labels and margin. React Flow's fitView only
// measures nodes. Small diagrams can grow up to 125%.
function fitDrawing(drawing: Drawing, container: HTMLElement) {
  const { width, height, left, bottom } = frame(container)
  return getViewportForBounds(
    { x: 0, y: 0, width: drawing.width, height: drawing.height },
    width,
    height,
    0,
    1.25,
    { left, bottom },
  )
}

/** Room for a focus ring between a block brought into view and the edge. */
const RING = 8

// Tab also reaches a block that was panned out of sight. Show it before Enter can act
// on it. A press has no such need, and its block must not move under it.
function useReveal(node: DrawnNode) {
  const flow = useReactFlow()
  return (event: FocusEvent<HTMLElement>) => {
    if (!event.currentTarget.matches(':focus-visible')) return
    const { width, height, left, bottom } = frame(event.currentTarget.closest('.wb-diagram')!)
    const clear = { x: left, y: 0, width: width - left, height: height - bottom }
    const viewport = flow.getViewport()
    const control = event.currentTarget
    // For an oversized block, keeping its name in view can hide its chevron.
    // The control's offsets are in the same unscaled coordinates as the node.
    const target =
      node.width * viewport.zoom > clear.width || node.height * viewport.zoom > clear.height
        ? {
            x: node.x + control.offsetLeft,
            y: node.y + control.offsetTop,
            width: control.offsetWidth,
            height: control.offsetHeight,
          }
        : node
    const shown = panToShow(target, viewport, clear, RING)
    if (shown) void flow.setViewport(shown)
  }
}

// The layout measured text in these fonts and sizes. Drawing with the same values
// is what keeps every name inside the box that was reserved for it.
const METRICS = {
  '--title-font': FONTS.title,
  '--subtitle-font': FONTS.subtitle,
  '--port-font': FONTS.port,
  '--label-font': FONTS.label,
  '--block-padding': `${BLOCK.padding}px`,
  '--block-header': `${BLOCK.header}px`,
  '--header-inset': `${BLOCK.inset}px`,
} as CSSProperties

// No control in a node takes part in panning: a drag that starts on one moves the
// diagram, and the library withholds the click that would otherwise follow the drag.
function NodeBox({ data: { node, name, href } }: NodeProps<DiagramNode>) {
  const { scope, selection, ancestor, traced, send } = useContext(InteractionContext)
  const reveal = useReveal(node)
  // A node that is not a block stands for one of the scope's own ports.
  const item: Selection =
    node.kind === 'block' ? { kind: 'block', path: node.id } : { kind: 'port', path: scope, port: node.title }
  const selected = sameItem(selection, item)
  const contains = node.composite && node.id === ancestor
  const upstream = item.kind === 'port' && traced.has(portKey(item.path, item.port))
  const mark = selected ? ' wb-selected' : contains ? ' wb-contains-selection' : upstream ? ' wb-traced' : ''
  return (
    <div
      className={`wb-node wb-${node.kind}${node.composite ? ' wb-composite' : ''}${mark}`}
      data-node={node.id}
      data-kind={node.kind}
      data-expanded={node.expanded}
      style={{ width: node.width, height: node.height }}
    >
      {send && (
        <button
          type="button"
          className="wb-body"
          // A port is named with its block, as several blocks have a port called `x`.
          aria-label={item.kind === 'block' ? `Inspect ${name}` : `Inspect port ${displayName(item.path)}.${item.port}`}
          // A selected item is the current one of its diagram. It is no toggle: pressing it again keeps it.
          aria-current={selected}
          aria-description={contains ? 'Contains the selection' : upstream && !selected ? 'On the upstream trace' : undefined}
          onClick={singleClick(() => send({ type: 'select', item }))}
          onFocus={reveal}
        />
      )}
      <div className="wb-heading">
        {node.composite && send && (
          <button
            type="button"
            className="wb-disclosure"
            aria-label={`${node.expanded ? 'Collapse' : 'Expand'} ${name}`}
            aria-expanded={!!node.expanded}
            title={node.expanded ? 'Collapse in place' : 'Expand in place'}
            onFocus={reveal}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && event.repeat) event.preventDefault()
            }}
            onClick={singleClick(() => send({ type: node.expanded ? 'collapse' : 'expand', path: node.id }))}
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
              <rect x="1.75" y="1.75" width="12.5" height="12.5" rx="1.5" />
              <path d="M4.5 8h7" />
              {!node.expanded && <path d="M8 4.5v7" />}
            </svg>
          </button>
        )}
        <div className="wb-title">{node.title}</div>
        {href && <OpenLink node={node} name={name} href={href} reveal={reveal} />}
      </div>
      {node.kind === 'block' && <div className="wb-subtitle">{node.subtitle}</div>}
      {node.ports.map((port) => (
        <div key={port.name}>
          {node.kind === 'block' && <PortName path={node.id} port={port} />}
          <Handle
            id={port.name}
            type="source"
            position={port.side === 'in' ? Position.Left : Position.Right}
            isConnectable={false}
            className="wb-port"
            data-port={port.name}
            style={{ top: port.y }}
          />
        </div>
      ))}
    </div>
  )
}

// The name and the dot beside it are one target. Ports are not tab stops: a block's
// ports are listed in the inspector, where the keyboard reaches each of them.
function PortName({ path, port }: { path: string; port: GraphPort }) {
  const { selection, traced, send } = useContext(InteractionContext)
  const item: Selection = { kind: 'port', path, port: port.name }
  const selected = sameItem(selection, item)
  const upstream = traced.has(portKey(path, port.name))
  const mark = selected ? ' wb-selected' : upstream ? ' wb-traced' : ''
  const className = `wb-port-name wb-${port.side}${mark}`
  if (!send) {
    return (
      <span className={className} style={{ top: port.y }}>
        {port.name}
      </span>
    )
  }
  return (
    <button
      type="button"
      tabIndex={-1}
      className={className}
      style={{ top: port.y }}
      aria-label={`Inspect port ${displayName(path)}.${port.name}`}
      aria-current={selected}
      aria-description={upstream && !selected ? 'On the upstream trace' : undefined}
      onClick={singleClick(() => send({ type: 'select', item }))}
    >
      {port.name}
    </button>
  )
}

interface OpenLinkProps {
  node: DrawnNode
  name: string
  href: string
  reveal: (event: FocusEvent<HTMLElement>) => void
}

// Entering has its own control, so the rest of the block is free to be selected.
function OpenLink({ node, name, href, reveal }: OpenLinkProps) {
  const { send } = useContext(InteractionContext)
  return (
    <a
      className="wb-open"
      href={href}
      draggable={false}
      title={`Open ${name}`}
      aria-label={`Open ${name}`}
      onClick={scopeClick(send, { type: 'enter', path: node.id })}
      onFocus={reveal}
    >
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
        <path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.8" />
      </svg>
    </a>
  )
}

// The route comes from the layout. React Flow's own endpoint estimate is not used.
// Wires carry no arrowheads: a signal always leaves a right edge and enters a left edge.
function WirePath({ data }: EdgeProps<DiagramWire>) {
  const { selection, traced, send } = useContext(InteractionContext)
  if (!data) return null
  const { wire } = data
  const { label } = wire
  const item: Selection = { kind: 'wire', id: wire.id }
  const selected = sameItem(selection, item)
  const upstream = traced.has(wire.id)
  const route = wirePath(wire.points)
  return (
    <g className={`wb-wire${selected ? ' wb-selected' : upstream ? ' wb-traced' : ''}`}>
      <path
        d={route}
        data-wire={wire.id}
        data-source-node={wire.source.node}
        data-source-port={wire.source.port}
        data-destination-node={wire.destination.node}
        data-destination-port={wire.destination.port}
      />
      {wire.junctions.map((point, index) => (
        <circle key={index} cx={point.x} cy={point.y} r={3} />
      ))}
      {label && (
        <g className="wb-label" data-label={wire.id} transform={`translate(${label.x} ${label.y})`}>
          <rect width={label.width} height={label.height} rx={LABEL.height / 2} />
          <text x={label.width / 2} y={label.height / 2} dominantBaseline="central" textAnchor="middle">
            {label.text}
          </text>
        </g>
      )}
      {/* A line 1.5 px wide is too thin to press, so a wider copy of the route and of
          the label takes the press. React Flow lets no drag that starts inside an edge
          pan the diagram. Its label layer has no such rule and lies under the nodes. */}
      {send && (
        <EdgeLabelRenderer>
          <svg
            className="wb-wire-hit"
            data-hit={wire.id}
            style={{ zIndex: selected ? 2 : upstream ? 1 : 0 }}
            onClick={singleClick(() => send({ type: 'select', item }))}
          >
            <path d={route} />
            {label && <rect x={label.x} y={label.y} width={label.width} height={label.height} rx={LABEL.height / 2} />}
          </svg>
        </EdgeLabelRenderer>
      )}
    </g>
  )
}

// Put the join above even a selected wire's hit area. It is another way to
// press the output port, which already has a keyboard route.
function Assembly({ join }: { join: Drawing['assemblies'][number] }) {
  const { selection, traced, send } = useContext(InteractionContext)
  const { path, port, x, y } = join
  const item: Selection = { kind: 'port', path, port }
  const selected = sameItem(selection, item)
  const mark = selected ? ' wb-selected' : traced.has(portKey(path, port)) ? ' wb-traced' : ''
  const className = `wb-assembly${mark}`
  const style = { left: x, top: y }
  if (!send) return <span className={className} style={style} />
  return (
    <button
      type="button"
      tabIndex={-1}
      className={className}
      style={style}
      aria-current={selected}
      aria-label={`Inspect assembled output ${displayName(path)}.${port}`}
      title={`Inspect assembled output ${displayName(path)}.${port}`}
      onClick={singleClick(() => send({ type: 'select', item }))}
    />
  )
}

const nodeTypes = { node: NodeBox }
const edgeTypes = { wire: WirePath }

interface DiagramProps extends Omit<Interaction, 'scope' | 'traced'> {
  host: ViewHost
  drawing: Drawing
  chains: TraceChain[]
  reveal: { wire: DrawnWire } | undefined
  anchor: string | undefined
  navigation: Navigation | undefined
}

function Diagram({ host, drawing, anchor, navigation, selection, ancestor, chains, reveal, send }: DiagramProps) {
  const [flow, setFlow] = useState<ReactFlowInstance<DiagramNode, DiagramWire> | null>(null)
  const [fit, setFit] = useState(() => fitDrawing(drawing, host.container))
  // A remembered view is the reader's choice until it would show an empty canvas, as
  // it can after the container has shrunk or turned. That scope starts fitted again.
  const [saved] = useState(() => {
    const viewport = navigation?.viewports.get(drawing.scope)
    const { width, height } = frame(host.container)
    return viewport && showsNode(drawing, viewport, { x: 0, y: 0, width, height }) ? viewport : undefined
  })
  const following = useRef(!saved)
  const previous = useRef(drawing)

  // The disclosure always has the same offset from its block's top left.
  // Compensate for ELK's translation before the replacement drawing paints.
  useLayoutEffect(() => {
    const before = previous.current
    previous.current = drawing
    if (!flow || !anchor || before === drawing) return
    const from = before.nodes.find((node) => node.id === anchor)
    const to = drawing.nodes.find((node) => node.id === anchor)
    if (!from || !to) return
    following.current = false
    const { x, y, zoom } = flow.getViewport()
    void flow.setViewport({ x: x + (from.x - to.x) * zoom, y: y + (from.y - to.y) * zoom, zoom })
  }, [flow, drawing, anchor])

  // Read the transform before React Flow tears down this scope. Fitted scopes
  // must fit the current host size on return, even if it changed while away.
  useLayoutEffect(() => {
    if (!flow || !navigation) return
    return () => {
      if (following.current) navigation.viewports.delete(drawing.scope)
      else navigation.viewports.set(drawing.scope, flow.getViewport())
    }
  }, [drawing.scope, flow, navigation])

  useEffect(() => {
    setFit(fitDrawing(drawing, host.container))
    const observer = new host.window.ResizeObserver(() => setFit(fitDrawing(drawing, host.container)))
    observer.observe(host.container)
    return () => observer.disconnect()
  }, [host, drawing])

  useEffect(() => {
    if (!flow) return
    const { clientWidth: width, clientHeight: height } = host.container
    if (!width || !height) return
    // The inspector can take the lower part of a manually panned diagram.
    // Keep that pan unless the resize would leave the reader with no nodes.
    if (!following.current && showsNode(drawing, flow.getViewport(), { x: 0, y: 0, width, height })) return
    following.current = true
    void flow.setViewport(fit)
  }, [drawing, fit, flow, host])

  // Each press is a fresh request, even if the reader panned away from this
  // same hop. Subsequent selection updates and resizes never replay it.
  useEffect(() => {
    if (!flow || !reveal) return
    const { width, height, left, bottom } = frame(host.container)
    const clear = { x: left, y: 0, width: width - left, height: height - bottom }
    const shown = panToWire(reveal.wire, flow.getViewport(), clear, RING)
    if (shown) {
      following.current = false
      void flow.setViewport(shown)
    }
    // A brief emphasis identifies the requested hop even if no pan was needed.
    const route = host.container.querySelector(`[data-wire="${host.window.CSS.escape(reveal.wire.id)}"]`)
    if (!host.window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      route?.animate([{ strokeWidth: '6px', offset: 0 }], { duration: 650 })
    }
  }, [flow, host, reveal])

  const nodes = useMemo(() => {
    // Different open branches may have children with the same local name.
    const counts = new Map<string, number>()
    for (const { kind, title } of drawing.nodes) {
      if (kind === 'block') counts.set(title, (counts.get(title) ?? 0) + 1)
    }
    return drawing.nodes.map((node): DiagramNode => ({
      id: node.id,
      type: 'node',
      position: { x: node.x, y: node.y },
      width: node.width,
      height: node.height,
      data: {
        node,
        name: counts.get(node.title) === 1 ? node.title : displayName(node.id),
        href: (node.composite && navigation?.linkTo(node.id)) || null,
      },
    }))
  }, [drawing, navigation])
  // Wires from one port share their first stretch, and the last one drawn covers the
  // others there. The selected wire goes on top so its mark shows from end to end.
  const raised = selection?.kind === 'wire' ? selection.id : null
  const traced = useMemo(() => traceMarks(chains), [chains])
  const edges = useMemo(
    () =>
      drawing.wires.map((wire): DiagramWire => ({
        id: wire.id,
        type: 'wire',
        source: wire.source.node,
        sourceHandle: wire.source.port,
        target: wire.destination.node,
        targetHandle: wire.destination.port,
        zIndex: wire.id === raised ? 2 : traced.has(wire.id) ? 1 : 0,
        data: { wire },
      })),
    [drawing, raised, traced],
  )
  // The selection reaches nodes and wires beside the geometry, not through it, so a
  // new selection leaves every position and the reader's pan and zoom alone.
  const interaction = useMemo(
    () => ({ scope: drawing.scope, selection, ancestor, traced, send }),
    [drawing.scope, selection, ancestor, traced, send],
  )

  return (
    <div className="wb-diagram" style={METRICS} data-scope={drawing.scope}>
      <InteractionContext value={interaction}>
        <ReactFlow<DiagramNode, DiagramWire>
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          // A composite input receives an outside wire and supplies an inside one.
          // Each read-only handle can serve as either end.
          connectionMode={ConnectionMode.Loose}
          defaultViewport={saved ?? fit}
          onInit={setFlow}
          onMoveStart={(event) => {
            // Only a gesture carries an event. The view's own fits do not.
            if (event) following.current = false
          }}
          // A press on the empty canvas lets go of the selection. A drag across it does not.
          {...(send ? { onPaneClick: singleClick(() => send({ type: 'clear' })) } : {})}
          minZoom={Math.min(0.1, fit.zoom, saved?.zoom ?? 1)}
          maxZoom={2}
          nodesDraggable={false}
          nodesConnectable={false}
          nodesFocusable={false}
          edgesFocusable={false}
          edgesReconnectable={false}
          elementsSelectable={false}
          deleteKeyCode={null}
          selectionKeyCode={null}
          multiSelectionKeyCode={null}
          zoomOnDoubleClick={false}
          aria-label={`Diagram of ${displayName(drawing.scope)}`}
        >
          <EdgeLabelRenderer>
            {drawing.assemblies.map((join) => (
              <Assembly key={portKey(join.path, join.port)} join={join} />
            ))}
          </EdgeLabelRenderer>
          <Controls
            showInteractive={false}
            showFitView={false}
            // The zoom buttons are the reader's choice too, though they send no gesture.
            onZoomIn={() => {
              following.current = false
            }}
            onZoomOut={() => {
              following.current = false
            }}
          >
            <ControlButton
              title="Fit view"
              aria-label="Fit view"
              onClick={() => {
                following.current = true
                void flow?.setViewport(fit)
              }}
            >
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path
                  d="M1 6V1H6 M10 1H15V6 M15 10V15H10 M6 15H1V10"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                />
              </svg>
            </ControlButton>
          </Controls>
        </ReactFlow>
      </InteractionContext>
    </div>
  )
}

export interface DiagramOptions {
  /**
   * Supply a link builder when the host navigates scopes of a single snapshot. It
   * answers null for a scope that has no address, and that block gets no link.
   */
  linkTo?: (scope: string) => string | null
  /**
   * Receive what the reader asks for as plain data. Without it the diagram only
   * shows its drawing, and nothing in it can be selected.
   */
  send?: (intent: Intent) => void
}

export interface DiagramView extends View<Drawing> {
  /** Keep this block's disclosure fixed on screen when replacing the same scope. */
  update(drawing: Drawing, anchor?: string): void
  /**
   * Mark the selected item or its nearest drawn ancestor if supplied.
   * Geometry, pan and zoom stay as they are.
   */
  select(selection: Selection | null, ancestor?: string | null, chains?: TraceChain[]): void
  /** Reveal a drawn wire without selecting it. Return false for an absent wire. */
  reveal(id: string): boolean
}

export function mountDiagram(host: ViewHost, { linkTo, send }: DiagramOptions = {}): DiagramView {
  const root = createRoot(host.container)
  const navigation = linkTo && { linkTo, viewports: new Map<string, Viewport>() }
  let drawing: Drawing | undefined
  let anchor: string | undefined
  let selection: Selection | null = null
  let ancestor: string | null = null
  let chains: TraceChain[] = []
  let reveal: DiagramProps['reveal']
  const render = () => {
    if (!drawing) return
    // Each scope initializes React Flow with its own viewport and node geometry.
    root.render(
      <Diagram
        key={drawing.scope}
        host={host}
        drawing={drawing}
        anchor={anchor}
        navigation={navigation}
        selection={selection}
        ancestor={ancestor}
        chains={chains}
        reveal={reveal}
        send={send}
      />,
    )
  }
  return {
    update: (next, path) => {
      reveal = undefined
      drawing = next
      anchor = path
      render()
    },
    select: (next, containing = null, upstream = []) => {
      reveal = undefined
      selection = next
      ancestor = containing
      chains = upstream
      render()
    },
    reveal(id) {
      const wire = drawing?.wires.find((wire) => wire.id === id)
      if (!wire) return false
      reveal = { wire }
      render()
      return true
    },
    destroy: () => root.unmount(),
  }
}
