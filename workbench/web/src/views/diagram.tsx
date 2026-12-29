// The diagram view. It draws a finished drawing with React Flow and lets the reader
// follow links, pan, zoom and fit. Nothing in it can move a block or change a connection.
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ControlButton,
  Controls,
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
import type { Drawing, DrawnNode, DrawnWire } from '../layout/drawing'
import { BLOCK, FONTS, LABEL } from '../layout/metrics'
import { panToShow, showsNode, type Viewport } from '../layout/viewport'
import type { View, ViewHost } from './host'
import { wirePath } from './path'

interface Navigation {
  linkTo: (scope: string) => string | null
  viewports: Map<string, Viewport>
}

type DiagramNode = Node<{ node: DrawnNode; href: string | null }, 'node'>
type DiagramWire = Edge<{ wire: DrawnWire }, 'wire'>

// Reserve 48 px for the 26 px controls and their 15 px inset on the left, and
// 20 px for the attribution below.
function frame(container: Element) {
  const width = Math.max(1, container.clientWidth)
  const height = Math.max(1, container.clientHeight)
  return { width, height, left: Math.min(48, width - 1), bottom: Math.min(20, height - 1) }
}

// ELK includes the outer routes, labels and margin. React Flow's fitView only
// measures nodes. Fit never enlarges text.
function fitDrawing(drawing: Drawing, container: HTMLElement) {
  const { width, height, left, bottom } = frame(container)
  return getViewportForBounds(
    { x: 0, y: 0, width: drawing.width, height: drawing.height },
    width,
    height,
    0,
    1,
    { left, bottom },
  )
}

/** Room for a link's focus ring between a block brought into view and the edge. */
const RING = 8

// The layout measured text in these fonts and sizes. Drawing with the same values
// is what keeps every name inside the box that was reserved for it.
const METRICS = {
  '--title-font': FONTS.title,
  '--subtitle-font': FONTS.subtitle,
  '--port-font': FONTS.port,
  '--label-font': FONTS.label,
  '--block-padding': `${BLOCK.padding}px`,
} as CSSProperties

function NodeBox({ data: { node, href } }: NodeProps<DiagramNode>) {
  return (
    <div
      className={`wb-node wb-${node.kind}${node.composite ? ' wb-composite' : ''}`}
      data-node={node.id}
      data-kind={node.kind}
      style={{ width: node.width, height: node.height }}
    >
      <div className="wb-title">{node.title}</div>
      {node.kind === 'block' && <div className="wb-subtitle">{node.subtitle}</div>}
      {node.ports.map((port) => (
        <div key={port.name}>
          <Handle
            id={port.name}
            type={port.side === 'in' ? 'target' : 'source'}
            position={port.side === 'in' ? Position.Left : Position.Right}
            isConnectable={false}
            className="wb-port"
            data-port={port.name}
            style={{ top: port.y }}
          />
          {node.kind === 'block' && (
            <span className={`wb-port-name wb-${port.side}`} style={{ top: port.y }}>
              {port.name}
            </span>
          )}
        </div>
      ))}
      {href && <OpenLink node={node} href={href} />}
    </div>
  )
}

// The link takes no part in panning: a drag that starts on it moves the diagram, and
// the library withholds the click that would otherwise follow the drag.
function OpenLink({ node, href }: { node: DrawnNode; href: string }) {
  const flow = useReactFlow()
  return (
    <a
      className="wb-open"
      href={href}
      draggable={false}
      title={`Open ${node.title}`}
      aria-label={`Open ${node.title}`}
      onClick={(event) => {
        // The second click of a double click falls on whatever the opened scope drew
        // under the pointer. One gesture opens one level.
        if (event.detail > 1) event.preventDefault()
      }}
      onFocus={(event) => {
        // Tab also reaches a block that was panned out of sight. Show it before Enter
        // can act on it. A press has no such need, and its block must not move under it.
        if (!event.currentTarget.matches(':focus-visible')) return
        const { width, height, left, bottom } = frame(event.currentTarget.closest('.wb-diagram')!)
        const clear = { x: left, y: 0, width: width - left, height: height - bottom }
        const shown = panToShow(node, flow.getViewport(), clear, RING)
        if (shown) void flow.setViewport(shown)
      }}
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
  if (!data) return null
  const { wire } = data
  const { label } = wire
  return (
    <g className="wb-wire">
      <path
        d={wirePath(wire.points)}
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
    </g>
  )
}

const nodeTypes = { node: NodeBox }
const edgeTypes = { wire: WirePath }

interface DiagramProps {
  host: ViewHost
  drawing: Drawing
  navigation: Navigation | undefined
}

function Diagram({ host, drawing, navigation }: DiagramProps) {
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
    following.current = !saved
    const observer = new host.window.ResizeObserver(() => setFit(fitDrawing(drawing, host.container)))
    observer.observe(host.container)
    return () => observer.disconnect()
  }, [host, drawing, saved])

  useEffect(() => {
    if (following.current) void flow?.setViewport(fit)
  }, [flow, fit])

  const nodes = useMemo(
    () =>
      drawing.nodes.map((node): DiagramNode => ({
        id: node.id,
        type: 'node',
        position: { x: node.x, y: node.y },
        width: node.width,
        height: node.height,
        data: { node, href: (node.composite && navigation?.linkTo(node.id)) || null },
      })),
    [drawing, navigation],
  )
  const edges = useMemo(
    () =>
      drawing.wires.map((wire): DiagramWire => ({
        id: wire.id,
        type: 'wire',
        source: wire.source.node,
        sourceHandle: wire.source.port,
        target: wire.destination.node,
        targetHandle: wire.destination.port,
        data: { wire },
      })),
    [drawing],
  )

  return (
    <div className="wb-diagram" style={METRICS} data-scope={drawing.scope}>
      <ReactFlow<DiagramNode, DiagramWire>
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        defaultViewport={saved ?? fit}
        onInit={setFlow}
        onMoveStart={(event) => {
          // Only a gesture carries an event. The view's own fits do not.
          if (event) following.current = false
        }}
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
        aria-label={`Diagram of ${drawing.scope}`}
      >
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
    </div>
  )
}

/**
 * Supply a link builder when the host navigates scopes of a single snapshot. It
 * answers null for a scope that has no address, and that block gets no link.
 */
export function mountDiagram(host: ViewHost, linkTo?: (scope: string) => string | null): View<Drawing> {
  const root = createRoot(host.container)
  const navigation = linkTo && { linkTo, viewports: new Map<string, Viewport>() }
  return {
    // Each scope initializes React Flow with its own viewport and node geometry.
    update: (drawing) =>
      root.render(<Diagram key={drawing.scope} host={host} drawing={drawing} navigation={navigation} />),
    destroy: () => root.unmount(),
  }
}
