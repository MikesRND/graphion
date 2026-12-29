// The diagram view. It draws a finished drawing with React Flow and lets the reader
// pan, zoom and fit. Nothing in it can move a block or change a connection.
import { useCallback, useEffect, useMemo, useRef, type CSSProperties } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Controls,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import './diagram.css'
import type { Drawing, DrawnNode, DrawnWire } from '../layout/drawing'
import { BLOCK, FONTS, LABEL } from '../layout/metrics'
import type { MountView, ViewHost } from './host'
import { wirePath } from './path'

type DiagramNode = Node<{ node: DrawnNode }, 'node'>
type DiagramWire = Edge<{ wire: DrawnWire }, 'wire'>

// Fit the whole drawing, but never enlarge text beyond its natural size.
const FIT = { padding: '24px', maxZoom: 1 } as const

// The layout measured text in these fonts and sizes. Drawing with the same values
// is what keeps every name inside the box that was reserved for it.
const METRICS = {
  '--title-font': FONTS.title,
  '--subtitle-font': FONTS.subtitle,
  '--port-font': FONTS.port,
  '--label-font': FONTS.label,
  '--block-padding': `${BLOCK.padding}px`,
} as CSSProperties

function NodeBox({ data: { node } }: NodeProps<DiagramNode>) {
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
    </div>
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

function Diagram({ host, drawing }: { host: ViewHost; drawing: Drawing }) {
  const flow = useRef<ReactFlowInstance<DiagramNode, DiagramWire> | null>(null)
  // The view shows the whole drawing until the reader pans or zooms. After that a
  // resize leaves their view alone, and the Fit control hands it back.
  const following = useRef(true)
  const fit = useCallback(() => {
    if (following.current) void flow.current?.fitView(FIT)
  }, [])

  const nodes = useMemo(
    () =>
      drawing.nodes.map((node): DiagramNode => ({
        id: node.id,
        type: 'node',
        position: { x: node.x, y: node.y },
        width: node.width,
        height: node.height,
        data: { node },
      })),
    [drawing],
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

  // Draw on a frame of the window that shows the view, after React Flow has taken
  // the new nodes or the new size.
  useEffect(() => {
    let frame = 0
    const refit = () => {
      host.window.cancelAnimationFrame(frame)
      frame = host.window.requestAnimationFrame(fit)
    }
    following.current = true
    refit()
    const observer = new host.window.ResizeObserver(refit)
    observer.observe(host.container)
    return () => {
      observer.disconnect()
      host.window.cancelAnimationFrame(frame)
    }
  }, [host, drawing, fit])

  return (
    <div className="wb-diagram" style={METRICS} data-scope={drawing.scope}>
      <ReactFlow<DiagramNode, DiagramWire>
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        // React Flow fits the first drawing before it shows it, so nothing jumps.
        fitView
        fitViewOptions={FIT}
        onInit={(instance) => {
          flow.current = instance
        }}
        onMoveStart={(event) => {
          // Only a gesture carries an event. The view's own fits do not.
          if (event) following.current = false
        }}
        minZoom={0.1}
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
          fitViewOptions={FIT}
          onFitView={() => {
            following.current = true
          }}
          // The zoom buttons are the reader's choice too, though they send no gesture.
          onZoomIn={() => {
            following.current = false
          }}
          onZoomOut={() => {
            following.current = false
          }}
        />
      </ReactFlow>
    </div>
  )
}

/** Build the diagram in a host. It shows nothing until its first update. */
export const mountDiagram: MountView<Drawing> = (host) => {
  const root = createRoot(host.container)
  return {
    update: (drawing) => root.render(<Diagram host={host} drawing={drawing} />),
    destroy: () => root.unmount(),
  }
}
