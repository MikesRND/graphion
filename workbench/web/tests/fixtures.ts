// The structure documents the checks read. `just workbench-check` exports them from
// the configured examples, so they always match the Python on the same commit.
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const DIRECTORY = fileURLToPath(new URL('./fixtures/', import.meta.url))

export const FIXTURES = ['time-domain', 'ddc', 'ber-bpsk', 'ber-qpsk', 'ber-bpsk-viewer', 'ber-qpsk-viewer'] as const
export type FixtureName = (typeof FIXTURES)[number]
export const TRACE_FIXTURES = [...FIXTURES, 'standalone', 'crossing'] as const

/** Enough of a structure document for a check to state what it expects, read straight from the JSON. */
export interface RawStructure {
  workbench_version: number
  description: {
    schema_version: number
    blocks: {
      path: string
      definition: { qualname: string }
      children: string[]
      declarations: { name: string; kind: string }[]
      storage: Record<string, string> | null
    }[]
    connections: {
      owner: string
      source: { path: string; port: string; channels: unknown }
      destination: { path: string; port: string; channels: unknown }
    }[]
  }
}

type ReviewFixture = 'names' | 'middle-band' | 'chained-bank' | 'bank-1' | 'bank-2' | 'bank-5' | 'bank-8'

export function loadFixture(name: (typeof TRACE_FIXTURES)[number] | ReviewFixture): RawStructure {
  const file = `${DIRECTORY}${name}.json`
  if (!existsSync(file)) {
    throw new Error(`${file} is missing. Run \`uv run --locked just workbench-check\` from the repository root.`)
  }
  return JSON.parse(readFileSync(file, 'utf8')) as RawStructure
}

export const block = (structure: RawStructure, path: string) => {
  const record = structure.description.blocks.find((candidate) => candidate.path === path)
  if (!record) throw new Error(`No block at ${path}`)
  return record
}

export const portNames = (structure: RawStructure, path: string, kind: 'In' | 'Out') =>
  block(structure, path)
    .declarations.filter((declaration) => declaration.kind === kind)
    .map((declaration) => declaration.name)

export const ownedConnections = (structure: RawStructure, scope: string) =>
  structure.description.connections.filter((connection) => connection.owner === scope)

/** Every block that has children, which is every scope a diagram can show. */
export const scopes = (structure: RawStructure) =>
  structure.description.blocks.filter((record) => record.children.length > 0).map((record) => record.path)
