import type { FixtureName } from '../fixtures'

// One example of each topology. Modulation does not change the BER wiring.
export const TOPOLOGIES = ['time-domain', 'ddc', 'ber-bpsk', 'ber-qpsk-viewer'] as const satisfies readonly FixtureName[]
type Topology = (typeof TOPOLOGIES)[number]

// Playwright exports each server's named stdout capture as an environment variable.
export const portName = (name: Topology) => `WORKBENCH_${name.toUpperCase().replaceAll('-', '_')}_PORT`
export const workbenchUrl = (name: Topology) => `http://127.0.0.1:${process.env[portName(name)]}/`
