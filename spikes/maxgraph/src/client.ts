// The page's side of the protocol, shared by the diagram page and a popped-out scope.
//
// A client holds everything that is its own: what it watches, the document it
// draws from, and its cursor: the attachment and serial of the last snapshot it
// applied. The server keeps nothing per client.
//
// A serial orders snapshots only within one attachment. An answer about another
// attachment (a host replaced its root, or the server restarted) is never
// applied: the client fetches the current document instead, and starts a new
// cursor if the attachment really changed. Late answers, observations and
// document requests alike, cannot undo a newer state.
//
// A change (a step, a control write, recording) names the attachment too. The
// server refuses one meant for another attachment before it takes effect; the
// client then fetches the current document and leaves the change to the user.

import type { ModelResponse, Observation, Position, Probe } from './types';
import { decode } from './wire';

export interface Watch {
  probes: Probe[];
  inspect: string | null;
}

/** Nothing is attached yet, but something will be: the server said so, or could not be reached. */
export class PendingError extends Error {}

/** A change or read was meant for an attachment that is no longer attached; nothing was done. */
export class StaleError extends Error {}

/** A configuration value, tagged with the attachment it was read from. */
export interface ValuePayload {
  attachment: string;
  dtype: string;
  shape: number[];
  y?: number[];
  re?: number[];
  im?: number[];
  response_db?: number[];
}

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

// A rate over at least a quarter second, so one early or late publication does not make it jump.
const RATE_WINDOW_S = 0.25;

// Other windows on the same model are told when this one changes it, so they ask at once instead of at their next idle poll.
const channel = typeof window !== 'undefined' && 'BroadcastChannel' in window ? new BroadcastChannel('graphion-inspection-spike') : null;

export class Client {
  /** Serial of the newest snapshot applied within `attachment`; sent as `since` so an unchanged model answers with an empty 204. */
  serial = 0;
  /** The attachment whose document this client draws from. */
  attachment: string | null = null;
  /** Requests sent, by URL path, for the page's own checks. */
  readonly sent: Record<string, number> = {};
  /** Observations dropped because they were about another attachment, for the page's own checks. */
  dropped = 0;
  /**
   * Ticks per second while the model runs, measured from the positions of observations this client
   * accepted and the server times they carry; null until a quarter second of running is observed.
   */
  rate: number | null = null;
  // Where the current rate measurement starts. Cleared by anything that is not running, so idle
  // time before a Run, or a pause, is never counted.
  private rateFrom: { tick: number; time: number } | null = null;
  private watched = '';
  private documents = 0;
  // True while the page rebinds to a new document; nothing is applied until it has.
  private binding = false;
  private fetching: Promise<void> | null = null;

  /**
   * `onAttach` is called with each new document, the first included, before any snapshot of it is
   * applied; the caller binds what it shows there.
   */
  constructor(
    private readonly onChange?: () => void,
    private readonly onAttach?: (model: ModelResponse) => void | Promise<void>,
  ) {
    channel?.addEventListener('message', () => this.onChange?.());
  }

  private async request(path: string, init?: RequestInit): Promise<Response> {
    const key = path.split('?')[0];
    this.sent[key] = (this.sent[key] ?? 0) + 1;
    let response: Response;
    try {
      response = await fetch(path, init);
    } catch (error) {
      // A server that is not up yet, or restarting: the same as one with nothing attached.
      throw new PendingError(`the server cannot be reached: ${error instanceof Error ? error.message : String(error)}`);
    }
    if (response.ok) return response;
    const reply = await response.json().catch(() => ({ error: `${key}: HTTP ${response.status}` }));
    if (response.status === 409) {
      void this.refresh();
      throw new StaleError(`The model was replaced before this took effect, so nothing was done. ${reply.error}`);
    }
    if (response.status === 503) throw new PendingError(reply.error);
    throw new Error(reply.error);
  }

  private post(path: string, body: object): Promise<Response> {
    return this.request(path, { method: 'POST', body: JSON.stringify(body) });
  }

  /** Apply one observation body if it is newer and about the attachment this client shows; null otherwise. */
  receive(buffer: ArrayBuffer): Observation | null {
    if (this.binding) return null;
    const observation = decode(buffer);
    if (observation.attachment !== this.attachment) {
      this.dropped++;
      void this.refresh();
      return null;
    }
    // A poll and an action can cross; the older answer must not overwrite the newer.
    if (observation.serial < this.serial) return null;
    this.serial = observation.serial;
    this.measure(observation.position);
    return observation;
  }

  // Only accepted observations reach here: the attachment and serial checks have already turned away
  // late answers, so positions arrive in the order they were published.
  private measure(position: Position) {
    const { state, tick, time } = position;
    const from = this.rateFrom;
    if (state !== 'running' || time === undefined) {
      this.rateFrom = null;
      this.rate = null;
    } else if (!from || tick < from.tick) {
      // The first running position, or a reset that counts again from zero.
      this.rateFrom = { tick, time };
      this.rate = null;
    } else if (time - from.time >= RATE_WINDOW_S) {
      this.rate = (tick - from.tick) / (time - from.time);
      this.rateFrom = { tick, time };
    }
  }

  /** Fetch the current document; null when a newer document request was sent before this one answered. */
  async document(): Promise<ModelResponse | null> {
    const asked = ++this.documents;
    const model = (await (await this.request('/api/document')).json()) as ModelResponse;
    if (asked !== this.documents) return null;
    if (model.attachment !== this.attachment) {
      // A new cursor: serials restart within the new attachment, and the first observe asks for everything.
      this.attachment = model.attachment;
      this.serial = 0;
      this.watched = '';
      // Server times, like serials, are compared only within one attachment.
      this.rateFrom = null;
      this.rate = null;
      this.binding = true;
      try {
        await this.onAttach?.(model);
      } finally {
        this.binding = false;
      }
    }
    return model;
  }

  /**
   * Fetch the first document, asking again while nothing is attached yet or the server cannot be
   * reached; `waiting` is told why. Any other failure, such as a host that failed before attaching
   * anything, is thrown as the server reported it.
   */
  async start(waiting?: (reason: string) => void): Promise<ModelResponse> {
    for (;;) {
      try {
        const model = await this.document();
        if (model) return model;
      } catch (error) {
        if (!(error instanceof PendingError)) throw error;
        waiting?.(error.message);
      }
      await pause(250);
    }
  }

  /** Fetch a configuration value of the attachment this client shows; refused for any other. */
  async value(path: string, name: string): Promise<ValuePayload> {
    const query = new URLSearchParams({ path, name, attachment: this.attachment ?? '' });
    const payload = (await (await this.request(`/api/value?${query}`)).json()) as ValuePayload & { error?: string };
    // A server that cannot plot a value says why; that is what the user sees, not a broken card.
    if (payload.error) throw new Error(payload.error);
    // The server reads from the attachment named; this guards a reply that crossed a rebind here.
    if (payload.attachment !== this.attachment) {
      void this.refresh();
      throw new StaleError('The model was replaced while the value was fetched; it was not drawn.');
    }
    return payload;
  }

  /** Fetch the document after an answer about another attachment; one request at a time. */
  private refresh(): Promise<void> {
    this.fetching ??= this.document()
      .then(() => undefined, () => undefined)
      .finally(() => {
        this.fetching = null;
      });
    return this.fetching;
  }

  /** Make the next observe ask for everything, as after the page rebuilt what it draws into. */
  forget() {
    this.watched = '';
  }

  /** Ask for whatever is newer than what this client has; null when nothing is. */
  async observe(watch: Watch): Promise<Observation | null> {
    const key = JSON.stringify(watch);
    // A changed watch list makes the last snapshot incomplete for this client, so ask for all of it again.
    const since = key === this.watched ? this.serial : null;
    // Noted when sent, not when answered, so a forget() while this is in flight still holds for the next one.
    this.watched = key;
    const response = await this.post('/api/observe', { ...watch, since, attachment: this.attachment });
    return response.status === 204 ? null : this.receive(await response.arrayBuffer());
  }

  /** Change the shared execution state, and get the state after it. */
  async act(action: string, watch: Watch, body: object = {}): Promise<Observation | null> {
    const response = await this.post(`/api/${action}`, { ...body, ...watch, attachment: this.attachment });
    this.watched = JSON.stringify(watch);
    channel?.postMessage(action);
    return this.receive(await response.arrayBuffer());
  }
}
