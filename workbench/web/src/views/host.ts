// What every view is built from and how the core talks to it.

/**
 * The window that shows a view and the element the view draws into.
 *
 * A view takes its document, frames, observers and styles from here and never from
 * globals, so the same view works when its host is a frame or another window.
 */
export interface ViewHost {
  window: Window & typeof globalThis
  container: HTMLElement
}

/** A view draws the plain data it is given. It moves to another host by being destroyed and built again. */
export interface View<Data> {
  /** Replace what is drawn. The view never changes `data` and draws the same from a copy of it. */
  update(data: Data): void
  /** Remove everything the view added to its host and stop everything it started. */
  destroy(): void
}

export type MountView<Data> = (host: ViewHost) => View<Data>
