import type { Intent } from '../core/workspace'

type Click = Pick<MouseEvent, 'detail' | 'preventDefault' | 'ctrlKey' | 'metaKey' | 'altKey' | 'shiftKey'>

// A selection or navigation can replace the control under the pointer between
// clicks. Only the first click acts. Keyboard activation has a count of zero.
export function singleClick(ask: (event: Click) => void) {
  return (event: Click) => {
    if (event.detail > 1) event.preventDefault()
    else ask(event)
  }
}

/** The workspace handles ordinary clicks. Modified clicks still open the real link. */
export function scopeClick(send: ((intent: Intent) => void) | undefined, intent: Extract<Intent, { path: string }>) {
  return singleClick((event) => {
    if (!send || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return
    event.preventDefault()
    send(intent)
  })
}
