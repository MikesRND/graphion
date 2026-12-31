// A selection or navigation can replace the control under the pointer between
// clicks. Only the first click acts. Keyboard activation has a count of zero.
export function singleClick(ask?: () => void) {
  return (event: Pick<MouseEvent, 'detail' | 'preventDefault'>) => {
    if (event.detail > 1) event.preventDefault()
    else ask?.()
  }
}
