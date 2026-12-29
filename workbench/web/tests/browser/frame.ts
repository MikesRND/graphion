// The frame loads the view code itself. A view's library binds to the window that
// loaded it, so the window that shows a view is the one that must load it.
import { mountDiagram } from '../../src/views/diagram'

window.workbenchViews = { mountDiagram }
