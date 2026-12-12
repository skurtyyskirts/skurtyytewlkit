# Changelog
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.9.0]
### Added
- Added the Scatter Brush viewport tool (toolbar toggle, Ctrl+B, B+wheel sizing, paint/erase strokes with a surface cursor) and a mouse-wheel interceptor hook on the viewport event delegate.
- Added a live counter on the scatter brush cursor that reports the prims a paint stroke is adding to the rendered stage, showing the authored and multiplied totals separately on a replicated prototype and turning amber at the brush prim budget and red at five times it.
- Added the scatter move gizmo: selecting painted scatter puts the standard transform gizmo on the middle of that patch, and dragging its arrows or rings moves or turns the whole patch as one undo step. It follows the viewport's own move and rotate operation, so the same keys switch it, and it hides itself while the brush is painting or erasing rather than competing for the drag.
- The move gizmo now passes the brush's Conform to Surface setting into the move, and its rotate rings send their rotation with no pivot, so dragging them aims the patch where it stands instead of swinging it around the handle and re-planting it somewhere else.
- The move gizmo now answers only to drags of its own arrows and rings. A manipulator hands every gesture registered on it whatever payload the dispatch carries, and only the drag of a handle carries the distance or angle it was dragged by, so the rings were reading an angle off dispatches that hold none: every frame of a ring drag raised and the patch stayed where it was.
- The move gizmo now reports the turn it has given a patch, so the Scatter window's Turn fields follow the rings as they are dragged, and it takes its drag lifecycle from the scatter core rather than keeping its own, so a turn dialled into those fields and a drag of a ring commit the same way
- Committing a paint stroke now makes it the scatter preview. The move gizmo takes its scope from the shared live-edit driver, so it sits on that stroke with nothing selected, and on it the rotate rings set the brush's base rotation, spinning every placement about its own root and carrying into later strokes, while a drag of the preview adds no undo step of its own
- The scatter brush now keeps walking a stroke that fell behind its frame budget on every frame, even with the mouse at rest, and the stroke counter says "(catching up)" while it does. While a stroke is open the cursor is drawn at the radius the stroke stamps with, so resizing the brush mid-stroke no longer shows a footprint the stroke is not using
- With Apply To set to Selected, the scatter brush casts the camera ray at the selected meshes itself, so the ground is painted straight through the foliage cards, props and earlier scatter in front of it; the renderer pick only decides the cursor off the selection. A stroke started with nothing selected is refused with a status message. The cursor normal faces the camera, and each stroke hands the camera position to the core so it paints the side of the surface being looked at
- The scatter brush now says when a stroke stops at its prim limit: the counter reads "(limit reached)" in red, the cursor turns grey, and the stroke ends with a status message naming the limit and the settings that change it, plus a notification the first time while the brush stays on. A stroke that ended before the brush caught up with the cursor, or that an error stopped, is reported the same way. Over a mesh with more instances than the stroke has room left for, the cursor turns grey and the counter reads "(too many instances here)" while the stroke stays open for the meshes it can still paint, and its status message names that mesh and why nothing was painted on it. Every other stroke ends with a status line of what it painted, with the prims that renders, or erased. The cursor now turns red or green as Shift is pressed or released with the mouse at rest, where it used to wait for the next mouse move
- The scatter brush tool tells the brush of every wheel turn over its viewport, a camera zoom included, so the merging the brush does once the artist has stopped waits for the wheel as it does for a drag. A wheel cannot be read from the mouse as turning or not, so the event is the only place this can be known.

### Fixed
- Showed the viewport in the scatter brush E2E setup, since the viewport now starts its renderer only once shown.
- The scatter move gizmo now commits a drag that is still open when it hides, for example when the brush is armed, or when a drag begins again without having ended, so the live edit and the USD notice interaction are never left open for the rest of the session; cancelling with no drag open leaves the turn readout alone; and while a drag or a live edit is open it no longer reads every placement to find the pivot at each step, moving to the patch once the edit ends.
- The scatter brush E2E stroke from the selected floor's deck to the wall no longer expects every clump on the deck: past the deck's edge the drag runs down the deck's front face and over the floor far below, both part of the selected mesh. The cross-mesh strokes now check instead that every stamp lies where the camera sees the mesh it paints.
- The scatter brush now says why a press starts no stroke when the anchor set in Target is not a mesh of the open scene, or when every enabled asset of the palette belongs to another project, and it names the Scene Limit, not the Prim Budget, when the scene rather than the stroke is what is full. A stroke still open when its stage closes is committed, and the tool forgets what its cursor was over, so a hover of the scene before cannot start a stroke in the next one.

## [1.8.8]
### Changed
- Migrated deprecated event stream subscriptions to Events 2.0 (`carb.eventdispatcher`).

## [1.8.7]

### Fixed

- Canceled stale viewport renderer activation while closing or opening stages to prevent startup timeouts during project loading.

## [1.8.6]
### Fixed
- Deferred renderer initialization until a viewport is visible and active, canceled initialization while hidden or inactive, and restored lazy main viewport construction for standalone applications.

### Changed
- Removed redundant viewport visibility unit tests.

## [1.8.5]
### Fixed
- Routed Stage Manager frame requests to the viewport matching the requested USD context.

## [1.8.4]
### Fixed
- Retried supported viewport initialization once and surfaced terminal renderer or viewport startup failures.

## [1.8.3]
### Added
- Routed unmodified main and numpad Delete key releases from the focused viewport to the selected-asset deletion workflow.

## [1.8.2]
### Fixed
- Kept the Properties pane at least 240 pixels wide when dragging the viewport splitter.

## [1.8.1]
### Fixed
- Improved the Teleport viewport toolbar tooltip to distinguish center-button teleport from mouse-cursor hotkey teleport.
- Allowed embedded viewport panels to request a fresh widget while keeping default context-level viewport reuse.

## [1.8.0]
### Fixed
- Reused the registered viewport instance for an existing context so active viewport lookups and hotkeys do not target a stale viewport.
- Imported the viewport app window dependency at module load instead of through lazy scroll-event imports.
- Kept standalone extension tests from creating Kit's stock viewport windows before the shared viewport instance starts.
- Skipped Kit's stock viewport stats layer and kept Camera Speed popup animations primed so the RTX Remix HUD does not duplicate or disappear on Kit SDK 110.

### Changed
- Selected the HdRemix renderer after the shared viewport has a stable render product, camera, and viewport handle on Kit SDK 110.
- Updated extension metadata for Kit SDK 110 compatibility.

## [1.7.4]
### Fixed
- Kept plain viewport focus on the capture game camera while redirecting mutating navigation, zoom, and frame/focus actions to the perspective camera, canceling safely if the redirect fails

## [1.7.3]
### Fixed
- Fixed scroll-wheel zoom distance not scaling with Camera Speed setting in the viewport
- Added unit tests for scroll-wheel zoom camera-speed scaling in ViewportEventDelegate

## [1.7.2]
### Fixed
- Routed mouse-wheel camera zoom through the local wrapped camera manipulator so interactive USD notice coalescing also covers scroll zoom

## [1.7.1]
### Changed
- Removed unused `query_name` parameter from `viewport_api_request_query_hdremix` call

## [1.7.0]
### Changed
- REMIX-1088: Camera speed entry now uses `ui.FloatDrag` with drag-to-scrub support (step 0.1, min 0.0)

## [1.6.5]
### Changed
- Applied new lint rules

## [1.6.4]
### Changed
- Modernize python style and enable more ruff checks

## [1.6.3]
### Changed
- Switched to ruff for linting and formatting

## [1.6.2]
### Changed
- Updated WorkspaceWidget interface to call super().show() for proper visibility tracking

## [1.6.1]
### Added
- Added WorkspaceWidget interface implementation for lifecycle compatibility

## [1.6.0]
### Added
- Added workspace integration for dockable viewport window

### Changed
- Refactored hotkey subscription to extension level for better lifecycle management
- Updated test configuration to exclude render product warnings

## [1.5.0]
## Changed
- Added particle gizmo layer

## [1.4.1]
## Fixed
- NoneType error when changing viewport camera speed using the mouse scroll wheel

## [1.4.0]
## Changed
- Grab updates from omni.kit.viewport.window changes

## [1.3.1]
## Fixed
- Fixed Test assets to large to work without LFS

## [1.3.0]
## Changed
- Update the documentation for Pydantic V2 compatbility

## [1.2.11]
## Changed
- Update variables and resource locations for extension testing matrix (ETM) compliance

## [1.2.10]
## Changed
- Update to Kit 106.5

## [1.2.9]
### Fixed
- Fixed tests flakiness

## [1.2.8] - 2024-07-17
### Changed
- Updated test file path

## [1.2.7]
### Changed
- Changed repo link

## [1.2.6]
### Added
- Add light manipulator layer

### Fixed
- Expose `get_active_viewport` in modules root
- Fix bug with `find_viewport_layer`

## [1.2.5]
### Changed
- Update to Kit 106

## [1.2.4]
### Fixed
- Fix Teleport tool to act on prototype relative to current instance's world position.

## [1.2.3]
### Changed
- Set Apache 2 license headers

## [1.2.2] - 2024-03-13
### Changed
- Moved e2e test to its own directory

## [1.2.1] - 2024-03-05
### Changed
- Changed the merge config reference for the mdl path for tests
- Now the `.kit` within `trex.app.resources` is referenced

## [1.2.0] - 2023-12-11
### Added
- Expose `get_viewport_api()`
- New "Teleport" Tool (Ctrl+T or Toolbar button)

## [1.1.0] - 2023-12-11
### Changed
- Expose viewport layer instances
- Remove legacy light gizmo

## [1.0.1] - 2023-11-29
### Changed
- Shared viewport will be deactivated until clicked on
- Only one shared viewport will be active at a time in order to be compliant with hydra render delegate (OM-114082)

## [1.0.0]
### Added
- Created
- Added a scatter brush E2E test that paints two strokes, waits for the brush to finish merging the first into its instancer, and undoes both back to the replacement layer it started from.
