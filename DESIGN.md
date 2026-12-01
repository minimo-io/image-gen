# Studio interface design

## Consistency

- Preserve established controls and visual language when adding actions; do not replace compact icon buttons with large text buttons. Use accessible labels and tooltips for icon-only controls.
- Reuse the existing theme variables, icon set, spacing, and responsive patterns. Verify layouts on narrow mobile screens as well as desktop.

## Dialogs and drawers

- All dialogs and overlay views, including the gallery viewer, animate in and out. Use `openStudioModal` and `closeStudioModal` for programmatic controls: the shared exit animation keeps the surface visible until the transition completes, including in Safari.
- Use the `studio-drawer` variant for bottom sheets on mobile. Follow the Mini apps motion: enter and exit with a subtle slide, opacity transition, and dimmed blurred backdrop. Respect reduced-motion preferences.
- Animate navigation in both directions, including child dialogs, back buttons, and browser Back for routed views. Keep the parent mounted when opening a child so dismissal restores its selection and focus. On a one-way handoff, let the outgoing dialog finish its visual transition while the next opens.

## Gallery and privacy

- Image viewing and image information are separate views. Opening information hides the image and its controls; returning restores the selected image.
- On touch devices use a double tap for temporary NSFW reveal, not a long press that conflicts with the operating system. A single tap still opens the image. Preserve password protection, temporary reveal limits, and accessible alternatives.
