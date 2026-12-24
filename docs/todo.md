# Exhale to-do list

- [ ] **Segmentation and training (first priority)** — Rework the Segmentation
  interface so training fits naturally into the workflow of reviewing masks
  and running segmentation with a trained model.
- [ ] **Cluster morphology** — Review which measurements belong in the dialog
  and how it uses data from later analysis tabs. Make the data sources clear
  and align the dialog with the rest of the analysis interface.
- [x] **Element maps → Images** — Add a “Show images from all samples” toggle
  so figures for a paper or presentation can be reviewed together.
- [ ] **Composed images** — Add a layout with an overview and several enlarged
  detail panels. Mark each source region with a rectangle on the overview
  and connect it to the corresponding detail panel with lines.
- [ ] **Help → Manual** — Write and generate a user manual and link it from
  the Help menu. If the generated manual is small enough, bundle it with each
  release so it matches the installed version and works offline.
- [x] **Plot controls** — Share top-right controls with translucent frames for fit, plot
  export and matrix copying.
- [x] **Napari publication export** — Export the visible area in Element
  clusters and Segmentation with shared scale-bar controls.
- [x] **Element maps publication export** — Reuse the publication dialog for
  single maps and composed images. Keep project defaults and individual
  settings for composed images.
- [ ] **Matrix plot export** — Limit the width of the font size spin box. Investigate grouping
  fonts by family and placing a style chooser next to the size. Check how
  Qt reports variants such as Semibold and Italic on each platform. Preserve
  the selected style in export settings and use it for measurement and drawing.
- [ ] **Copy as displayed** — Consider a separate command for copying table
  values with the formatting shown on screen. Keep full precision as the
  default for spreadsheet use.
- [ ] **Element scatter — block-shuffle test** — Evaluate whether shuffling
  whole blocks provides a useful null model for element colocalization.
  Check sensitivity to block size and whether shared tissue boundaries alone
  can produce small p-values. Consider restricting shuffles to tissue regions.
