# Exhale development conventions

This document describes the conventions and invariants for work on Exhale.

## Repository layout

Application code is in `exhale/`, with `exhale/__main__.py` as the main entry
point. Widget-independent project, channel, source, and settings models are
grouped in `exhale/data/`. Image composition, display, and image-specific
controls are grouped in `exhale/imaging/`. Analysis execution, persistence,
and result visualization are grouped in `exhale/analysis/`. Saved-project
persistence, lifecycle policy, and project controls are grouped in
`exhale/project/`. The imported numerical implementation remains in
`exhale/xrf_refcopy/`.
Tests are in `tests/`.

Feature controllers own their mutable UI state, including selections, workers,
threads, and derived views. `MainWindow` coordinates application-wide signals,
while controllers communicate through their public interfaces.

Source-file selection, opening, removal, and relocation belong to
`SourceManager`. Project-directory creation, loading, and saving belong to
`ProjectManager`. Actions and callers connect directly to the manager responsible
for each workflow.

Bundled icons, Qt Designer files, and model data belong in
`exhale/resources/`. Packaging files belong in `packaging/`, and release
automation is in `.github/workflows/`.

Editable and generative artwork sources are stored in `artwork/`.
Application-ready runtime images are stored in `exhale/resources/`, while generated
platform containers such as the current `.ico` and `.icns` files are stored in
`packaging/icons/`. The retained artwork
layout and XRF generation procedure are described in
[`code-overview.md`](code-overview.md) and
`artwork/generate/xrf_cells_x_imagegen_prompt.md`.

## Python style and tooling

Exhale supports Python 3.11 through 3.13. Hand-written Python uses four-space
indentation, `snake_case` for functions, variables, and modules, and
`PascalCase` for classes. Keep imports at the top of a module. Use a
100-character line length, double-quoted strings, and trailing commas in
multiline constructs.

Ruff is the formatter and style checker. Its formatting decisions take
precedence over manual line arrangement unless they cause a clear readability
problem. Review fixes by rule, keep mechanical changes separate from semantic
changes, and limit suppressions to the narrowest practical scope. Explain
non-obvious suppressions.

Run read-only checks from the repository root with:

```bash
python -m ruff format --check .
python -m ruff check .
```

Both commands must pass before handing off a code change. They operate on the
maintained Python source in the repository; generated `*_ui.py` modules are
excluded by `.ruff.toml`.

To apply formatting after reviewing its scope, run `python -m ruff format .`.
Ruff can apply individually reviewed lint fixes with `python -m ruff check
--fix --select RULE .`.

The lint policy covers Python errors and warnings, unused names, import ordering,
common bugs, supported syntax modernization, obsolete suppression comments, and
the preview `E30x` structural blank-line rules. Additional rules are adopted when
they address a demonstrated problem in this codebase.

Unicode in strings and tuple concatenation for immutable JSON paths are
intentional, so the Ruff configuration excludes the ambiguous-Unicode (`RUF001`)
and collection-literal-concatenation (`RUF005`) rules.

The repository-local `.ruff.toml` is authoritative. Keep its target version,
generated-file exclusions, and selected rules consistent with this document.

## Documentation

[`architecture.md`](architecture.md) describes durable component boundaries
and ownership. [`code-overview.md`](code-overview.md) lists every maintained
source module and its responsibility. Update both documents in the same change
when modules are added, removed, renamed, or given substantially different
responsibilities.

Every maintained Python module needs a module docstring which states its role.
Major models,
controllers, workers, reusable widgets, and public functions need concise
docstrings describing their contract. Document private helpers when their
state changes, constraints, error behavior, or relationship to another
component is not apparent from the signature and immediate context. Trivial
accessors, direct signal forwarders, and ordinary Qt overrides do not need
ceremonial docstrings.

Use concise PEP 257 summaries. Type annotations provide the type documentation.
Add parameter, return-value, exception, ownership, mutation, or callback details
when they convey information not evident from the signature. Comments explain
reasons, invariants, and external constraints.

For generated `*_ui.py` modules, document the corresponding Designer file or
controller.

## Error handling

Do not silently disable functionality, hide failures, or substitute different
behavior after an error. Explain the failure and its consequences, retain the
original error details, and require an explicit user choice before continuing
with reduced functionality. A status-bar message or disabled control alone is
not sufficient notification.

## Scope of changes

Prefer small, local changes over architectural rewrites. Preserve existing
behavior unless the task requires otherwise, and keep refactoring related to
the task at hand. Keep user-facing text clear. Treat resource paths as part of
the packaged application interface.

Use the simplest UI rule that implements the requested behavior. Do not add
special cases, inferred layout policies, or novel interactions without first
establishing that they are needed.

Resolve open design questions before adding GUI controls, terminology, workflows,
or automatic behavior. Preserve standard widget behavior, including focus,
selection, and item position, unless a feature requires otherwise. Show changing
user data in its own field or in the content view rather than building long labels
from headings, separators, and values.

Write interface help for a reader who knows the application's task but has not
read the development conversation. Explain the quantities and assumptions the
reader needs to interpret results. Do not include references to abandoned
designs, implementation details, or qualifications whose relevance exists only
in chat history. Describe spatial restrictions in terms of the visible data,
rather than array or mask operations. Retain the methodological information
needed to reproduce calculations, expressed in the reader's terms.

## Qt and generated code

Access Qt through `qtpy` so the application remains independent of a specific
Qt binding.
Keep simple components platform-independent and controlled by the application
style. Platform-specific rendering belongs in style classes, not component
branches. Custom drawing requires a concrete functional reason, such as visible
splitter grips or data color swatches; it must preserve shared interaction rules.

The packaged binding is PyQt6 (Qt 6.7 or newer), required by Napari 0.10.
On Windows, native widget drawing must use the same color scheme as the palette.
Qt 6.8+ supports the application color-scheme override. On Windows 11, use
the native Win32/UXTheme style and its full platform palette for Light, and the
Windows 11 style for Dark. Apply real Qt style changes so native caches, frames
and layouts stay in sync; do not patch individual palette colors. Qt 6.7 uses Fusion for explicit light/dark palettes. Returning to System
clears palette overrides instead of installing a style's `standardPalette()`,
which can differ from the active platform theme. Fusion's standard palette can
itself be dark and must not be used as an unconditional light palette.
The launcher and dependency-trial tool default `QT_API` to `pyqt6` so older
bindings left in a development environment are not selected accidentally.
When running pytest directly in such an environment, use `QT_API=pyqt6`.

Establish sorting and grouping when a list or selector is populated, then keep
item positions stable while the user selects, checks, activates, or edits items.
Use `ItemTreeWidget` and `QTreeWidgetItem` for flat lists and hierarchical views
so their native construction stays consistent. Multi-column views show headers;
flat lists hide them. Flat lists omit the branch gutter; hierarchical views
explicitly enable root decoration. Leave row spacing, indentation metrics,
decorations and selection drawing to Qt. Project and sample element checks share `IconCheckDelegate` for
semantic SVG glyphs and check interaction, using native indicator metrics.
Embedded controls and explicit group dividers may require additional space.

Splitter drawing preserves the containing background on all platforms and styles.
Main content splitters use an 8-pixel handle width, as established on the
Project data and Element maps tabs. This provides the extra space needed for a
splitter without changing the normal margins around its panes. Embedded canvas
or viewer widgets that must align with adjacent pane contents should use zero
internal layout margins; keep the tab's normal outer margins intact.
After adding, removing, or replacing a container widget, inspect all four edges
of the affected panes at normal display scale. Each pane should retain the
application's normal outer margin without acquiring a second margin or frame.
Replacing a framed container should preserve the spacing around it. Compare
alignment with adjacent panes as well as the layout property values.

Files in `exhale/resources/ui/` are the Qt Designer sources for the generated
`exhale/*_ui.py` modules. Make UI changes in the corresponding `.ui` file and
regenerate the Python modules with:

```bash
./run_exhale.py --recompile-only
```

This recompiles every UI Python module and exits without starting the application.
The regeneration code in `exhale.__main__._recompile_ui` rewrites generated
binding-specific imports to use `qtpy`.

Keep static tooltip text in `exhale/tooltips.py`, grouped by its owning window
or dialog, and apply catalogue entries by stable Qt object name so stale names
fail during setup. Tooltips which depend on
runtime state may remain beside the behavior which updates them, while their
static text variants should still be defined in the catalogue.

## Data model invariants

`ElementRef` is the stable identity for selectable source data and replaces raw
`(filename, dataset_path)` identity tuples.

An image slot normally refers to its sample's `ElementSettings`, so edits
to sample settings propagate to images using them. An image-local override
is an explicit copy recorded in `ImageSettings.element_overrides`; changes to
that copy remain local to the image. Code handling image elements preserves
this distinction and the corresponding channel key.

`ProjectData` owns all saved project objects, including composed-image
settings. Persistence code operates exclusively on that model. After a model has
been loaded, project lifecycle controllers refresh the interface and coordinate
its selections and signals.

Downstream computations that use segmentation must retain a `SegmentationReference`
with their output, including its post-processing settings. Compare it with the
consumer's chosen input to determine whether output is outdated; do not infer the
input from whichever mask is currently displayed. Resolve the recorded revision
without substituting another mask, and never silently recompute stored output.
The current element clustering does not consume segmentation.
Clustering results belong to a sample/method pair. Options are project-wide
for each method, including the minimum cluster size. A batch captures the
method options for its runs.
Run/view method selection is separate from the project-wide downstream method.
Run and Batch capture all
effective enabled sample elements; display selection does not select inputs.
Publish only successfully saved results, retain completed batch jobs on Stop,
and never change the user's selected sample when another job completes.

Manual and corrected masks keep a stable candidate ID across accepted edits;
their revision ID changes. Only the first correction of a prediction creates a
separate chooser entry. Old references retain their own IDs without archiving
old pixel arrays. Snapshot cleanup must preserve files required by live state,
saved projects and recovery manifests, and must stop if those references cannot
be read reliably.

## Output permissions and atomic publication

Create permanent output files and directories with normal creation permissions
(files 0666, directories 0777, reduced by the process umask or inherited default
ACL). Do not change the process umask or force permissions with chmod. For atomic
publication, use `exhale.fileio` to reserve unpredictable sibling staging paths
with exclusive creation, then rename or replace only after writing succeeds.
Clean up unpublished staging data on failure.

Do not publish `NamedTemporaryFile` or `TemporaryDirectory` objects directly:
their private 0600/0700 permissions survive renaming and prevent normal sharing.
Those helpers remain appropriate for genuinely temporary, private scratch data.
Permission tests must cover both umask and inherited default ACL behavior where
supported, as well as failure cleanup. Existing restrictive outputs are not
retroactively changed.

## Running and testing

Run commands from the repository root. The usual entry points are:

```bash
python run_exhale.py
./run_exhale.py --help
./run_exhale.py --startup-check
python -m pytest
```

The startup check constructs `MainWindow` without creating the OpenGL canvas,
imports the Napari integration and segmentation backends, verifies the DINOv3
constructor, reports
the runtime versions used by the About dialog, and exits without showing the
main window. The manually dispatched **Windows startup check** workflow runs it
from the installed package for each backend selection. Installer CI runs the same
check explicitly through the installed native launcher after setup. User
installation, repair and updates do not run it.

Every change should at least pass `./run_exhale.py --help` and focused tests for
the affected code. Add tests under `tests/`, named `test_<feature>.py`, when a
behavior can be tested non-interactively.

GUI changes also require interactive testing with representative data. A
successful application startup does not validate the changed workflow.

## Application updates

Application updates are separate from dependency trials. A normal desktop GUI
launch checks PyPI at most daily, with a persistent opt-out in Settings and a
manual Check now button. Supported native launchers and recognised Linux
`uv tool` environments offer installation where writable by the current user.
Source checkouts and ordinary virtualenvs are not modified. For Linux uv tools,
the registered launcher and original uv receipt
are rechecked before upgrading; uv retains extras, additional requirements and
version constraints.

The copied helper under `~/.local/share/Exhale/updates/update-*` (or the XDG data
directory) waits for application process exit, acquires the exclusive installation
lock, runs `uv tool upgrade exhale-xrf`, verifies the offered version was reached,
and reopens Exhale. Logs and result
records stay in that directory; the next launch reports the result. A failed
update is reported without claiming rollback: this uses uv's tool upgrade, not
the native installers' staged environments. Shared locks protect other running
instances using this update-aware launcher.

Native Windows/macOS launchers pass `EXHALE_NATIVE_INSTALLATION` with protocol
version 1, their private runtime root and a per-launch token. Exhale validates it
against its interpreter and installed record. After normal save/quit, it writes
an update request. The waiting parent consumes it after process exit, retains
its setup lock, and installs the requested PyPI version in a new environment with
the current backend selection. Lightweight version and launcher-compatibility
metadata checks precede activation. Install, repair and update operations do not
start Exhale or import its GUI or neural backends. Application startup tests run
explicitly in CI before release.
A failed preparation leaves the old environment active. The parent saves the
result and log path before reopening Exhale. Windows result records are under
`%LOCALAPPDATA%/Exhale/updates`; Mac uses its normal per-user data directory.

The installed record's `wheel` remains the bundled installer baseline; `version`
records the package version installed by application update. This allows the
existing Mac bundle to launch a newer runtime. Replacing the Mac app with a new
bundle still triggers its normal setup, and rerunning an installer installs its
bundled release. Updating the native launcher, bundled uv or setup resources
requires a new installer/app. Changing selected extras remains separate work.

`packaging/test_runtime_updates.py` runs from both native build jobs. It builds
two temporary versions, calls `--update-runtime VERSION --update-wheel WHEEL`,
checks actual backend package presence and startup, then deliberately requests
a mismatched version and checks that the installed record and working runtime
survive. `--update-wheel` is the local-wheel test path; normal GUI requests obtain
the exact version from PyPI. macOS also exposes `--startup-check` through the
native launcher. Workflow artifacts retain update diagnostics on failure.

`tests/test_updates.py` exercises release filtering, installation identity,
ownership, receipt changes, concurrent-instance exclusion and the copied helper
using fake executables, without installing Exhale or accessing the network.
`tests/test_update_controller.py` covers cadence, preferences and cancelled quits.
`tests/test_native_updates.py` covers native identity and request handoff. Mac
runtime tests and Windows launcher self-tests cover parent-side request handling,
restart and failed-update recovery. Actual C#/Swift compilation and native uv
integration require the GitHub runners. Interactive notification, project-save
cancellation, confirmed update/restart and inspection of a failed update's log
still need testing with real data on each platform.

To exercise the full update locally without publishing or tagging:

```bash
python tools/try_application_update.py
```

This builds a copy of the current source as `9999.0.0+local1` and
`9999.0.1+local2`, installs the first through a localhost package index, and
offers the second through the real update workflow. It creates a fresh directory
under `.update-trials/`, with separate uv tools, launchers and application
preferences. Normal uv installations and development environments are unchanged;
uv's dependency cache is shared. No segmentation extra is installed by default.
Use repeatable options such as `--extra stardist --extra monai` to include them.
Cellpose also receives the pinned DINOv3 requirements.

Use the notification, or Settings → Check now, to test cancelling and applying
the update. Keep the terminal open until the upgraded application has restarted.
Then close the trial application and press Ctrl+C to stop the server. The trial
directory, application log and helper logs under its `data/Exhale/updates/`
are retained; remove that directory when finished. Test versions are deliberately
conspicuous and are not written to the checkout or published.

The trial sets `EXHALE_UPDATE_TEST_URL` to a loopback HTTP release-metadata
endpoint. Normal launches continue using PyPI. The local package index serves
only Exhale; uv obtains normal dependencies from its usual package index. The
second wheel becomes visible only after installation of the first finishes.

## Trying dependency updates on Linux

Run `python tools/try_dependency_updates.py` from the normal development
Python environment, with uv available on PATH. It creates a fresh environment
under `.dependency-trials/`, using the current Python interpreter, and installs
the latest compatible stable runtime dependencies without Exhale's version
bounds. Upstream dependency requirements still apply. Documented exceptions in
`[tool.dependency-trial.keep]` retain their declared requirements; the pinned
DINOv3 source in `requirements-cellpose.txt` is also retained.

The tool records the requested requirements and exact installed versions in the
trial directory, runs Ruff, the startup check and pytest, then launches the GUI
for manual testing if all checks pass. Automated checks use Qt's offscreen
platform; the GUI uses the normal display. Choose `--backends none|stardist|cellpose|monai|smp|both` for a new trial (default: both).
The Cellpose/PyTorch track and default include MONAI U-Net and SMP U-Net; `smp`
selects the SMP track, while `monai`
selects only that backend. Only Cellpose trials install the DINOv3 requirements file.
Use `--no-gui` for automated checks
alone. The checkout is run directly, so source changes are available immediately.
Use `--environment PATH` to rerun checks and launch an existing trial without
reinstalling its dependencies. The environment can also be used directly through
`PATH/bin/python run_exhale.py`.

For work with Codex, ask it to run a dependency trial, inspect failures, and make
any needed source changes. After manual testing, ask it to update the Linux
requirements in `pyproject.toml` using the recorded versions. These metadata
changes are reviewed separately; the tool does not accept updates automatically.
For conventional major.minor.patch releases, testing 1.2.3 normally establishes
`>=1.2.3,<1.3`; packages with different version conventions need individual bounds.

## Compatibility during development

Saved projects use a current writer and a structurally tolerant reader. Unknown
fields are ignored, absent nonessential fields use their current defaults, and
independent objects such as images or analysis results may be skipped when the
rest of the project remains usable.

The project format identifier and the core sample/asset structure remain
mandatory. Files written by a newer project version are rejected because their
semantics are unknown. Older versions are loaded directly with the current
structural reader. Recoverable problems are reported together after loading. A
project is marked dirty when defaults or omissions make its current state differ
from the file, so the next save writes the current format.

When an internal format changes, update the writer, reader, and tests together.
Use field defaults and independent-object failure handling for development
formats. Explicit migrations are reserved for established compatibility
requirements.

## Git and releases

Routine development takes place on `main`; a separate development branch is
not required. Commits are useful checkpoints, and `main` need not always
correspond to a released version. Use short, imperative, sentence-case commit
subjects, such as `Minor cleanup` or `Element name edit propagates`.

Stable releases are made with:

```bash
./version_bump.sh major|minor|patch
```

The script creates and pushes a release commit and tag. The tag starts the
GitHub workflow that publishes to PyPI and builds the Windows and macOS
artifacts. It is the final step when intentionally creating a release.


## Trained-model distribution

The Cellpose 3 training command reads the reviewed masks from a saved project
and writes `model.pt` and `training.json` in a new directory.

```bash
python -m exhale.analysis.cellpose3_training /path/to/project.xhp /path/to/training-run
```

It uses the verified distributed Cellpose 3 weights by default. Pass
`--base-checkpoint /path/to/weights.pt` to use an existing local checkpoint.
Training runs on CPU. `--epochs 1` runs a short compatibility check. When
there are at least two reviewed samples, the default reserves at least one
whole sample for validation. Use `--validation-count` to choose the count.

All segmentation weights are GitHub release assets, independently versioned
from Exhale releases. Software version lookup matches only `v[0-9]*` tags, so
model-release tags cannot become application versions. `exhale/analysis/model_store.py` records the exact URL,
expected byte size and SHA-256. Models are fetched only when needed for a run;
Only small architecture/default metadata remain bundled. User-selected model storage belongs
to application settings, never project state.

The first Cellpose asset is prepared for release tag `models-v1` in the existing
`ctroein/exhale` repository. Prepare it without installing Exhale or publishing:

```bash
python tools/prepare_model_release.py /path/to/nuclei_cellpose /path/to/release-assets
```

The command checks the source contents and creates the model asset, a `.sha256`
file, JSON metadata and the DINOv3 license under `cellpose-dino-xrf/1/` in the destination. The release
asset must retain its basename `cellpose-dino-xrf-v1.pt`. Publication is a separate,
explicitly authorized operation; the configured public URL returns HTTP 404 until
that release asset is published. Changing trained weights requires a new model
version, checksum and versioned asset URL rather than silently replacing a file.

Cellpose 3 runs Tom's XRF checkpoint on the CPU with the Cellpose 3.1.1.2
inference modules in `exhale/analysis/_cellpose3`. These upstream modules
have their own package namespace and share the PyTorch runtime from the
Cellpose extra. Keep the upstream license in `exhale/resources/licenses`.
Cellpose 4 (DINO) retains the saved method ID `cellpose`.

Prepare Tom's checkpoint for the same model release:

```bash
python tools/prepare_model_release.py --method cellpose3 /path/to/xrf_nuclei /path/to/release-assets
```

Upload the prepared `cellpose3-xrf-v1.pt` to `models-v1` to enable downloads.

SMP U-Net ResNet18 uses the same model-store release and verification flow:

```bash
python tools/prepare_model_release.py --method smp /path/to/smp_resnet18_best.pt /path/to/release-assets
```

This prepares `smp-unet-resnet18-xrf/1/smp-unet-resnet18-xrf-v1.pt` (49,958,075 bytes),
its checksum and catalogue metadata. Publish those three files as assets of
`models-v1`, retaining their basenames. Until publication, use the prepared
release-assets directory as the model directory in Settings for local runs.
The SMP checkpoint already contains the trained encoder; no ImageNet download
or training data is needed. SMP defaults to full-range normalization without
percentile clipping. Keep its three-channel repetition, ImageNet mean/std,
256-pixel tiles, Gaussian logit blending and instance conversion consistent
with `test_smp.py` and `train_smp.py` in the supplied training code.

StarDist (5,771,480 bytes) and MONAI U-Net (1,631,368 bytes) use the same flow.
Prepare their source weights with `--method stardist` and `--method monai`,
respectively. Upload each checkpoint, checksum and JSON sidecar to the same
`models-v1` release. Their asset basenames are
`stardist-2d-versatile-fluo-v1.h5` and `monai-unet-xrf-v1.pt`.
StarDist config/default-threshold JSON and MONAI metadata remain in the application;
no neural weights are included in the wheel. StarDist restores its architecture
from config and loads the cached weights directly into its Keras model, because
CSBDeep suppresses its model-folder load wrapper when `basedir=None`.
Its provenance digest still covers config, default thresholds and weights.

Source and installed applications share the same cache layout and validation.
Transfer tests use a local HTTP server to cover truncated responses, checksum
failures, cancellation and offline reuse without requiring public release assets.


## Segmentation dependencies and installers

`pyproject.toml` provides `stardist` (TensorFlow), `cellpose` (PyTorch,
TorchVision and Cellpose 4.2.1.1), standalone `monai` (PyTorch and MONAI), and `smp` (PyTorch, TorchVision,
MONAI and segmentation-models-pytorch) extras. The base application needs no neural backend. Native installers'
existing PyTorch/Cellpose selection installs `cellpose`, `monai` and `smp` extras;
there is no additional installer choice. Recommend all three extras together for
source/pip users, while retaining their independent installation choices. DINOv3 is supplied through `requirements-cellpose.txt`, pinned to an
upstream source commit and archive SHA-256 because it is not published on PyPI.
For pip installation, pass that requirements file alongside `exhale-xrf`; for
a source checkout, install the file into the existing development environment.
The URL in the README lets pip retrieve it directly from this repository.

Native installers and Windows startup-check workflows use the same requirements
file when Cellpose is selected. Dependency wheels supply their own resource data
and metadata. All trained weights stay in the model store and are not bundled
with the executable. MONAI U-Net's architecture/integrity metadata remain
under `resources/models/monai_unet/`. Its adapter loads the residual
U-Net lazily with strict weights-only loading and uses CUDA when available,
otherwise CPU. Keep its inference preprocessing, tile blending and watershed
consistent with the supplied training/prediction code; verify on original-size
odd and small inputs and check cancellation between tiles. Saved results retain
the model-content hash and exact inference options.
The startup check validates installed backends, rejects partial installations,
and skips absent backends. For Cellpose it verifies that its DINOv3 constructor
is available without loading or downloading any trained model.

The DINOv3 license is included under `exhale/resources/licenses/` and copied beside
the model release asset by `prepare_model_release.py`; publish it with that asset.
Third-party dependencies retain their own licenses, independently of Exhale's MIT
license. The old combined XRF processing and StarDist callers are removed; the
legacy containers remain only for clustering data and saved region tables.


## macOS setup application

`packaging/macos/build.py` builds an AppKit launcher from `Launcher.swift` and
packages it as an architecture-specific DMG. It includes the locally built EXHALE
wheel, the pinned DINOv3 requirements file, and uv 0.13.7. The builder checks the
uv archive against its upstream SHA-256 file. It uses ad-hoc code signing only;
there is no Developer ID or notarization and no signing secrets are needed.

The launcher targets macOS 13+. Dependency wheels may require a newer system;
current PyTorch wheels require macOS 14+ and Apple Silicon. Intel setup disables
Cellpose rather than attempting to install an unsupported PyTorch release.

On a Mac with Xcode command line tools, build with:

```bash
python -m build --wheel
python packaging/macos/build.py --wheel dist/exhale_xrf-VERSION-py3-none-any.whl
```

The output is `dist/EXHALE.app` and `dist/exhale-macos-ARCH.dmg`. Use a clean output
folder for each build. The user copies the app from the DMG into Applications.
The native launcher starts the bundled `runtime.py` using a private uv-managed
Python 3.12. Setup installs the bundled wheel with the selected extras in a new
private environment, reads package compatibility metadata, then atomically switches its launch
record. Failed installations retain the old environment. Setup and launch hold
an exclusive lock; setup cannot replace or remove an environment in use.
Python, environments and cached downloads belong under
`~/Library/Application Support/EXHALE/runtime`; no shell configuration or shared
uv tools are changed. Downloaded model storage and project files are independent.

Hold Option at launch, or pass `--setup`, to show configuration and runtime
removal. Replacing the app triggers setup when the bundled wheel changes.
The setup app offers backend choices again using the previous selection.
Normal launches use the saved environment without resolving or upgrading packages.

GitHub Actions builds on both Apple Silicon and Intel runners. Its headless
entry point runs the same setup driver as the GUI; CI invokes startup checks separately:

```bash
EXHALE_SETUP_HOME=/tmp/exhale-mac-test dist/EXHALE.app/Contents/MacOS/EXHALE --setup-check none
```

Use `stardist`, `cellpose`, or `both` instead of `none` for backend checks, subject
to architecture support. `EXHALE_SETUP_HOME` isolates test installations from user
state. The normal workflow tests base setup and the supported backends from the
packaged DMG before uploading it; manual `macos` builds need no release tag.
Linux tests cover backend selection, rollback, runtime ownership and locking.
The native Swift build and actual dependency installation require a Mac runner.
Interactive testing still needs to cover first launch from a downloaded DMG,
backend selection, launching with representative data, repair/update and removal.
Gatekeeper behavior must be checked on a real download, not inferred from CI.


## Windows uv installer

The Start menu's **EXHALE Setup** entry invokes the installed launcher's
`--setup` window. It restores the `backends` choice from `runtime/installed.json`
and uses bundled uv to build a replacement environment for that selection.
`--configure-backends none|stardist|cellpose|both` provides the same operation
without the selection window. Both paths hold the runtime lock, pin the installed
application version, check package metadata, and activate only after dependency
installation succeeds. Neither path runs application startup checks.
Legacy records recover the application version from the bundled wheel filename;
records from application updates carry an explicit `version`. Reconfiguration
after an update fetches that exact version instead of reinstalling the older
bundled wheel. The grouped PyTorch choice remains Cellpose, MONAI and SMP.

Windows space estimates are measured for all four selections by
`packaging/windows/measure_space.py`. Run it with `--uv`, `--wheel`, `--work`
(a new measurement directory) and `--output packaging/windows/space-estimates.json`.
It installs dependency packages without importing them or fetching model weights.
The report records private Python and environment sizes. Its free-space allowance
adds a full environment-sized cache copy and a ten percent working margin,
rounded up to 100 MiB. This reserves additional room while an old environment
remains on disk during updates. The builder maps these values to Inno component
space requirements, counting the grouped PyTorch stack once. The Ready page
also reports runtime footprint and separate first-use model downloads.
CI records fresh measurements in the installer test artifacts; update the checked-in
report when dependency versions materially change.

Interactive Windows uninstall offers to remove downloaded models, defaulting to
No, when managed model folders exist. The launcher reads the configured model
directory from QSettings' registry entry, falling back to the per-user default.
It removes only the managed model-ID subdirectories listed in `setup.json`;
other files in a shared or custom model location remain. Silent uninstall
preserves models unless explicitly given `/REMOVEMODELS=1`.

Native launcher/setup versions identify the release which built the native
component and remain independent of application updates. The Windows builder
embeds the version in the executable; the Mac builder records it in the app's
setup configuration. Both pass it to the app and package metadata checks, print
it in operation logs, and display it in setup. About reads the parent launcher's
descriptor. Older launchers report an unknown version in About and compare as
version zero for compatibility.

`exhale/launcher_requirements.json` declares minimum Windows and Mac launcher
versions for each application release. Zero retains compatibility with existing
installations. Raise the relevant minimum when a release needs new native
behavior. Release checks fetch this file from the target `vVERSION` tag before
offering Update now; releases without the file have no minimum. A failed metadata
check directs users to the installer. Candidate metadata checks enforce the
packaged requirement before activation, and ordinary native launches check it
again. Source and Linux uv installations have no native launcher requirement.

The application-wide **Use software OpenGL** preference is read before creating
`QApplication` or any OpenGL context and takes effect after restarting Exhale.
It is available on Windows and Linux; Linux requests Mesa software rendering
through `LIBGL_ALWAYS_SOFTWARE`. Exhale does not provide this switch on macOS.
Viewer initialization failures open a dialog with Quit selected initially.
The user can explicitly continue without segmentation and clustering for that
session, or save the software-rendering preference and restart. Native launchers
advertise restart support and handle a token-validated restart request after the
application exits, preserving the original arguments and runtime lock. Source and
uv runs relaunch through the current Python interpreter. Older native launchers
without restart support require a manual restart.
Continuing leaves a persistent warning with access to the original error details.
The software option is unavailable if software rendering already failed.

On Windows, `--software-opengl` or `QT_OPENGL=software` can override rendering
for one launch during troubleshooting. The installer creates the normal Exhale
shortcuts and removes obsolete dedicated software-rendering shortcuts on upgrade.
Rendering selection belongs to the application. Exhale uses Qt's bundled
`opengl32sw.dll` for both Qt contexts and the PyOpenGL and VisPy calls used by
Napari. The headless startup check skips the viewer. To verify software
rendering, open the Analysis tab and display an image.

`packaging/win_build.py` builds an Inno Setup installer from a local EXHALE wheel,
a checksum-verified uv 0.13.7 executable and the native C# launcher in
`packaging/windows/Launcher.cs`. Building needs Windows, the .NET Framework C#
compiler included with Windows, and Inno Setup 6. Use a clean payload directory:

```powershell
python -m build --wheel
python packaging/win_build.py --wheel dist/exhale_xrf-VERSION-py3-none-any.whl
```

Pass `--iscc PATH` if ISCC.exe is not discoverable. The builder runs the launcher's
self-tests before compiling `packaging/exhale.iss`. Those tests include deletion
of a tree with paths longer than 300 characters: TensorFlow headers exceed the
legacy Windows path limit. The launcher enables modern .NET path handling and
uses extended paths for deletion without changing system policy. Cleanup visits
entries individually and reports the failing path, operation, attributes and
HRESULT. It removes junctions without traversing their targets. Native self-tests
check junction target preservation and diagnostics for a locked file as well as
long paths. Runtime packages are downloaded
on the target machine, rather than bundled into the installer. Python 3.11 is
used because Windows StarDist retains TensorFlow 2.15. The installer requires
64-bit-compatible Windows 10 or later and installs per-user without elevation.
No system Python, uv installation, shell edits or PowerShell policy changes are
needed. Default installation is under `%LOCALAPPDATA%/Programs/Exhale`.

Inno's component page selects StarDist, Cellpose, both or neither. Before copying
launcher files, `PrepareToInstall` extracts the bundled payload to a temporary
directory and calls `--prepare-install`. The launcher uses uv to build
a new environment in `{app}/runtime/env-UUID` and records it as pending after
dependency installation succeeds. CI runs `--startup-check` after setup.
The installer sets `RedirectionGuard=no` because uv inherits the process
mitigation during this per-user setup and can fail to open redirected paths.
`--activate-install` atomically publishes the pending record
after files are copied. Failed/cancelled preparation discards pending environments,
leaving the previous installed record intact. A fresh failed installation also
cleans its unused private runtime; `runtime.log` is retained for diagnostics.
Rerunning setup updates the application and can change the selected extras.

The launcher forwards ordinary arguments to its private `python -m exhale`,
streams output to `{app}/runtime.log`, and reports launch failures.
Launch failures show a resizable, copyable dialog with the final 200 lines of
output from the failed process and the log path. Headless checks and quiet
operations report through their exit status and log without opening a dialog.
An exclusive
runtime file lock protects setup and launch; an application mutex also prevents
Inno setup/uninstall while EXHALE is running. Before removing the launcher and shortcuts, Inno calls `--remove-runtime` to
delete the private runtime using extended paths. A cleanup failure aborts
uninstallation and retains the launcher and its diagnostic log for retry. User
projects and settings remain; downloaded models are removed only when requested.
An old `_internal` directory is removed when upgrading a legacy
bundled installation.

The GitHub `windows` build runs `packaging/windows/test-installer.ps1` against the
actual installer. It installs each backend combination in a path containing
spaces, changes selections through upgrades, checks the resulting dependency
presence, runs the installed launcher with `--startup-check`, then silently
uninstalls and checks runtime removal. Logs are retained as workflow artifacts,
including on failure. The separate Windows startup-check workflow still tests
ordinary pip installations, without building an installer or creating a release.
A manual `windows` build needs no tag. Native compilation, Inno execution and
these integration checks require a Windows runner; Python tests on Linux cover
payload metadata and download integrity. Interactive Windows testing should
exercise the component page, download/error feedback, shortcuts, representative
data, changing backends and the Settings uninstall entry.

The old PyInstaller builds and hooks have been removed on all platforms. Linux
uses uv directly; macOS uses its native setup app and private uv runtime.
