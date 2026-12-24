#!/usr/bin/env python3
"""
Main entry point for the Exhale GUI.

@author: carl

"""

import os
import shutil
import sys
import traceback
from pathlib import Path

from . import (
    SHOW_SPLASH_KEY,
    application_icon_filename,
    application_name,
    application_title,
    resdir,
)

DESKTOP_ID = "io.github.ctroein.Exhale"


def _splash_text(status):
    return f"{application_title} – {status}"


def _desktop_exec_argument(value):
    """Quote one argument according to the Desktop Entry Exec field rules."""
    value = str(value)
    for character in ("\\", '"', "`", "$"):
        value = value.replace(character, "\\" + character)
    return f'"{value.replace("%", "%%")}"'


def _desktop_command():
    """Return a command which starts this particular EXHALE installation."""
    invoked = Path(sys.argv[0])
    if invoked.name == "exhale":
        if not invoked.is_absolute():
            invoked = Path(shutil.which(str(invoked)) or invoked.absolute())
        return (str(invoked),)
    if invoked.name == "run_exhale.py":
        return (sys.executable, str(invoked.resolve()))
    return (sys.executable, "-m", "exhale")


def _desktop_paths():
    """Return the per-user desktop entry and icon paths."""
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")).expanduser()
    if not data_home.is_absolute():
        raise ValueError("XDG_DATA_HOME must be an absolute path")
    return (
        data_home / "applications" / f"{DESKTOP_ID}.desktop",
        data_home / "icons" / "hicolor" / "512x512" / "apps" / f"{DESKTOP_ID}.png",
    )


def _install_desktop():
    """Register this EXHALE installation with the current user's desktop."""
    desktop_path, icon_path = _desktop_paths()
    command = " ".join(_desktop_exec_argument(part) for part in _desktop_command())
    template = resdir.joinpath("linux", f"{DESKTOP_ID}.desktop").read_text(encoding="utf-8")
    desktop_entry = template.replace("@EXEC@", f"{command} %F")

    desktop_path.parent.mkdir(parents=True, exist_ok=True)
    icon_path.parent.mkdir(parents=True, exist_ok=True)
    desktop_path.write_text(desktop_entry, encoding="utf-8")
    icon_path.write_bytes(resdir.joinpath("icons", application_icon_filename).read_bytes())
    print(f"Installed desktop entry: {desktop_path}")


def _remove_desktop():
    """Remove EXHALE's per-user desktop registration, if present."""
    desktop_path, icon_path = _desktop_paths()
    desktop_path.unlink(missing_ok=True)
    icon_path.unlink(missing_ok=True)
    print(f"Removed desktop entry: {desktop_path}")


def _recompile_ui(uipath, pypath):
    "Recompile a single UI XML file into Python"
    import io
    import re

    from qtpy import uic

    buffer = io.StringIO()
    uic.compileUi(uipath, buffer)
    clean_code = re.sub(
        r"^[ \t]*#[^\n]*(generated from|Created by:)[^\n]*\n?",
        "",
        buffer.getvalue(),
        flags=re.MULTILINE,
    )
    clean_code = re.sub(
        r"^[ \t]*from\s+(PyQt|PySide).\b(\s+import\b)",
        r"from qtpy\2",
        clean_code,
        flags=re.MULTILINE,
    )
    with open(pypath, "w", encoding="utf-8") as f:
        f.write(clean_code)


def _configure_windows_software_opengl() -> None:
    """Bind Qt, PyOpenGL and VisPy to the same software OpenGL library."""
    import ctypes

    from OpenGL import platform
    from qtpy import QtCore

    qt_bin = Path(QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.BinariesPath))
    library_path = qt_bin / "opengl32sw.dll"
    if not library_path.is_file():
        raise RuntimeError(f"Qt software OpenGL library is missing: {library_path}")
    library = ctypes.WinDLL(str(library_path))
    os.environ["QT_OPENGL_DLL"] = str(library_path)
    # VisPy's desktop backend looks up opengl32 through this ctypes loader.
    ctypes.windll.opengl32 = library
    # Build a fresh platform so its cached WGL entry points use the same DLL.
    backend = type(platform.PLATFORM)()
    backend.GL = library
    backend.install(vars(platform))


def _run_application():
    "Run the Exhale Qt application"

    os.environ.setdefault("QT_API", "pyqt6")

    import sys

    if sys.platform == "win32":
        # Fix for possible OpenGL problems on Windows
        os.environ.setdefault("QT_OPENGL", "desktop")
        os.environ.setdefault("VISPY_GL_DEBUG", "0")

    import argparse
    import signal

    signal.signal(signal.SIGINT, signal.SIG_DFL)

    has_ui_files = os.path.exists(resdir.joinpath("ui"))
    parser = argparse.ArgumentParser(
        description=(f"{application_name}: Graphical application for processing of XRF images.")
    )
    if has_ui_files:
        parser.add_argument(
            "-r", "--recompile", action="store_true", help="recompile modified UI files"
        )
        parser.add_argument(
            "-R",
            "--recompile-only",
            action="store_true",
            help="recompile all UI files and exit",
        )
    parser.add_argument(
        "-p",
        "--project",
        metavar="PATH",
        dest="project_dir",
        help="saved project directory or project.xhp file to open",
    )
    parser.add_argument(
        "--startup-check",
        action="store_true",
        help="construct the application and verify runtime imports without opening a window",
    )
    if sys.platform == "win32":
        parser.add_argument(
            "--software-opengl",
            action="store_true",
            help="render with software OpenGL for this launch",
        )
    desktop_actions = parser.add_mutually_exclusive_group()
    desktop_actions.add_argument(
        "--install-desktop",
        action="store_true",
        help="register Exhale in the current user's desktop menu and exit",
    )
    desktop_actions.add_argument(
        "--remove-desktop",
        action="store_true",
        help="remove Exhale from the current user's desktop menu and exit",
    )
    parser.add_argument("files", metavar="file", nargs="*", help="initial input files to load")
    parameters = ["project_dir", "files"]

    windowparams = {}
    parser.add_argument("--version", action="version", version=application_title)
    args = parser.parse_args()
    if sys.platform == "win32" and args.software_opengl and not args.startup_check:
        os.environ["QT_OPENGL"] = "software"
    windowparams = {k: args.__dict__[k] for k in parameters}

    if args.install_desktop or args.remove_desktop:
        if not sys.platform.startswith("linux"):
            parser.error("desktop registration is supported only on Linux")
        if args.install_desktop:
            _install_desktop()
        else:
            _remove_desktop()
        return 0

    # Rebuild UI code on the fly; useful while developing
    if has_ui_files:
        package_dir = os.path.dirname(__file__)
        ui_files = {
            "main_window": package_dir,
            "scale_bar_controls": os.path.join(package_dir, "imaging"),
            "image_settings_dialog": os.path.join(package_dir, "imaging"),
            "segmentation_options_dialog": os.path.join(package_dir, "analysis"),
            "segmentation_batch_dialog": os.path.join(package_dir, "analysis"),
            "cellpose3_training_dialog": os.path.join(package_dir, "analysis"),
            "cluster_morphology_dialog": os.path.join(package_dir, "analysis"),
            "cohort_dialog": os.path.join(package_dir, "analysis"),
            "matrix_export_dialog": os.path.join(package_dir, "analysis"),
            "settings_dialog": package_dir,
        }
        for uif, output_dir in ui_files.items():
            uip = resdir.joinpath("ui", uif + ".ui")
            py = os.path.join(output_dir, uif + "_ui.py")
            if os.path.exists(uip) and (
                args.recompile_only
                or not os.path.exists(py)
                or os.path.getmtime(uip) > os.path.getmtime(py)
            ):
                if args.recompile or args.recompile_only:
                    print(f"Recompiling {uif}")
                    _recompile_ui(uip, py)
                else:
                    print(f"Run with -r to recompile updated {uif} UI file")
        if args.recompile_only:
            return 0

    from qtpy import QtCore, QtGui, QtWidgets

    from .rendering import (
        RenderingRestartRequested,
        configure_pyopengl_platform,
        configure_rendering,
        restart_application,
    )
    from .updates import check_running_launcher

    check_running_launcher()
    if not args.startup_check:
        configure_rendering(
            QtCore.QSettings("CIPA", application_name),
            software=getattr(args, "software_opengl", False),
        )

    if (
        sys.platform == "win32"
        and os.environ.get("QT_OPENGL") == "software"
        and not args.startup_check
    ):
        _configure_windows_software_opengl()

    app = QtWidgets.QApplication.instance()
    if not app:
        app = QtWidgets.QApplication(sys.argv)
    configure_pyopengl_platform(app)
    if sys.platform.startswith("linux"):
        app.setDesktopFileName(DESKTOP_ID)
        if not args.startup_check:
            from .updates import hold_application_lock

            hold_application_lock()

    from . import appearance, icons

    # Configure the application before mapping its first top-level window.
    appearance.initialize(QtCore.QSettings("CIPA", application_name))
    if sys.platform != "darwin":
        app.setWindowIcon(icons.icon(icons.IconName.APPLICATION))

    qt_splash = None
    if not args.startup_check and QtCore.QSettings("CIPA", application_name).value(
        SHOW_SPLASH_KEY, True, type=bool
    ):
        splash_color = QtGui.QColor("#e0c000")
        pixmap = QtGui.QPixmap(str(resdir.joinpath("xrf_splash.jpg")))
        qt_splash = QtWidgets.QSplashScreen(pixmap)
        splash_font = qt_splash.font()
        splash_font.setBold(True)
        splash_font.setPixelSize(14)
        qt_splash.setFont(splash_font)
        qt_splash.showMessage(
            _splash_text("Initializing"),
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
            splash_color,
        )
        qt_splash.show()
        qt_splash.raise_()
        exposure_deadline = QtCore.QDeadlineTimer(1000)
        while not exposure_deadline.hasExpired():
            app.processEvents(QtCore.QEventLoop.AllEvents)
            window_handle = qt_splash.windowHandle()
            if window_handle is not None and window_handle.isExposed():
                break
            QtCore.QThread.msleep(1)

    def update_splash(status):
        message = _splash_text(status)
        if qt_splash is not None:
            qt_splash.showMessage(
                message,
                QtCore.Qt.AlignLeft | QtCore.Qt.AlignBottom,
                splash_color,
            )
            app.processEvents()

    from .main_window import MainWindow

    update_splash("Creating user interface")
    try:
        window = MainWindow(initialize_analysis_view=not args.startup_check)
    except RenderingRestartRequested:
        restart_application()
        return 0

    if args.startup_check:
        import importlib

        from .runtimeinfo import runtime_environment

        importlib.import_module(f"{__package__}.analysis.naparihelper")
        from .analysis.segmentation_backends import prepare_segmentation_runtime

        prepare_segmentation_runtime()
        from .analysis.segmentationmethods import check_installed_backends

        check_installed_backends()
        for name, version in runtime_environment():
            print(f"{name}: {version}")
        window.close()
        app.processEvents()
        print("Startup check passed")
        return 0

    update_splash("Opening")
    window.show()
    if any(windowparams.values()):
        update_splash("Loading data")
    window.post_setup(**windowparams)

    if qt_splash is not None:
        qt_splash.finish(window)

    QtCore.QTimer.singleShot(0, window.update_controller.start)
    app.lastWindowClosed.connect(app.quit)
    result = app.exec_()
    if window.update_controller.pending_job is not None:
        from .updates import launch_update

        launch_update(window.update_controller.pending_job)
    return result


def _show_fatal_error(error: Exception, details: str) -> None:
    """Wait for dismissal when the current launch has an interactive Qt application."""
    if "--startup-check" in sys.argv:
        return
    if sys.platform == "win32" and os.environ.get("EXHALE_NATIVE_INSTALLATION"):
        # The Windows launcher waits for acknowledgement and displays the log path.
        return

    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if not isinstance(app, QtWidgets.QApplication) or app.platformName() in {
        "offscreen",
        "minimal",
    }:
        return

    from .exceptiondialog import ExceptionDetailsDialog

    for widget in app.topLevelWidgets():
        if isinstance(widget, QtWidgets.QSplashScreen):
            widget.hide()
    dialog = ExceptionDetailsDialog(app.activeWindow())
    dialog.show_exception(
        title=f"{application_title} – Fatal error",
        summary=f"{type(error).__name__}: {error}",
        details=details,
    )


def main():
    """Run the Exhale GUI and exit with its status."""
    try:
        res = _run_application()
    except Exception as error:
        details = traceback.format_exc()
        print(details, file=sys.stderr, end="", flush=True)
        res = 1
        try:
            _show_fatal_error(error, details)
        except Exception:
            # Reporting must preserve the original failure and exit status.
            traceback.print_exc()
    sys.exit(res)


if __name__ == "__main__":
    main()
