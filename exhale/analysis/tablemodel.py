"""Qt table presentation for numerical result tables."""

import numpy as np
from pandas import NA
from qtpy import QtCore


def fit_table_columns(table):
    """Fill available width in proportion to the space each heading needs."""
    header = table.horizontalHeader()
    widths = [header.sectionSizeHint(i) for i in range(header.count())]
    minimum = sum(widths)
    if minimum:
        available = max(minimum, table.viewport().width())
        total = previous = 0
        for column, width in enumerate(widths):
            total += width
            edge = round(total * available / minimum)
            header.resizeSection(column, edge - previous)
            previous = edge


class DataFrameTableModel(QtCore.QAbstractTableModel):
    """Expose a pandas table without allocating a widget for each cell."""

    def __init__(self, parent, *, header_tooltips=None):
        super().__init__(parent)
        self.table = None
        self.header_tooltips = header_tooltips or {}

    def set_table(self, table):
        self.beginResetModel()
        self.table = table
        self.endResetModel()

    def rowCount(self, parent=None):
        return (
            0
            if self.table is None or (parent is not None and parent.isValid())
            else len(self.table)
        )

    def columnCount(self, parent=None):
        return (
            0
            if self.table is None or (parent is not None and parent.isValid())
            else len(self.table.columns)
        )

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid() or role not in (QtCore.Qt.DisplayRole, QtCore.Qt.UserRole):
            return None
        value = self.table.iat[index.row(), index.column()]
        if value is NA:
            return "" if role == QtCore.Qt.DisplayRole else None
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                return "" if role == QtCore.Qt.DisplayRole else None
            return f"{value:.6g}" if role == QtCore.Qt.DisplayRole else float(value)
        if role == QtCore.Qt.UserRole and isinstance(value, np.integer):
            return int(value)
        return str(value)

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if (
            orientation == QtCore.Qt.Horizontal
            and self.table is not None
            and 0 <= section < len(self.table.columns)
        ):
            title = str(self.table.columns[section])
            if role == QtCore.Qt.DisplayRole:
                return title
            if role == QtCore.Qt.ToolTipRole:
                return self.header_tooltips.get(title)
        return super().headerData(section, orientation, role)
