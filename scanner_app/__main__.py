from __future__ import annotations

import sys
from pathlib import Path

import pyqtgraph as pg
from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog,
    QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)
from serial.tools import list_ports

from .model import Scene
from .protocol import Mode
from .views import (
    ABSORBER_COLOR, GLASS_COLOR, LIDAR_COLOR, SONAR_COLOR, TARGET_COLOR,
    RadarView, RoomView, Source,
)
from .worker import ScannerThread

STYLE = """
QWidget { color: #dbece5; background-color: #0d1b19; }
QMainWindow, QFrame#panel { background-color: #0d1b19; }
QFrame#toolbar { background-color: #132724; border-radius: 9px; }
QFrame#viewport { border: 1px solid #28453c; }
QLabel { background: transparent; }
QLabel#title { font-weight: 650; font-size: 20px; color: #effaf4; }
QLabel#secondary { color: #a0bcb2; }
QLabel#connection { color: #afc8bf; }
QLabel#connection[state="ready"] { color: #84eac2; }
QLabel#connection[state="error"] { color: #ffad9b; }
QLabel#connection[state="waiting"] { color: #eed094; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #17312b; border: 1px solid #30534a; border-radius: 6px;
    padding: 5px 11px; min-height: 22px;
}
QPushButton:hover, QComboBox:hover { background-color: #20473b; border-color: #56947e; }
QPushButton:pressed { background-color: #264f43; }
QPushButton:checked { background-color: #225242; border-color: #58b498; color: #e6fff6; }
QPushButton#accent { background-color: #8ceacb; color: #102922; border-color: #8ceacb; font-weight: 650; }
QPushButton#accent:hover { background-color: #a7f4dc; }
QPushButton#accent:disabled, QPushButton:disabled, QComboBox:disabled {
    color: #849d94; background-color: #172724; border-color: #30433e;
}
QComboBox QAbstractItemView {
    background-color: #17312b; selection-background-color: #225242; border: 1px solid #56947e;
}
QToolTip { background-color: #16332b; border: 1px solid #56947e; color: #effaf4; }
"""


def _button(label: str, *, accent: bool = False, checkable: bool = False) -> QPushButton:
    button = QPushButton(label)
    button.setCheckable(checkable)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    if accent:
        button.setObjectName("accent")
    return button


def _toolbar() -> tuple[QFrame, QHBoxLayout]:
    frame = QFrame()
    frame.setObjectName("toolbar")
    row = QHBoxLayout(frame)
    row.setContentsMargins(10, 7, 10, 7)
    row.setSpacing(7)
    return frame, row


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Сканер пространства")
        self.resize(1350, 890)
        self.setMinimumSize(970, 595)
        self.setStyleSheet(STYLE)
        self.mode = Mode.RADAR
        self.source = Source.HYBRID
        self._ranges = {Mode.RADAR: 400, Mode.SCAN3D: 400}
        self._connected_requested = False
        self._last_notice = ""

        self.worker = ScannerThread()
        self.worker.scene_ready.connect(self._show_scene)
        self.worker.connection_state.connect(self._show_state)
        self.worker.operation.connect(self._show_notice)
        self.worker.operation_error.connect(self._show_error)
        self.worker.alignment.connect(self._show_alignment)

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(17, 13, 17, 10)
        outer.setSpacing(8)
        self.setCentralWidget(root)
        outer.addLayout(self._header())
        outer.addWidget(self._controls())

        self.action_stack = QStackedWidget()
        self.action_stack.addWidget(self._radar_controls())
        self.action_stack.addWidget(self._room_controls())
        outer.addWidget(self.action_stack)

        self.radar = RadarView()
        self.room = RoomView()
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.radar)
        self.view_stack.addWidget(self.room)
        viewport = QFrame()
        viewport.setObjectName("viewport")
        inner = QVBoxLayout(viewport)
        inner.setContentsMargins(1, 1, 1, 1)
        inner.addWidget(self.view_stack)
        outer.addWidget(viewport, 1)
        outer.addLayout(self._footer())
        self.refresh_ports()
        self._update_presets()
        self._update_legend()
        self.worker.start()

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        title = QLabel("Сканер пространства")
        title.setObjectName("title")
        row.addWidget(title)
        row.addSpacing(12)

        modes = QButtonGroup(self)
        for mode, title in ((Mode.RADAR, "РЛС"), (Mode.SCAN3D, "3D-карта")):
            tab = _button(title, checkable=True)
            tab.setMinimumWidth(94)
            tab.setChecked(mode == self.mode)
            modes.addButton(tab)
            tab.clicked.connect(lambda checked, value=mode: self._select_mode(value))
            row.addWidget(tab)
        row.addStretch(1)
        self.port_box = QComboBox()
        self.port_box.setAccessibleName("Последовательный порт")
        self.port_box.setMinimumWidth(117)
        self.port_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.port_box.currentIndexChanged.connect(self._enable_connect)
        row.addWidget(self.port_box)
        self.refresh = _button("Обновить COM")
        self.refresh.clicked.connect(self.refresh_ports)
        row.addWidget(self.refresh)
        self.connect_button = _button("Подключить", accent=True)
        self.connect_button.clicked.connect(self._connect_clicked)
        row.addWidget(self.connect_button)
        self.fullscreen = _button("Развернуть")
        self.fullscreen.setToolTip("Полноэкранный режим")
        self.fullscreen.clicked.connect(self._toggle_fullscreen)
        row.addWidget(self.fullscreen)
        return row

    def _controls(self) -> QFrame:
        frame, row = _toolbar()
        row.addWidget(QLabel("Дальность"))
        self.range_box = QSpinBox()
        self.range_box.setAccessibleName("Рабочая дальность")
        self.range_box.setRange(30, 400)
        self.range_box.setSuffix(" см")
        self.range_box.setKeyboardTracking(False)
        self.range_box.setMinimumWidth(95)
        self.range_box.setValue(self._ranges[self.mode])
        self.range_box.valueChanged.connect(self._set_range)
        row.addWidget(self.range_box)

        self.presets: dict[int, QPushButton] = {}
        for cm in (30, 60, 150, 300, 400):
            preset = _button(str(cm), checkable=True)
            preset.setToolTip(f"Рабочая дальность {cm} см")
            preset.clicked.connect(lambda checked, value=cm: self._preset_clicked(value))
            self.presets[cm] = preset
            row.addWidget(preset)
        row.addStretch(1)
        sources = QButtonGroup(self)
        for source in Source:
            button = _button(source.value, checkable=True)
            button.setChecked(source == self.source)
            sources.addButton(button)
            button.clicked.connect(lambda checked, value=source: self._select_source(value))
            row.addWidget(button)
        row.addSpacing(5)

        self.sound = _button("Звук вкл", checkable=True)
        self.sound.setMinimumWidth(96)
        self.sound.setChecked(True)
        self.sound.toggled.connect(self._set_sound)
        row.addWidget(self.sound)
        return frame

    def _radar_controls(self) -> QFrame:
        frame, row = _toolbar()
        remember = _button("Запомнить комнату")
        remember.setToolTip("Собрать фон за полный проход в каждом направлении")
        remember.clicked.connect(lambda: self.worker.submit("remember"))
        row.addWidget(remember)
        self.radar_info = QLabel()
        self.radar_info.setObjectName("secondary")
        row.addWidget(self.radar_info)
        row.addStretch(1)
        return frame

    def _room_controls(self) -> QFrame:
        frame, row = _toolbar()
        clear = _button("Очистить 3D")
        clear.clicked.connect(lambda: self.worker.submit("clear"))
        row.addWidget(clear)
        row.addSpacing(4)
        self.pitch = self._angle_input("Наклон", row)
        self.roll = self._angle_input("Крен", row)
        self.pitch.valueChanged.connect(self._level_changed)
        self.roll.valueChanged.connect(self._level_changed)
        align = _button("По столу")
        align.setToolTip("Рассчитать поправку по видимой поверхности стола")
        align.clicked.connect(lambda: self.worker.submit("auto_level"))
        row.addWidget(align)
        row.addStretch(1)
        self.room_info = QLabel()
        self.room_info.setObjectName("secondary")
        row.addWidget(self.room_info)
        self.save = _button("Сохранить .PLY", accent=True)
        self.save.setEnabled(False)
        self.save.setToolTip("Доступно после повторного наблюдения поверхности")
        self.save.clicked.connect(self._export_clicked)
        row.addWidget(self.save)
        return frame

    @staticmethod
    def _angle_input(title: str, row: QHBoxLayout) -> QDoubleSpinBox:
        row.addWidget(QLabel(title))
        field = QDoubleSpinBox()
        field.setAccessibleName(title)
        field.setRange(-15, 15)
        field.setDecimals(2)
        field.setSingleStep(0.25)
        field.setSuffix("°")
        field.setKeyboardTracking(False)
        row.addWidget(field)
        return field

    def _footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        self.connection = QLabel("Отключено")
        self.connection.setObjectName("connection")
        row.addWidget(self.connection)
        self.notice = QLabel()
        self.notice.setObjectName("secondary")
        self.notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.notice.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.notice, 1)
        self.legend = QLabel()
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.legend)
        return row

    def refresh_ports(self) -> None:
        ports = sorted(list_ports.comports(), key=lambda port: (
            port.vid != 0x303A, port.vid is None, port.device))
        selected = self.port_box.currentData()
        self.port_box.blockSignals(True)
        self.port_box.clear()
        for port in ports:
            self.port_box.addItem(f"{port.device} · ESP32" if port.vid == 0x303A else port.device, port.device)
            self.port_box.setItemData(self.port_box.count() - 1, port.description, Qt.ItemDataRole.ToolTipRole)
        if selected:
            index = self.port_box.findData(selected)
            if index >= 0:
                self.port_box.setCurrentIndex(index)
        if not ports:
            self.port_box.addItem("Нет COM")
        self.port_box.blockSignals(False)
        self._enable_connect()

    def _enable_connect(self) -> None:
        self.connect_button.setEnabled(self._connected_requested or bool(self.port_box.currentData()))

    def _connect_clicked(self) -> None:
        if self._connected_requested:
            self._connected_requested = False
            self.worker.submit("disconnect")
        else:
            port = self.port_box.currentData()
            if not port:
                return
            self._connected_requested = True
            self.worker.submit("connect", port)
            self._show_state("waiting", f"{port} · открытие порта")
        self.connect_button.setText("Отключить" if self._connected_requested else "Подключить")
        self.port_box.setEnabled(not self._connected_requested)
        self.refresh.setEnabled(not self._connected_requested)
        self._enable_connect()

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showMaximized()
            self.fullscreen.setText("Развернуть")
        else:
            self.showFullScreen()
            self.fullscreen.setText("В окно")

    def _show_state(self, state: str, text: str) -> None:
        self.connection.setProperty("state", state)
        self.connection.setText(text)
        self.connection.style().unpolish(self.connection)
        self.connection.style().polish(self.connection)

    def _select_mode(self, mode: Mode) -> None:
        if self.mode == mode:
            return
        self.mode = mode
        index = 0 if mode == Mode.RADAR else 1
        self.action_stack.setCurrentIndex(index)
        self.view_stack.setCurrentIndex(index)
        with QSignalBlocker(self.range_box):
            self.range_box.setValue(self._ranges[mode])
        self._update_presets()
        self.worker.submit("mode", mode)

    def _set_range(self, cm: int) -> None:
        self._ranges[self.mode] = cm
        self._update_presets()
        self.worker.submit("range", cm)

    def _update_presets(self) -> None:
        for cm, button in self.presets.items():
            button.setChecked(cm == self._ranges[self.mode])

    def _preset_clicked(self, cm: int) -> None:
        if self.range_box.value() == cm:
            self._update_presets()
        else:
            self.range_box.setValue(cm)

    def _select_source(self, source: Source) -> None:
        self.source = source
        self.radar.set_source(source)
        self.room.set_source(source)
        self._update_legend()

    def _update_legend(self) -> None:
        entries = []
        if self.source != Source.SONAR:
            entries.append((LIDAR_COLOR, "Лидар"))
        if self.source != Source.LIDAR:
            entries.append((SONAR_COLOR, "Эхо"))
        if self.source == Source.HYBRID:
            entries.extend(((GLASS_COLOR, "Прозрачная преграда"), (ABSORBER_COLOR, "Возможное поглощение")))
        if self.source != Source.SONAR:
            entries.append((TARGET_COLOR, "Цель"))
        self.legend.setText(" &nbsp; ".join(f'<span style="color:{color}">●</span> {label}'
                                             for color, label in entries))

    def _set_sound(self, enabled: bool) -> None:
        self.sound.setText("Звук вкл" if enabled else "Звук выкл")
        self.worker.submit("sound", enabled)

    def _level_changed(self) -> None:
        self.worker.submit("level", (self.pitch.value(), self.roll.value()))

    def _show_alignment(self, pitch: float, roll: float) -> None:
        with QSignalBlocker(self.pitch), QSignalBlocker(self.roll):
            self.pitch.setValue(pitch)
            self.roll.setValue(roll)

    def _export_clicked(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(self, "Сохранить 3D-карту", "room.ply", "PLY (*.ply)")
        if chosen:
            path = Path(chosen)
            self.worker.submit("export", path if path.suffix.lower() == ".ply" else Path(chosen + ".ply"))

    def _show_notice(self, message: str) -> None:
        self.notice.setStyleSheet("")
        self._notice(message)

    def _show_error(self, message: str) -> None:
        self.notice.setStyleSheet("color: #ffad9b")
        self._notice(message)

    def _notice(self, message: str) -> None:
        self._last_notice = message
        self.notice.setToolTip(message)
        self._update_notice_width()
        QTimer.singleShot(6500, lambda: self._clear_notice(message))

    def _update_notice_width(self) -> None:
        self.notice.setText(self.notice.fontMetrics().elidedText(
            self._last_notice, Qt.TextElideMode.ElideRight, self.notice.width()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_notice_width()

    def _clear_notice(self, message: str) -> None:
        if self._last_notice == message:
            self._last_notice = ""
            self.notice.clear()
            self.notice.setToolTip("")

    def _show_scene(self, scene: Scene) -> None:
        if scene.mode != self.mode or scene.range.cm != self._ranges[self.mode]:
            return
        if self.mode == Mode.RADAR:
            self.radar.set_scene(scene)
            count = sum(marker.visible for marker in scene.markers)
            if scene.calibration_passes is not None:
                state = ("Ожидание проходов" if scene.yaw is None else
                         f"Запоминание фона · {scene.calibration_passes}/2")
            else:
                state = f"Целей в секторе · {count}"
            self.radar_info.setText(f"{state}   ·   {scene.lidar_status}")
        else:
            self.room.set_scene(scene)
            self.save.setEnabled(scene.confirmed_voxels > 0)
            size = f"{scene.range.voxel * 100:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            self.room_info.setText(f"Воксель {size} см   ·   Точек {len(scene.lidar)}")

    def closeEvent(self, event) -> None:
        self.worker.stop()
        if self.worker.wait(1600):
            event.accept()
        else:
            event.ignore()
            QTimer.singleShot(150, self.close)


def main() -> int:
    pg.setConfigOption("antialias", True)
    app = QApplication(sys.argv)
    app.setApplicationName("Сканер пространства")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

