from __future__ import annotations

import queue
import secrets
import threading
import time
import winsound
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from .model import ScannerModel
from .protocol import BoardStatus, Frame, Health, Mode, SerialLink


class _Audio(threading.Thread):
    def __init__(self, report_error) -> None:
        super().__init__(name="radar audio", daemon=True)
        self._changed = threading.Condition()
        self._request: tuple[int, float] | None = None
        self._running = True
        self._report_error = report_error

    def update(self, request: tuple[int, float] | None) -> None:
        with self._changed:
            if request != self._request:
                self._request = request
                self._changed.notify()

    def stop(self) -> None:
        with self._changed:
            self._running = False
            self._changed.notify()
        self.join()

    def run(self) -> None:
        last_ping = 0.0
        while True:
            with self._changed:
                self._changed.wait_for(lambda: not self._running or self._request is not None)
                if not self._running:
                    return
                tone, interval = self._request
                now = time.monotonic()
                wait = last_ping + interval - now
                if wait > 0:
                    self._changed.wait(wait)
                    continue
                last_ping = now
            try:
                winsound.Beep(tone, 46)
            except RuntimeError as error:
                self._report_error(f"Звук недоступен · {error}")
                return


class ScannerThread(QThread):
    scene_ready = pyqtSignal(object)
    connection_state = pyqtSignal(str, str)
    operation = pyqtSignal(str)
    operation_error = pyqtSignal(str)
    alignment = pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self._commands: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._model = ScannerModel()
        self._audio = _Audio(self.operation_error.emit)
        self._sound = True
        self._port: str | None = None
        self._link: SerialLink | None = None
        self._board: BoardStatus | None = None
        self._boot: int | None = None
        self._command = 0
        self._sequence: int | None = None
        self._last_message = 0.0
        self._last_frame = 0.0
        self._connected_at = 0.0
        self._next_open = 0.0
        self._next_send = 0.0
        self._reported: tuple[str, str] | None = None

    def submit(self, action: str, value: object = None) -> None:
        self._commands.put((action, value))

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        self._audio.start()
        next_scene = 0.0
        try:
            while not self._stop.is_set():
                self._handle_commands()
                now = time.monotonic()
                if self._port:
                    self._communicate(now)
                else:
                    self._report("idle", "Отключено")
                now = time.monotonic()
                if now >= next_scene:
                    self._publish(now)
                    next_scene = now + 0.05
                if self._link is None:
                    self._stop.wait(0.025)
        finally:
            self._close_link(stop_motion=True)
            self._audio.stop()

    def _handle_commands(self) -> None:
        for _ in range(24):
            try:
                action, value = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply(action, value)
            except (OSError, ValueError) as error:
                self.operation_error.emit(str(error))

    def _apply(self, action: str, value: object) -> None:
        if action == "connect":
            self._close_link(stop_motion=True)
            self._port = str(value)
            self._next_open = 0
        elif action == "disconnect":
            self._port = None
            self._close_link(stop_motion=True)
        elif action == "mode":
            self._model.select_mode(Mode(value))
            self._new_command()
        elif action == "range":
            was_step_radar = self._model.profile.step_radar
            self._model.set_range(int(value))
            if self._model.mode == Mode.RADAR and self._model.profile.step_radar != was_step_radar:
                self._model.remember_room()
                self._model.lose_live_data()
                self._new_command()
        elif action == "remember":
            self._model.remember_room()
        elif action == "clear":
            self._model.clear_3d()
        elif action == "sound":
            self._sound = bool(value)
            if not self._sound:
                self._audio.update(None)
        elif action == "level":
            self._model.set_level(*value)
        elif action == "auto_level":
            angles = self._model.align_table()
            self._model.set_level(*angles)
            self.alignment.emit(*angles)
            self.operation.emit("Карта выровнена по столу")
        elif action == "export":
            path = Path(value)
            count = self._model.export(path)
            self.operation.emit(f"Сохранено {count} точек · {path.name}")

    def _new_command(self) -> None:
        self._command = secrets.randbelow(0xFFFFFFFF) + 1
        self._sequence = None
        self._last_frame = 0
        self._next_send = 0

    def _communicate(self, now: float) -> None:
        try:
            if self._link is None:
                if now < self._next_open:
                    return
                self._link = SerialLink(self._port)
                self._connected_at = now
                self._new_command()
            if now >= self._next_send:
                self._link.set_mode(self._model.mode, self._command, step_radar=self._model.profile.step_radar)
                self._next_send = now + 0.72
            for packet in self._link.read():
                self._accept(packet, time.monotonic())
            self._show_connection(time.monotonic())
        except OSError as error:
            self._close_link(stop_motion=False)
            self._next_open = time.monotonic() + 1.3
            code = getattr(error, "winerror", None)
            if code == 5 or "PermissionError(13" in str(error):
                self._report("error", f"{self._port} занят · закройте монитор порта")
            else:
                self._report("error", f"{self._port} недоступен · подключение повторится")

    def _close_link(self, *, stop_motion: bool) -> None:
        link, self._link = self._link, None
        if link is not None:
            try:
                link.close(stop_motion=stop_motion)
            except OSError:
                pass
            self._model.lose_live_data()
        self._board = None
        self._last_message = 0
        self._audio.update(None)

    def _accept(self, packet: Frame | BoardStatus, now: float) -> None:
        if isinstance(packet, Frame) and packet.command != self._command:
            return
        self._last_message = now
        if packet.boot != self._boot:
            self._boot = packet.boot
            self._board = None
            self._model.new_session()
            self._sequence = None
        if isinstance(packet, BoardStatus):
            if (packet.health != Health.READY
                    and (self._board is None or self._board.health == Health.READY)):
                self._model.lose_live_data()
                self._last_frame = 0
            self._board = packet
        elif packet.mode == self._model.mode:
            if self._sequence is not None:
                advance = (packet.sequence - self._sequence) & 0xFFFFFFFF
                if advance == 0 or advance > 0x7FFFFFFF:
                    return
            self._sequence = packet.sequence
            self._last_frame = now
            self._model.ingest(packet, now)

    def _show_connection(self, now: float) -> None:
        if now - max(self._connected_at, self._last_message) > 3.8:
            self._report("error", f"{self._port} · нет ответа ESP32")
            self._model.lose_live_data()
            return
        board = self._board
        if board is None or board.health == Health.STARTING:
            self._report("waiting", f"{self._port} · ожидание ESP32")
        elif board.health == Health.LIDAR_ERROR:
            self._report("error", f"Сбой лидара · код {board.error} · переподключение I²C")
        elif board.health == Health.SERVO_ERROR:
            self._report("error", "Ошибка настройки ШИМ сервы")
        elif board.health == Health.TASK_ERROR:
            self._report("error", "ESP32 не смог запустить задачу")
        elif board.command != self._command or board.mode != self._model.mode:
            self._report("waiting", f"{self._port} · переключение режима")
        elif not self._last_frame or now - self._last_frame > 0.9:
            self._report("waiting", f"{self._port} · ожидание кадров")
        else:
            sonar = "" if board.sonar_enabled else " · сонар отключён в прошивке"
            self._report("ready", f"{self._port} · связь установлена{sonar}")

    def _report(self, state: str, text: str) -> None:
        if self._reported != (state, text):
            self._reported = (state, text)
            self.connection_state.emit(state, text)

    def _publish(self, now: float) -> None:
        scene = self._model.snapshot(now)
        if self._sound and scene.mode == Mode.RADAR and scene.ping_distance is not None:
            self._audio.update(scene.range.ping(scene.ping_distance))
        else:
            self._audio.update(None)
        self.scene_ready.emit(scene)

