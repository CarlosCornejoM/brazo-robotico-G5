"""Interfaz Qt para controlar y monitorizar el brazo robotico por puerto serial.

La comunicacion serial corre en un hilo separado para que la interfaz no se bloquee.
Requiere: PySide6, pyqtgraph, numpy y pyserial.
"""

import ctypes
import math
import queue
import sys
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
import serial
from serial.tools import list_ports

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QBrush
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QVBoxLayout,
    QGroupBox, QTabWidget, QFormLayout, QMessageBox, QSizePolicy, QCheckBox,
)

from config_brazo import BAUDIOS, MOTORES, OBJETIVO_INICIAL, PUERTO_CLIENTE

# ============================================================
# CONFIGURACION DEL BRAZO (los datos mecánicos están en config_brazo.py)
# ============================================================

PUERTO_INICIAL = PUERTO_CLIENTE
N = len(MOTORES)
NOMBRES = tuple(m.nombre for m in MOTORES)
MODELOS = tuple(m.modelo for m in MOTORES)
PASOS_POR_REVOLUCION = tuple(m.pasos_por_revolucion for m in MOTORES)   # del rotor
REDUCCION_INTERNA = tuple(m.reduccion_interna for m in MOTORES)
REDUCCION_EXTERNA = tuple(m.reduccion_externa for m in MOTORES)
ANGULO_PASO_SALIDA = tuple(m.angulo_paso_salida for m in MOTORES)
REDUCCION = tuple(m.reduccion_total for m in MOTORES)                   # rotor -> articulacion
PASOS_POR_GRADO = tuple(m.pasos_por_grado for m in MOTORES)
ANCHO_PULSO_US = 5.0
PPS_POR_RPM = tuple(p / 60.0 for p in PASOS_POR_REVOLUCION)   # pasos/s por cada rpm del rotor
# Rampa inicial por motor, en rpm del ROTOR: (minima, maxima, aceleracion en rpm/s).
RPM_RAMPA_INICIAL = tuple(m.rampa_rpm for m in MOTORES)
PPS_MAXIMO_MEGA = 15000.0     # techo práctico del lazo del firmware en la Mega
# ... y el par útil de cada motor (NEMA 17: 450 rpm; 28BYJ-48: ~1000 pps).
RPM_RECOMENDADO_MAX = tuple(min(PPS_MAXIMO_MEGA, m.pps_recomendado) / PPS_POR_RPM[i]
                            for i, m in enumerate(MOTORES))
PERIODO_STATUS_S = 0.10          # STATUS solo para refrescar la pantalla en reposo
PERIODO_TELEMETRIA_MS = 20   # el FIRMWARE muestrea y envía datos crudos cada 20 ms
VENTANA_GRAFICA_S = 10.0
MAX_MUESTRAS = 6000
MAX_PULSOS_VISTA = 400       # máx. de pulsos dibujados por motor (más allá solo se ve la envolvente)
FPS = 60
PERIODO_FRAME_MS = 16      # ~60 fps: refresco de pantalla y de las gráficas (si hay datos nuevos)

FONDO = "#151a22"
PANEL = "#202936"
PANEL_2 = "#111820"
TEXTO = "#e8edf2"
SECUNDARIO = "#9eacbb"
AZUL = "#55aaff"
NARANJA = "#f2b84b"
VERDE = "#42c98a"
ROJO = "#e46b6b"
COLORES = (AZUL, NARANJA, VERDE, "#c586f0", "#ff7aa8")                    # un color por motor
COLORES_REAL = ("#cfe6ff", "#ffe6b3", "#c4f0dc", "#e8d2fa", "#ffd0e0")    # curva medida

pg.setConfigOptions(antialias=False, background=PANEL_2, foreground=TEXTO)

# ---- Mando (XInput o genérico/DirectInput, solo Windows, sin librerías externas) ----
# Orden de ejes: BASE, LINK1, LINK2, LINK3, LINK4
#   BASE  = stick izq. izquierda/derecha     LINK1 = stick izq. arriba/abajo
#   LINK2 = stick der. izquierda/derecha     LINK3 = stick der. arriba/abajo
#   LINK4 = gatillos: RT (+) / LT (-)
# Pon -1 para invertir el sentido de un eje.
INVERTIR_MANDO = (1, 1, 1, 1, 1)
UMBRAL_ACTIVAR = 0.50        # deflexión para empezar a mover (histéresis)
UMBRAL_SOLTAR = 0.30         # por debajo de esto se considera soltado
JOG_RECORRIDO = 50000.0      # objetivo lejano (°) mientras el stick está pulsado
JOG_INTERVALO_MIN_S = 0.10   # mínimo entre cambios de orden
BOTON_STOP_MANDO = 0x2000    # botón B


# ============================================================
# COMUNICACION SERIAL EN HILO SEPARADO
# ============================================================

class SerialWorker(QThread):
    linea_recibida = Signal(str)
    conectado = Signal(str)
    desconectado = Signal()
    error = Signal(str)

    def __init__(self, puerto, baudios):
        super().__init__()
        self.puerto = puerto
        self.baudios = baudios
        self.comandos = queue.Queue()
        self.detener = False
        self.sondeo = True        # False mientras se graba: solo llegan datos crudos del firmware

    def enviar(self, comando):
        self.comandos.put(comando)

    def run(self):
        conexion = None
        try:
            conexion = serial.Serial(self.puerto, self.baudios, timeout=0.02, write_timeout=0.2)
            self.conectado.emit(self.puerto)
            # El Mega puede reiniciarse al abrir el puerto.
            time.sleep(1.5)
            proximo_status = time.monotonic()

            while not self.detener:
                while True:
                    try:
                        comando = self.comandos.get_nowait()
                    except queue.Empty:
                        break
                    conexion.write((comando + "\n").encode("ascii"))

                ahora = time.monotonic()
                if self.sondeo and ahora >= proximo_status:
                    conexion.write(b"STATUS\n")
                    proximo_status = ahora + PERIODO_STATUS_S

                linea = conexion.readline()
                if linea:
                    texto = linea.decode("ascii", errors="ignore").strip()
                    if texto:
                        self.linea_recibida.emit(texto)

        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if conexion is not None:
                conexion.close()
            self.desconectado.emit()


# ============================================================
# MANDO XINPUT VIA CTYPES
# ============================================================

class _XInputGamepad(ctypes.Structure):
    _fields_ = [("botones", ctypes.c_ushort), ("gatillo_izq", ctypes.c_ubyte),
                ("gatillo_der", ctypes.c_ubyte), ("lx", ctypes.c_short),
                ("ly", ctypes.c_short), ("rx", ctypes.c_short), ("ry", ctypes.c_short)]


class _XInputState(ctypes.Structure):
    _fields_ = [("paquete", ctypes.c_uint32), ("gamepad", _XInputGamepad)]


class _JoyInfoEx(ctypes.Structure):
    """JOYINFOEX de winmm: mandos genéricos (DirectInput/HID: PS4, Switch, Logitech...)."""
    _fields_ = [(n, ctypes.c_uint32) for n in (
        "tam", "flags", "x", "y", "z", "r", "u", "v", "botones", "num_botones",
        "pov", "res1", "res2")]


# Mandos NO XInput (winmm). Ejes: x, y = stick izq.; z, r = stick der. (en la mayoría de
# mandos genéricos). Botones: índice 0 = primer botón. Ajusta si tu mando se mueve distinto.
GENERICO_EJES = ("x", "y", "z", "r")       # BASE, LINK1, LINK2, LINK3
GENERICO_INVERTIR = (1, -1, 1, -1)         # en winmm "arriba" da valores menores
GENERICO_BOTON_LINK4_MAS = 5               # R1 / RB  -> LINK4 (+)
GENERICO_BOTON_LINK4_MENOS = 4             # L1 / LB  -> LINK4 (-)
GENERICO_BOTON_STOP = 1                    # 2.º botón (B en Xbox, círculo en PS4)


class Mando:
    """Lee el primer mando conectado en Windows sin dependencias externas.

    Prueba primero XInput (Xbox y compatibles) y, si no hay ninguno, cualquier mando
    genérico (DirectInput/HID) mediante winmm. self.tipo dice cuál se está usando.
    """

    def __init__(self):
        self.get_state = None
        self.joy_get = None
        self.tipo = ""
        self.joy_id = None
        if sys.platform != "win32":
            return
        for dll in ("xinput1_4", "xinput1_3", "xinput9_1_0"):
            try:
                self.get_state = ctypes.WinDLL(dll).XInputGetState
                break
            except (OSError, AttributeError):
                continue
        if self.get_state is not None:
            self.get_state.argtypes = [ctypes.c_uint32, ctypes.POINTER(_XInputState)]
            self.get_state.restype = ctypes.c_uint32
        try:
            self.joy_get = ctypes.WinDLL("winmm").joyGetPosEx
            self.joy_get.argtypes = [ctypes.c_uint32, ctypes.POINTER(_JoyInfoEx)]
            self.joy_get.restype = ctypes.c_uint32
        except (OSError, AttributeError):
            self.joy_get = None

    @property
    def disponible(self):
        return self.get_state is not None or self.joy_get is not None

    def _leer_xinput(self):
        if self.get_state is None:
            return None
        estado = _XInputState()
        for indice in range(4):
            if self.get_state(indice, ctypes.byref(estado)) == 0:
                g = estado.gamepad
                ejes = [max(-1.0, v / 32767.0) for v in (g.lx, g.ly, g.rx, g.ry)]
                ejes.append((g.gatillo_der - g.gatillo_izq) / 255.0)
                self.tipo = "XInput"
                return ejes, g.botones
        return None

    def _leer_generico(self):
        if self.joy_get is None:
            return None
        info = _JoyInfoEx()
        ids = [self.joy_id] if self.joy_id is not None else range(16)
        for jid in ids:
            info.tam = ctypes.sizeof(_JoyInfoEx)
            info.flags = 0xFF                      # JOY_RETURNALL
            if self.joy_get(jid, ctypes.byref(info)) != 0:
                continue
            self.joy_id = jid
            self.tipo = "genérico"
            ejes = []
            for eje, signo in zip(GENERICO_EJES, GENERICO_INVERTIR):
                v = (getattr(info, eje) - 32767.5) / 32767.5
                ejes.append(max(-1.0, min(1.0, v * signo)))
            b = info.botones
            mas = bool(b & (1 << GENERICO_BOTON_LINK4_MAS))
            menos = bool(b & (1 << GENERICO_BOTON_LINK4_MENOS))
            ejes.append(float(mas) - float(menos))
            botones = 0x2000 if b & (1 << GENERICO_BOTON_STOP) else 0
            return ejes, botones
        self.joy_id = None
        return None

    def leer(self):
        """Devuelve (ejes[5], botones) normalizados o None si no hay mando."""
        return self._leer_xinput() or self._leer_generico()


def direccion_con_histeresis(actual, valor):
    """-1 / 0 / +1 con histéresis para que el stick no parpadee en el umbral."""
    if actual != 0 and valor * actual > UMBRAL_SOLTAR:
        return actual
    if valor > UMBRAL_ACTIVAR:
        return 1
    if valor < -UMBRAL_ACTIVAR:
        return -1
    return 0


# ============================================================
# REPRESENTACION GRAFICA DE UN NEMA 17
# ============================================================

class NemaWidget(QWidget):
    def __init__(self, nombre, reduccion_interna, reduccion_externa,
                 angulo_paso_salida, modelo, parent=None):
        super().__init__(parent)
        self.nombre = nombre
        self.reduccion_interna = reduccion_interna
        self.reduccion_externa = reduccion_externa
        self.reduccion_total = reduccion_interna * reduccion_externa
        self.modelo = modelo
        self.setToolTip(
            f"Reducción interna: {reduccion_interna:g}:1\n"
            f"Reducción externa: {reduccion_externa:g}:1\n"
            f"Reducción total rotor-articulación: {self.reduccion_total:g}:1\n"
            f"Paso efectivo del eje de salida: {angulo_paso_salida:.8f}°/paso"
        )
        self.angulo_salida = 0.0
        self.velocidad_rpm = 0.0
        self.setMinimumSize(135, 195)
        self.setFixedHeight(195)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def actualizar(self, angulo_salida, rpm):
        if abs(angulo_salida - self.angulo_salida) < 1e-4 and abs(rpm - self.velocidad_rpm) < 0.05:
            return
        self.angulo_salida = angulo_salida
        self.velocidad_rpm = rpm
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, 68
        r = min(54, w * 0.29)

        # Cuerpo cuadrado del NEMA y cuatro tornillos.
        p.setPen(QPen(QColor("#111820"), 3))
        p.setBrush(QColor("#3b4653"))
        p.drawRoundedRect(int(cx-r), int(cy-r), int(2*r), int(2*r), 7, 7)
        p.setBrush(QColor("#c5cdd6"))
        p.setPen(Qt.NoPen)
        for dx in (-r+12, r-12):
            for dy in (-r+12, r-12):
                p.drawEllipse(int(cx+dx-3), int(cy+dy-3), 6, 6)

        p.setPen(QPen(QColor("#202833"), 3))
        p.setBrush(QColor("#aeb9c5"))
        p.drawEllipse(int(cx-r*.70), int(cy-r*.70), int(1.4*r), int(1.4*r))
        p.setBrush(QColor("#596777"))
        p.drawEllipse(int(cx-r*.52), int(cy-r*.52), int(1.04*r), int(1.04*r))

        # Rotor. Su giro es el angulo de salida multiplicado por la reduccion.
        p.save()
        p.translate(cx, cy)
        p.rotate(-self.angulo_salida * self.reduccion_total)
        p.setPen(QPen(QColor(NARANJA), 5, Qt.SolidLine, Qt.RoundCap))
        for a in (0, 90, 180, 270):
            p.save()
            p.rotate(a)
            p.drawLine(0, -r*.10, 0, -r*.43)
            p.restore()
        p.setPen(QPen(QColor("#202833"), 1))
        p.setBrush(QColor("#e1e7ed"))
        p.drawEllipse(-6, -6, 12, 12)
        p.restore()

        p.setPen(QColor(TEXTO))
        font = QFont("Segoe UI", 10, QFont.Bold)
        p.setFont(font)
        p.drawText(0, 126, w, 18, Qt.AlignHCenter, self.nombre)
        p.setPen(QColor(SECUNDARIO))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(0, 143, w, 16, Qt.AlignHCenter, self.modelo)
        p.drawText(0, 158, w, 16, Qt.AlignHCenter,
                   f"Rotor: {self.angulo_salida*self.reduccion_total:+.1f}°")
        p.drawText(0, 173, w, 16, Qt.AlignHCenter,
                   f"{self.velocidad_rpm:.1f} RPM · ext {self.reduccion_externa:g}:1")
        p.end()


# ============================================================
# VENTANA INDEPENDIENTE PARA UNA GRAFICA
# ============================================================

class VentanaGrafica(QWidget):
    def __init__(self, titulo, plot, parent):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(titulo)
        self.plot = plot
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(plot)
        self.resize(900, 480)


# ============================================================
# PERFIL DE VELOCIDAD PREVISTO
# ============================================================

def redondear_paso(x):
    """Igual que el firmware: al paso más cercano, con .5 alejándose de cero."""
    return int(x + 0.5) if x >= 0 else int(x - 0.5)


def calcular_perfil(pasos, rpm_min, rpm_max, rpm_acel, pps_por_rpm):
    """Perfil analítico trapezoidal (o triangular si no alcanza la máxima).

    Fase 1: v = vmin + a·t          d1 = (vmax² − vmin²) / (2a)
    Fase 2: v = vmax                d2 = N − 2·d1
    Fase 3: v² = vmin² + 2·a·r      (r = pasos restantes)
    Si N < 2·d1: triángulo con vpico = √(vmin² + a·N).
    """
    rpm_max = max(rpm_max, rpm_min)
    vmin = rpm_min * pps_por_rpm
    vmax = rpm_max * pps_por_rpm
    a = rpm_acel * pps_por_rpm
    perfil = dict(pasos=pasos, rpm_min=rpm_min, rpm_max=rpm_max, rpm_acel=rpm_acel,
                  pps_por_rpm=pps_por_rpm, forma="quieto", t1=0.0, tc=0.0, T=0.0, rpm_pico=0.0)
    if pasos <= 0:
        return perfil

    d1 = (vmax ** 2 - vmin ** 2) / (2.0 * a)
    if pasos >= 2.0 * d1:
        t1 = (vmax - vmin) / a
        tc = (pasos - 2.0 * d1) / vmax
        vpico, forma = vmax, "trapecio"
    else:
        vpico = math.sqrt(vmin ** 2 + a * pasos)
        t1 = (vpico - vmin) / a
        tc, forma = 0.0, "triangulo"
    perfil.update(forma=forma, t1=t1, tc=tc, T=2.0 * t1 + tc, rpm_pico=vpico / pps_por_rpm)
    return perfil


def tiempos_de_pasos(perfil):
    """Instante (s desde MOVE) de cada paso según el perfil previsto.
    Subida: s = vmin·t + a·t²/2; crucero a velocidad constante; frenado simétrico."""
    N = int(perfil["pasos"])
    if N <= 0 or perfil["forma"] == "quieto":
        return np.zeros(0)
    k = perfil["pps_por_rpm"]
    vmin = perfil["rpm_min"] * k
    a = perfil["rpm_acel"] * k
    vpico = perfil["rpm_pico"] * k
    t1, T = perfil["t1"], perfil["T"]
    dacc = (vpico ** 2 - vmin ** 2) / (2.0 * a)           # pasos de subida (= de frenado)

    def t_acc(s):
        return (np.sqrt(vmin ** 2 + 2.0 * a * np.maximum(s, 0.0)) - vmin) / a

    n = np.arange(1, N + 1, dtype=float)
    return np.where(n <= dacc, t_acc(n),
                    np.where(n > N - dacc, T - t_acc(N - n), t1 + (n - dacc) / vpico))


# ============================================================
# COLUMNA DE UN MOTOR: ordenes, vista previa, dibujo y datos
# ============================================================

COLOR_FASE = ((29, 158, 117), (136, 135, 128), (216, 90, 48))   # subida, crucero, frenado


CAMPOS_DATOS = (("Ángulo", "°"), ("Objetivo", "°"), ("Error", "°"),
                ("Velocidad", "°/s"), ("Frecuencia STEP", "pps"),
                ("RPM motor", "rpm"), ("RPM salida", "rpm"),
                ("Posición", "pasos"))


class MotorCard(QObject):
    """Widgets de un motor. No dibuja un panel propio: la ventana los coloca en la
    tabla comparativa de la izquierda y en el perfil de velocidad de la derecha."""
    cambiado = Signal(int)

    def __init__(self, indice, nombre, modelo, reduccion_interna, reduccion_externa,
                 angulo_paso_salida, rampa):
        super().__init__()
        self.indice = indice
        self.nombre = nombre
        self.reduccion_interna = reduccion_interna
        self.reduccion_externa = reduccion_externa

        # ---- dibujo del motor ----
        self.nema = NemaWidget(nombre, reduccion_interna, reduccion_externa,
                               angulo_paso_salida, modelo)

        # ---- entradas: objetivo, rpm mínima, rpm máxima, aceleración ----
        self.spin_objetivo = QDoubleSpinBox()
        self.spin_objetivo.setRange(-100000, 100000)
        self.spin_objetivo.setDecimals(3)
        self.spin_objetivo.setValue(OBJETIVO_INICIAL)
        self.entradas_rampa = []
        for valor in rampa:
            spin = QDoubleSpinBox()
            spin.setRange(0.01, 2000)      # el 28BYJ-48 trabaja por debajo de 1 rpm
            spin.setDecimals(2)
            spin.setValue(valor)
            self.entradas_rampa.append(spin)
        self.entradas = [self.spin_objetivo] + self.entradas_rampa
        for spin in self.entradas:
            spin.setMinimumWidth(95)
            spin.valueChanged.connect(lambda _v: self.cambiado.emit(self.indice))

        self.etiqueta_equiv = QLabel()
        self.etiqueta_equiv.setWordWrap(False)
        self.etiqueta_equiv.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # ---- datos en vivo ----
        self.valores = {}
        for campo, unidad in CAMPOS_DATOS:
            valor = QLabel("0.00")
            valor.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            valor.setStyleSheet("font-weight:600;")
            self.valores[campo] = (valor, unidad)

        # ---- curvas en el perfil común (se crean en crear_curvas) ----
        self.color = COLORES[indice % len(COLORES)]
        self.color_real = COLORES_REAL[indice % len(COLORES_REAL)]

    def crear_curvas(self, plot):
        """Añade las curvas de este motor al gráfico de perfil compartido."""
        c = QColor(self.color)
        self.curva_plan = plot.plot(
            [], [], pen=pg.mkPen(self.color, width=2), fillLevel=0,
            fillBrush=pg.mkBrush(c.red(), c.green(), c.blue(), 40),
            name=f"{self.nombre} previsto")
        self.curva_real = plot.plot(
            [], [], pen=pg.mkPen(self.color_real, width=2, style=Qt.DashLine),
            autoDownsample=True, downsampleMethod="peak", clipToView=True,
            name=f"{self.nombre} medido")

    def set_value(self, campo, valor, decimales=2):
        etiqueta, unidad = self.valores[campo]
        etiqueta.setText(f"{valor:.{decimales}f} {unidad}" if unidad else f"{valor:.{decimales}f}")

    def mostrar_perfil(self, p):
        """Dibuja el perfil previsto."""
        if p["forma"] == "quieto":
            self.curva_plan.setData([], [])
            return

        vmin, vp, t1, tc, T = p["rpm_min"], p["rpm_pico"], p["t1"], p["tc"], p["T"]
        t2 = t1 + tc
        if tc > 0:
            self.curva_plan.setData([0, 0, t1, t2, T, T], [0, vmin, vp, vp, vmin, 0])
        else:
            self.curva_plan.setData([0, 0, t1, T, T], [0, vmin, vp, vmin, 0])

    def mostrar_real(self, t, rpm):
        self.curva_real.setData(t, rpm, skipFiniteCheck=True)

    def limpiar_real(self):
        self.curva_real.setData([], [])


# ============================================================
# VENTANA PRINCIPAL
# ============================================================

class BrazoRobotico(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Brazo robótico · Control y monitorización")
        self.resize(1366, 728)
        self.setMinimumSize(1000, 600)
        self.worker = None

        self.angulo = [0.0] * N
        self.angulo_anterior = [None] * N
        self.instante_anterior = [None] * N
        self.velocidad = [0.0] * N       # grados/s, con signo
        self.pps = [0.0] * N
        self.rpm_motor = [0.0] * N
        self.rpm_salida = [0.0] * N
        self.objetivo = [0.0] * N
        self.posicion_pasos = [0] * N
        self.ajustes = QSettings("BrazoRobotico", "ControlQt")
        self.rampa = self.cargar_rampas()   # rpm del rotor, rpm/s (últimas usadas)
        self.direccion = [1] * N
        self.t0 = time.monotonic()
        self.historial_t = deque(maxlen=MAX_MUESTRAS)
        self.historial_ang = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]
        self.historial_vel = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]
        self.historial_rpm = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]
        self.historial_pps = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]
        self.historial_periodo = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]  # us entre pasos
        self.historial_dir = [deque(maxlen=MAX_MUESTRAS) for _ in range(N)]      # 1 = +DIR, 0 = -DIR
        self.pos_raw_previa = [None] * N
        self.grabando = False
        self.t_telemetria = 0.0
        self.graficas_pendientes = False
        self.ultimo_mensaje = "Desconectado"

        # ---- mando ----
        self.mando = Mando()
        self.mando_presente = False
        self.mando_proximo_sondeo = 0.0
        self.mando_b_previo = False
        self.jog_dirs = (0,) * N
        self.jog_ultimo_cmd = 0.0
        self.jog_usado = False        # el último movimiento vino del mando
        self.jog_bloqueado = False    # tras STOP, ignora el stick hasta que vuelva al centro
        self.jog_epoch = 0

        self.vista_congelada = False      # True tras MOVER: se conserva el plan para compararlo con lo real
        self.posicion_vista = (0,) * N
        self.xmax_vista = 1.0
        self.pulsos_t = [np.zeros(0) for _ in range(N)]     # instantes de cada paso estimado (s)
        self.pulsos_dir = [1] * N
        self.pulsos_total = 1.0
        self.pico_plan = 1.0

        self.crear_interfaz()
        self.aplicar_estilo()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.actualizar_pantalla)
        self.timer.start(PERIODO_FRAME_MS)
        self.timer_graficas = QTimer(self)
        self.timer_graficas.setTimerType(Qt.PreciseTimer)
        self.timer_graficas.timeout.connect(self.actualizar_graficas)
        self.timer_graficas.start(PERIODO_FRAME_MS)
        self.timer_mando = QTimer(self)
        self.timer_mando.timeout.connect(self.actualizar_mando)
        self.timer_mando.start(20)

    def cargar_rampas(self):
        """Últimas rampas (mín, máx, aceleración) guardadas; si no hay, las de config_brazo.py."""
        rampas = []
        for i, inicial in enumerate(RPM_RAMPA_INICIAL):
            valores = list(inicial)
            guardado = self.ajustes.value(f"rampa/{NOMBRES[i]}", None)
            try:
                if guardado is not None:
                    leidos = [float(v) for v in guardado]
                    if len(leidos) == 3 and all(0.01 <= v <= 2000 for v in leidos):
                        valores = leidos
            except (TypeError, ValueError):
                pass
            rampas.append(valores)
        return rampas

    def guardar_rampas(self):
        for i in range(N):
            minima, maxima, acel = (spin.value() for spin in self.entradas_rampa[i])
            self.ajustes.setValue(f"rampa/{NOMBRES[i]}", [minima, maxima, acel])
        self.ajustes.sync()

    def crear_interfaz(self):
        central = QWidget()
        self.setCentralWidget(central)
        principal = QVBoxLayout(central)
        principal.setContentsMargins(6, 6, 6, 6)
        principal.setSpacing(4)

        # Barra superior de conexion.
        barra = QHBoxLayout()
        titulo = QLabel("BRAZO ROBÓTICO")
        titulo.setObjectName("tituloPrincipal")
        barra.addWidget(titulo)
        barra.addSpacing(20)
        self.puerto = QComboBox()
        self.puerto.setEditable(True)
        self.puerto.setMinimumWidth(110)
        self.actualizar_puertos()
        barra.addWidget(self.puerto)
        actualizar = QPushButton("Actualizar puertos")
        actualizar.clicked.connect(self.actualizar_puertos)
        barra.addWidget(actualizar)
        self.boton_conectar = QPushButton("Conectar")
        self.boton_conectar.clicked.connect(self.conectar)
        barra.addWidget(self.boton_conectar)
        self.estado_conexion = QLabel("DESCONECTADO")
        self.estado_conexion.setStyleSheet(f"color:{ROJO};font-weight:bold;")
        barra.addWidget(self.estado_conexion)
        barra.addStretch()
        barra.addWidget(QLabel("115200 baudios · RAMPS 1.4 · DRV8825 + ULN2003"))
        principal.addLayout(barra)

        # Acciones globales.
        acciones = QHBoxLayout()
        mover = QPushButton("MOVER")
        mover.setObjectName("botonPrincipal")
        mover.clicked.connect(self.mover)
        stop = QPushButton("STOP")
        stop.clicked.connect(self.detener)
        zero = QPushButton("ZERO")
        zero.clicked.connect(self.poner_cero)
        status = QPushButton("STATUS")
        status.clicked.connect(lambda: self.enviar("STATUS"))
        for boton in (mover, stop, zero, status):
            acciones.addWidget(boton)
        acciones.addSpacing(12)
        self.check_mando = QCheckBox("Mando")
        self.check_mando.setChecked(True)
        self.check_mando.setEnabled(self.mando.disponible)
        self.check_mando.setToolTip(
            "Stick izq.: ←/→ BASE, ↑/↓ LINK1\n"
            "Stick der.: ←/→ LINK2, ↑/↓ LINK3\n"
            "RT / LT: LINK4 (+ / -)\n"
            "B: STOP")
        self.check_mando.toggled.connect(lambda on: on or self.jog_parar())
        acciones.addWidget(self.check_mando)
        self.etiqueta_mando = QLabel("Mando: no disponible (solo Windows)"
                                     if not self.mando.disponible else "Mando: buscando...")
        self.etiqueta_mando.setStyleSheet(f"color:{SECUNDARIO};")
        acciones.addWidget(self.etiqueta_mando)
        acciones.addStretch()
        principal.addLayout(acciones)

        # Un objeto por motor; la ventana reparte sus widgets en dos paneles.
        self.tarjetas = [MotorCard(i, nombre, MODELOS[i], REDUCCION_INTERNA[i],
                                   REDUCCION_EXTERNA[i], ANGULO_PASO_SALIDA[i], self.rampa[i])
                         for i, nombre in enumerate(NOMBRES)]
        for tarjeta in self.tarjetas:
            tarjeta.cambiado.connect(self.al_cambiar_entrada)
        self.entrada_objetivo = [t.spin_objetivo for t in self.tarjetas]
        self.entradas_rampa = [t.entradas_rampa for t in self.tarjetas]
        self.etiquetas_rampa = [t.etiqueta_equiv for t in self.tarjetas]

        cuerpo = QHBoxLayout()

        # ---- Panel izquierdo: ambos motores y una tabla con una columna por motor ----
        izquierdo = QFrame()
        izquierdo.setObjectName("panel")
        lay_izq = QVBoxLayout(izquierdo)
        lay_izq.setContentsMargins(6, 6, 6, 6)
        lay_izq.setSpacing(4)
        motores = QHBoxLayout()
        for tarjeta in self.tarjetas:
            motores.addWidget(tarjeta.nema)
        lay_izq.addLayout(motores)

        tabla = QGridLayout()
        tabla.setVerticalSpacing(2)
        tabla.setColumnStretch(0, 2)
        for col in range(1, N + 1):
            tabla.setColumnStretch(col, 3)
        for col, tarjeta in enumerate(self.tarjetas, start=1):
            cabecera = QLabel(tarjeta.nombre)
            cabecera.setObjectName("tituloPanel")
            cabecera.setAlignment(Qt.AlignCenter)
            tabla.addWidget(cabecera, 0, col)
        fila = 1
        nombres_entrada = ("Objetivo (°)", "Rotor mín (rpm)", "Rotor máx (rpm)", "Aceleración (rpm/s)")
        for k, texto in enumerate(nombres_entrada):
            tabla.addWidget(QLabel(texto), fila, 0)
            for col, tarjeta in enumerate(self.tarjetas, start=1):
                tabla.addWidget(tarjeta.entradas[k], fila, col)
            fila += 1
        etiqueta = QLabel("Máx. (pps · rpm salida)")
        etiqueta.setStyleSheet(f"color:{SECUNDARIO};")
        tabla.addWidget(etiqueta, fila, 0)
        for col, tarjeta in enumerate(self.tarjetas, start=1):
            tabla.addWidget(tarjeta.etiqueta_equiv, fila, col)
        fila += 1
        linea = QFrame()
        linea.setFrameShape(QFrame.HLine)
        linea.setStyleSheet("background:#344252; max-height:1px; border:none;")
        tabla.addWidget(linea, fila, 0, 1, N + 1)
        fila += 1
        for campo, _unidad in CAMPOS_DATOS:
            etiqueta = QLabel(campo)
            etiqueta.setStyleSheet(f"color:{SECUNDARIO};")
            tabla.addWidget(etiqueta, fila, 0)
            for col, tarjeta in enumerate(self.tarjetas, start=1):
                tabla.addWidget(tarjeta.valores[campo][0], fila, col)
            fila += 1
        lay_izq.addLayout(tabla)
        lay_izq.addStretch(1)
        cuerpo.addWidget(izquierdo, 0)

        # ---- Panel derecho: perfil de velocidad previsto de cada motor ----
        derecho = QFrame()
        derecho.setObjectName("panel")
        lay_der = QVBoxLayout(derecho)
        lay_der.setContentsMargins(6, 6, 6, 6)
        lay_der.setSpacing(3)
        titulo_perfil = QLabel("Perfil de velocidad · rotor (rpm) · previsto vs. medido")
        titulo_perfil.setObjectName("tituloPanel")
        lay_der.addWidget(titulo_perfil)

        # Un solo gráfico de perfil con los dos motores.
        self.plot_perfil = pg.PlotWidget()
        self.plot_perfil.setBackground(PANEL_2)
        self.plot_perfil.setLabel("bottom", "Tiempo desde el comando MOVE", units="s")
        self.plot_perfil.setLabel("left", "Velocidad del rotor (rpm)")
        self.plot_perfil.showGrid(x=True, y=True, alpha=0.2)
        self.plot_perfil.setMouseEnabled(True, False)
        self.plot_perfil.setMinimumHeight(130)
        self.plot_perfil.addLegend(offset=(-10, 10))
        for tarjeta in self.tarjetas:
            tarjeta.crear_curvas(self.plot_perfil)
        lay_der.addWidget(self.plot_perfil, 3)

        # Pulsos STEP/DIR estimados debajo. Zoom del tiempo INDEPENDIENTE del perfil.
        fila_zoom = QHBoxLayout()
        boton = QPushButton("Perfil: ajustar")
        boton.clicked.connect(self.ajustar_perfil)
        fila_zoom.addWidget(boton)
        fila_zoom.addSpacing(16)
        fila_zoom.addWidget(QLabel("Zoom pulsos (independiente):"))
        for texto, destino in (("Todo", "todo"), ("Inicio 100 ms", "inicio"),
                               ("Centro 100 ms", "centro"), ("Final 100 ms", "final")):
            boton = QPushButton(texto)
            boton.clicked.connect(lambda checked=False, d=destino: self.zoom_tiempo(d))
            fila_zoom.addWidget(boton)
        fila_zoom.addStretch()
        lay_der.addLayout(fila_zoom)
        self.plot_pulsos = self.crear_plot_pulsos()
        self.plot_pulsos.getViewBox().sigXRangeChanged.connect(
            lambda *_: self.actualizar_pulsos_plot())
        lay_der.addWidget(self.plot_pulsos, 3)
        cuerpo.addWidget(derecho, 1)
        principal.addLayout(cuerpo, 1)

        for i in range(N):
            self.actualizar_equivalencia(i)
        self.actualizar_vista_previa(forzar=True)

        # Graficas: cada una en su propia ventana.
        self.plot_ang = self.crear_plot("Ángulo de articulación (salida)", "Ángulo (°)")
        self.plot_vel = self.crear_plot("Velocidad angular de salida", "Velocidad (°/s)")
        self.plot_rpm = self.crear_plot_rpm()
        self.ventanas = [
            VentanaGrafica("Ángulos", self.plot_ang, self),
            VentanaGrafica("Velocidad angular", self.plot_vel, self),
            VentanaGrafica("RPM entrada / salida", self.plot_rpm, self),
        ]
        acciones.addWidget(QLabel("Gráficas:"))
        for ventana in self.ventanas:
            boton = QPushButton(ventana.windowTitle())
            boton.clicked.connect(lambda checked=False, v=ventana: self.mostrar_ventana(v))
            acciones.addWidget(boton)

        self.mensaje = QLabel("Listo. Conecta Arduino o el simulador serial.")
        self.mensaje.setObjectName("barraEstado")
        principal.addWidget(self.mensaje)

    def crear_plot(self, titulo, eje_y):
        widget = pg.PlotWidget()
        widget.setBackground(PANEL_2)
        widget.setTitle(titulo, color=TEXTO, size="11pt")
        widget.setLabel("bottom", "Tiempo", units="s")
        widget.setLabel("left", eje_y)
        widget.showGrid(x=True, y=True, alpha=0.25)
        widget.addLegend()
        widget.setClipToView(True)
        widget.getViewBox().setAutoVisible(y=True)
        widget.enableAutoRange(axis="y")
        widget.getViewBox().setDefaultPadding(0.04)
        for i, nombre in enumerate(NOMBRES):
            widget.plot([], [], pen=pg.mkPen(COLORES[i], width=2), name=nombre)
        return widget

    def crear_plot_rpm(self):
        widget = pg.PlotWidget()
        widget.setBackground(PANEL_2)
        widget.setTitle("RPM · rotor (línea continua) y eje de salida (punteada)",
                        color=TEXTO, size="11pt")
        widget.setLabel("bottom", "Tiempo", units="s")
        widget.setLabel("left", "RPM")
        widget.showGrid(x=True, y=True, alpha=0.25)
        widget.addLegend()
        widget.setClipToView(True)
        widget.getViewBox().setAutoVisible(y=True)
        widget.enableAutoRange(axis="y")
        for i, nombre in enumerate(NOMBRES):
            widget.plot([], [], pen=pg.mkPen(COLORES[i], width=2), name=f"{nombre} rotor")
        for i, nombre in enumerate(NOMBRES):
            widget.plot([], [], pen=pg.mkPen(COLORES[i], width=2, style=Qt.DashLine),
                        name=f"{nombre} salida")
        return widget

    def mostrar_ventana(self, ventana):
        ventana.show()
        ventana.raise_()
        ventana.activateWindow()

    def mostrar_graficas(self):
        for k, ventana in enumerate(self.ventanas):
            ventana.move(self.x() + 90 + 45 * k, self.y() + 110 + 45 * k)
            ventana.show()

    def crear_plot_pulsos(self):
        """Pulsos STEP/DIR ESTIMADOS con los datos de entrada (objetivo, rpm mín/máx,
        aceleración). Filas de arriba abajo: STEP y DIR de cada motor.
        Eje izquierdo: nombre de cada señal. Eje derecho: referencia lógica 0 / 1 de cada fila
        (en DIR: 1 = +DIR, 0 = −DIR). Su zoom de tiempo es independiente del perfil."""
        widget = pg.PlotWidget()
        widget.setBackground(PANEL_2)
        widget.setTitle("Pulsos STEP / DIR estimados", color=TEXTO, size="10pt")
        widget.setLabel("bottom", "Tiempo estimado desde el comando MOVE (zoom propio) · "
                                  "pulso dibujado con ancho T/2; el real dura 5 µs", units="s")
        widget.setLabel("right", "Nivel lógico (0 / 1)")
        widget.showGrid(x=True, y=False, alpha=0.25)
        widget.setMouseEnabled(True, False)
        widget.setMinimumHeight(220)
        # Base vertical de cada fila (altura 1 cada una).
        self.fila_y = {}
        for k, nombre in enumerate(NOMBRES):
            base = (N - 1 - k) * 3.0
            self.fila_y[f"{nombre} STEP"] = base + 1.5
            self.fila_y[f"{nombre} DIR"] = base
        widget.setYRange(-0.3, N * 3.0 - 0.2, padding=0)
        widget.getAxis("left").setTicks([[(y + 0.5, nombre) for nombre, y in self.fila_y.items()]])
        widget.getAxis("left").setWidth(85)
        eje_der = widget.getAxis("right")
        widget.showAxis("right")
        marcas = []
        for y in self.fila_y.values():
            marcas += [(y, "0"), (y + 1, "1")]
        eje_der.setTicks([marcas])
        # Línea de referencia del nivel 0 de cada fila.
        for y in self.fila_y.values():
            widget.addItem(pg.InfiniteLine(pos=y, angle=0,
                                           pen=pg.mkPen("#46586c", width=1, style=Qt.DotLine)))
        colores = COLORES
        self.curvas_pulsos = []     # pulsos individuales (con zoom suficiente)
        self.bandas_pulsos = []     # envolvente cuando hay demasiados pulsos en pantalla
        self.curvas_dir = []
        for i, nombre in enumerate(NOMBRES):
            c = QColor(colores[i])
            self.bandas_pulsos.append(widget.plot(
                [], [], pen=pg.mkPen(colores[i], width=1), fillLevel=self.fila_y[f"{nombre} STEP"],
                fillBrush=pg.mkBrush(c.red(), c.green(), c.blue(), 110)))
            self.curvas_pulsos.append(widget.plot([], [], pen=pg.mkPen(colores[i], width=1.5),
                                                  connect="all"))
            self.curvas_dir.append(widget.plot([], [], pen=pg.mkPen(colores[i], width=2.5)))
        return widget

    def ajustar_perfil(self):
        """Encuadra el perfil completo (previsto + medido)."""
        self.plot_perfil.setXRange(0, self.xmax_vista, padding=0)
        self.plot_perfil.setYRange(0, self.pico_plan * 1.2, padding=0)

    def zoom_tiempo(self, destino):
        """Ajusta SOLO la ventana de tiempo del gráfico de pulsos."""
        total = max(self.pulsos_total, 0.2)
        ancho = 0.1
        if destino == "todo":
            x0, x1 = 0.0, total * 1.02
        elif destino == "inicio":
            x0, x1 = 0.0, ancho
        elif destino == "centro":
            x0, x1 = total / 2 - ancho / 2, total / 2 + ancho / 2
        else:
            x0, x1 = total - ancho, total
        self.plot_pulsos.setXRange(x0, x1, padding=0)

    def aplicar_estilo(self):
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background:{FONDO}; color:{TEXTO}; font-family:'Segoe UI'; font-size:9pt; }}
            QGroupBox {{ background:{PANEL}; border:1px solid #344252; border-radius:7px; margin-top:9px; padding:8px; font-weight:bold; }}
            QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 5px; color:{TEXTO}; }}
            QFrame#panel {{ background:{PANEL}; border:1px solid #344252; border-radius:8px; }}
            QLabel#tituloPrincipal {{ font-size:14pt; font-weight:700; }}
            QLabel#tituloPanel {{ font-size:11pt; font-weight:700; }}
            QLabel#barraEstado {{ background:{PANEL}; padding:4px 7px; border-radius:5px; color:{SECUNDARIO}; }}
            QPushButton {{ background:#344252; border:1px solid #46586c; border-radius:5px; padding:4px 10px; }}
            QPushButton:hover {{ background:#40536a; }}
            QPushButton#botonPrincipal {{ background:#176b50; font-weight:bold; min-width:90px; }}
            QComboBox, QDoubleSpinBox {{ background:{PANEL_2}; border:1px solid #46586c; border-radius:4px; padding:2px 4px; }}
            QTabWidget::pane {{ border:1px solid #344252; background:{PANEL_2}; }}
            QTabBar::tab {{ background:{PANEL}; padding:7px 15px; }}
            QTabBar::tab:selected {{ background:#344252; }}
        """)

    def actualizar_puertos(self):
        actual = self.puerto.currentText() if hasattr(self, "puerto") else PUERTO_INICIAL
        disponibles = [p.device for p in list_ports.comports()]
        self.puerto.clear()
        self.puerto.addItems(disponibles)
        self.puerto.setCurrentText(actual if actual else PUERTO_INICIAL)

    def conectar(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.detener = True
            self.worker.wait(1000)
            self.worker = None
            self.boton_conectar.setText("Conectar")
            self.estado_conexion.setText("DESCONECTADO")
            self.estado_conexion.setStyleSheet(f"color:{ROJO};font-weight:bold;")
            self.ultimo_mensaje = "Puerto serial desconectado"
            return

        puerto = self.puerto.currentText().strip()
        self.worker = SerialWorker(puerto, BAUDIOS)
        self.worker.conectado.connect(self.al_conectar)
        self.worker.desconectado.connect(self.al_desconectar)
        self.worker.linea_recibida.connect(self.procesar_linea)
        self.worker.error.connect(self.error_serial)
        self.worker.start()
        self.boton_conectar.setEnabled(False)
        self.mensaje.setText(f"Abriendo {puerto}...")

    def al_conectar(self, puerto):
        self.boton_conectar.setEnabled(True)
        self.boton_conectar.setText("Desconectar")
        self.estado_conexion.setText(f"CONECTADO · {puerto}")
        self.estado_conexion.setStyleSheet(f"color:{VERDE};font-weight:bold;")
        self.mensaje.setText("Conectado. Recibiendo telemetría STATUS.")
        # El firmware arranca con valores por defecto: se activa su telemetría y se envían las rampas.
        self.enviar(f"TELEM {PERIODO_TELEMETRIA_MS}")
        for motor in range(N):
            self.aplicar_rampa(motor)

    def al_desconectar(self):
        self.boton_conectar.setEnabled(True)
        self.boton_conectar.setText("Conectar")
        self.estado_conexion.setText("DESCONECTADO")
        self.estado_conexion.setStyleSheet(f"color:{ROJO};font-weight:bold;")

    def error_serial(self, texto):
        self.mensaje.setText("Error serial: " + texto)

    def enviar(self, comando):
        if self.worker is not None and self.worker.isRunning():
            self.worker.enviar(comando)
            self.mensaje.setText("TX  " + comando)
        else:
            self.mensaje.setText("Conecta primero el puerto serial.")

    def mover(self):
        objetivos = [spin.value() for spin in self.entrada_objetivo]
        self.objetivo = list(objetivos)
        conectado = self.worker is not None and self.worker.isRunning()
        for motor in range(N):
            self.aplicar_rampa(motor)       # lo que se ve en pantalla es lo que se envía
        self.jog_usado = False
        self.vista_congelada = False
        self.actualizar_vista_previa(forzar=True)   # plan con la posición real de partida
        self.vista_congelada = True                 # se conserva para compararlo con lo medido
        if conectado:
            self.iniciar_grabacion()
        self.enviar("MOVE " + " ".join(f"{a:.4f}" for a in objetivos))
    def al_cambiar_entrada(self, motor):
        self.vista_congelada = False
        self.actualizar_equivalencia(motor)
        self.actualizar_vista_previa(forzar=True)

    def actualizar_vista_previa(self, forzar=False):
        if self.vista_congelada and not forzar:
            return
        perfiles = []
        for i, tarjeta in enumerate(self.tarjetas):
            minima, maxima, acel = (spin.value() for spin in tarjeta.entradas_rampa)
            destino = redondear_paso(tarjeta.spin_objetivo.value() * PASOS_POR_GRADO[i])
            pasos = abs(destino - self.posicion_pasos[i])
            perfiles.append(calcular_perfil(pasos, minima, maxima, acel, PPS_POR_RPM[i]))
        # Mismo eje de tiempo en ambos motores para ver cuál termina antes.
        self.xmax_vista = max(max(p["T"] for p in perfiles) * 1.05, 1.0)
        for tarjeta, perfil in zip(self.tarjetas, perfiles):
            tarjeta.mostrar_perfil(perfil)
        pico = max(max(p["rpm_pico"], p["rpm_min"]) for p in perfiles)
        self.pico_plan = max(pico, 1.0)
        # Pulsos STEP/DIR estimados con los mismos datos de entrada.
        for i, perfil in enumerate(perfiles):
            self.pulsos_t[i] = tiempos_de_pasos(perfil)
            destino = redondear_paso(self.tarjetas[i].spin_objetivo.value() * PASOS_POR_GRADO[i])
            self.pulsos_dir[i] = 1 if destino - self.posicion_pasos[i] >= 0 else 0
        self.pulsos_total = max(max(p["T"] for p in perfiles), 0.1)
        self.plot_pulsos.setXRange(0, self.pulsos_total * 1.02, padding=0)
        self.actualizar_pulsos_plot()
        self.plot_perfil.setXRange(0, self.xmax_vista, padding=0)
        self.plot_perfil.setYRange(0, max(pico, 1.0) * 1.25, padding=0)
        self.posicion_vista = tuple(self.posicion_pasos)

    def iniciar_grabacion(self):
        """Borra la grabación anterior; los datos nuevos llegan crudos del firmware."""
        self.historial_t.clear()
        for serie in (self.historial_ang, self.historial_vel, self.historial_rpm,
                      self.historial_pps, self.historial_periodo, self.historial_dir):
            for d in serie:
                d.clear()
        self.pos_raw_previa = [None] * N
        self.velocidad = [0.0] * N
        self.pps = [0.0] * N
        self.rpm_motor = [0.0] * N
        self.rpm_salida = [0.0] * N
        self.grabando = True
        self.graficas_pendientes = True
        for tarjeta in self.tarjetas:
            tarjeta.limpiar_real()
        if self.worker is not None:
            self.worker.sondeo = False

    def finalizar_grabacion(self):
        self.grabando = False
        self.graficas_pendientes = True
        self.velocidad = [0.0] * N
        self.pps = [0.0] * N
        self.rpm_motor = [0.0] * N
        self.rpm_salida = [0.0] * N
        self.angulo_anterior = [None] * N
        self.instante_anterior = [None] * N
        if self.worker is not None:
            self.worker.sondeo = True

    def detener(self):
        self.jog_dirs = (0,) * N
        self.jog_bloqueado = True
        self.jog_epoch += 1
        self.enviar("STOP")
        # El firmware frena con rampa y responde "STOP" al terminar; si no llega, se cierra igual.
        QTimer.singleShot(8000, lambda: self.grabando and self.finalizar_grabacion())

    # ---------------- mando ----------------

    def jog_parar(self):
        """Frena con rampa si había un movimiento del mando en curso."""
        if not any(self.jog_dirs):
            return
        self.jog_dirs = (0,) * N
        self.jog_epoch += 1
        epoca = self.jog_epoch
        self.enviar("STOP")
        # Si la respuesta STOP no llega, se cierra la grabación (salvo que haya otro jog nuevo).
        QTimer.singleShot(8000, lambda: epoca == self.jog_epoch and self.grabando
                          and self.finalizar_grabacion())

    def actualizar_mando(self):
        if not self.mando.disponible or not self.check_mando.isChecked():
            return
        ahora = time.monotonic()
        if not self.mando_presente and ahora < self.mando_proximo_sondeo:
            return

        lectura = self.mando.leer()
        if lectura is None:
            if self.mando_presente:
                self.jog_parar()                 # se desconectó el mando: frena
                self.etiqueta_mando.setText("Mando: desconectado")
            elif self.etiqueta_mando.text() == "Mando: buscando...":
                pass
            self.mando_presente = False
            self.mando_proximo_sondeo = ahora + 1.0   # sondeo lento si no hay mando
            return
        if not self.mando_presente:
            self.mando_presente = True
            self.etiqueta_mando.setText(f"Mando: conectado ({self.mando.tipo})")

        ejes, botones = lectura

        # B = STOP (por flanco). El stick se ignora hasta volver al centro.
        b_actual = bool(botones & BOTON_STOP_MANDO)
        if b_actual and not self.mando_b_previo:
            self.detener()
        self.mando_b_previo = b_actual

        nuevas = tuple(direccion_con_histeresis(self.jog_dirs[i], ejes[i] * INVERTIR_MANDO[i])
                       for i in range(N))
        if self.jog_bloqueado:
            if any(nuevas):
                return
            self.jog_bloqueado = False
        if nuevas == self.jog_dirs or ahora - self.jog_ultimo_cmd < JOG_INTERVALO_MIN_S:
            return
        self.aplicar_jog(nuevas, ahora)

    def aplicar_jog(self, nuevas, ahora):
        conectado = self.worker is not None and self.worker.isRunning()
        if not conectado:
            self.mensaje.setText("Mando: conecta primero el puerto serial.")
            return
        self.jog_ultimo_cmd = ahora

        if not any(nuevas):
            self.jog_parar()
            return

        # Si se parte del reposo se envían las rampas de pantalla; en pleno movimiento no se tocan.
        if not self.grabando:
            for motor in range(N):
                self.aplicar_rampa(motor)
        # Ejes activos: objetivo lejano en su sentido. Resto: se quedan donde están.
        objetivos = []
        for i in range(N):
            if nuevas[i]:
                lejano = self.angulo[i] + nuevas[i] * JOG_RECORRIDO
                objetivos.append(max(-99000.0, min(99000.0, lejano)))
            else:
                objetivos.append(self.angulo[i])
        self.jog_dirs = nuevas
        self.jog_epoch += 1
        self.jog_usado = True
        self.objetivo = list(objetivos)
        self.vista_congelada = True
        self.iniciar_grabacion()
        self.enviar("MOVE " + " ".join(f"{a:.4f}" for a in objetivos))

    def sincronizar_objetivos(self, angulos):
        """Tras un jog, los campos «Objetivo» pasan a la posición final real."""
        for spin, a in zip(self.entrada_objetivo, angulos):
            spin.blockSignals(True)
            spin.setValue(a)
            spin.blockSignals(False)
        self.objetivo = list(angulos)
        self.vista_congelada = False
        self.actualizar_vista_previa(forzar=True)

    def actualizar_equivalencia(self, motor):
        minima, maxima, acel = (spin.value() for spin in self.entradas_rampa[motor])
        texto = f"{maxima * PPS_POR_RPM[motor]:,.0f} pps · {maxima / REDUCCION[motor]:.1f} rpm"
        etiqueta = self.etiquetas_rampa[motor]
        if maxima > RPM_RECOMENDADO_MAX[motor]:
            texto = "⚠ " + texto
            etiqueta.setStyleSheet(f"color:{NARANJA};")
            etiqueta.setToolTip("Por encima de este valor el motor pierde par y/o la Mega no genera los pulsos.")
        else:
            etiqueta.setStyleSheet(f"color:{SECUNDARIO};")
            etiqueta.setToolTip("")
        etiqueta.setText(texto)

    def aplicar_rampa(self, motor):
        minima, maxima, acel = (spin.value() for spin in self.entradas_rampa[motor])
        if minima > maxima:
            minima = maxima
            self.entradas_rampa[motor][0].setValue(minima)
        self.rampa[motor] = [minima, maxima, acel]
        self.guardar_rampas()
        # El firmware trabaja en micropasos/s: se convierte desde rpm del rotor.
        self.enviar(f"RAMP {NOMBRES[motor]} {minima * PPS_POR_RPM[motor]:.0f} "
                    f"{maxima * PPS_POR_RPM[motor]:.0f} {acel * PPS_POR_RPM[motor]:.0f}")

    def poner_cero(self):
        self.enviar("ZERO")
        self.objetivo = [0.0] * N
        for spin in self.entrada_objetivo:
            spin.setValue(0.0)
        self.vista_congelada = False
        self.actualizar_vista_previa(forzar=True)

    def procesar_linea(self, linea):
        partes = linea.split()
        if not partes:
            return
        try:
            clave = partes[0].upper()
            if clave == "T" and len(partes) >= 2 + 2 * N:
                if self.grabando:
                    valores = [int(p) for p in partes[1:2 + 2 * N]]
                    self.procesar_telemetria(valores[0], valores[1:1 + N], valores[1 + N:])
            elif clave in ("DONE", "STOP") and len(partes) >= 1 + N:
                if clave == "STOP" and any(self.jog_dirs):
                    return      # respuesta tardía de un STOP anterior: ya hay otro jog en curso
                angulos_fin = [float(p) for p in partes[1:1 + N]]
                self.actualizar_medidas(angulos_fin)
                self.finalizar_grabacion()
                if self.jog_usado and not any(self.jog_dirs):
                    self.jog_usado = False
                    self.sincronizar_objetivos(angulos_fin)
                detalle = " · ".join(f"{n} {a}°" for n, a in zip(NOMBRES, partes[1:1 + N]))
                titulo = "Movimiento completado" if clave == "DONE" else "Movimiento detenido"
                self.mensaje.setText(f"{titulo} · {detalle}")
            elif clave == "ERR":
                self.mensaje.setText("Firmware: " + linea)
            elif len(partes) >= N and not self.grabando:
                self.actualizar_medidas([float(p) for p in partes[:N]])     # STATUS
        except ValueError:
            # Ignora mensajes de inicio u otras líneas que no sean numéricas.
            pass

    def procesar_telemetria(self, t_us, pos, periodo):
        """Dato crudo del firmware: tiempo del microcontrolador, pasos contados y
        microsegundos reales entre los dos últimos pasos. No depende del reloj ni
        de la frecuencia de refresco de esta interfaz."""
        for i in range(N):
            previa = self.pos_raw_previa[i]
            if previa is not None and pos[i] != previa:
                self.direccion[i] = 1 if pos[i] > previa else -1
            elif previa is None:
                destino = self.objetivo[i] * PASOS_POR_GRADO[i]
                self.direccion[i] = 1 if destino >= pos[i] else -1
            self.pos_raw_previa[i] = pos[i]

            pps = 1_000_000.0 / periodo[i] if periodo[i] > 0 else 0.0
            self.pps[i] = pps
            self.angulo[i] = pos[i] / PASOS_POR_GRADO[i]
            self.posicion_pasos[i] = pos[i]
            self.velocidad[i] = self.direccion[i] * pps / PASOS_POR_GRADO[i]
            self.rpm_motor[i] = pps * 60.0 / PASOS_POR_REVOLUCION[i]
            self.rpm_salida[i] = self.rpm_motor[i] / REDUCCION[i]

        self.t_telemetria = time.monotonic()
        self.historial_t.append(t_us / 1_000_000.0)
        for i in range(N):
            self.historial_ang[i].append(self.angulo[i])
            self.historial_vel[i].append(self.velocidad[i])
            self.historial_rpm[i].append(self.rpm_motor[i])
            self.historial_pps[i].append(self.pps[i])
            self.historial_periodo[i].append(periodo[i])
            self.historial_dir[i].append(1 if self.direccion[i] > 0 else 0)
        self.graficas_pendientes = True

    def actualizar_medidas(self, nuevos):
        ahora = time.monotonic()
        for i in range(N):
            anterior = self.angulo_anterior[i]
            instante = self.instante_anterior[i]
            medir = True
            if anterior is not None and instante is not None:
                dt = ahora - instante
                if dt < 0.02:
                    # Muestras casi simultáneas (p. ej. DONE junto a un STATUS):
                    # dividir por un dt minúsculo daría picos falsos de velocidad.
                    medir = False
                else:
                    medida = (nuevos[i] - anterior) / dt
                    alpha = min(1.0, dt / 0.10)
                    self.velocidad[i] += alpha * (medida - self.velocidad[i])
            self.angulo[i] = nuevos[i]
            if medir:
                self.angulo_anterior[i] = nuevos[i]
                self.instante_anterior[i] = ahora
            self.posicion_pasos[i] = round(nuevos[i] * PASOS_POR_GRADO[i])
            self.pps[i] = abs(self.velocidad[i]) * PASOS_POR_GRADO[i]
            self.rpm_motor[i] = self.pps[i] * 60.0 / PASOS_POR_REVOLUCION[i]
            self.rpm_salida[i] = self.rpm_motor[i] / REDUCCION[i]
            if abs(self.velocidad[i]) > 0.01:
                self.direccion[i] = 1 if self.velocidad[i] > 0 else -1
            elif abs(self.objetivo[i] - self.angulo[i]) > 0.01:
                self.direccion[i] = 1 if self.objetivo[i] > self.angulo[i] else -1

    def actualizar_pantalla(self):
        if (not self.vista_congelada and not self.grabando
                and tuple(self.posicion_pasos) != self.posicion_vista):
            self.actualizar_vista_previa(forzar=True)    # cambió la posición de partida
        for i in range(N):
            tarjeta = self.tarjetas[i]
            error = self.objetivo[i] - self.angulo[i]
            tarjeta.set_value("Ángulo", self.angulo[i])
            tarjeta.set_value("Objetivo", self.objetivo[i])
            tarjeta.set_value("Error", error)
            tarjeta.set_value("Velocidad", self.velocidad[i])
            tarjeta.set_value("Frecuencia STEP", self.pps[i], 1)
            tarjeta.set_value("RPM motor", self.rpm_motor[i])
            tarjeta.set_value("RPM salida", self.rpm_salida[i])
            tarjeta.set_value("Posición", self.posicion_pasos[i], 0)
            visto = self.angulo[i]
            if self.grabando and self.t_telemetria and abs(self.velocidad[i]) > 0:
                visto += self.velocidad[i] * min(time.monotonic() - self.t_telemetria, 0.05)
                tope = self.objetivo[i]
                visto = min(visto, tope) if self.velocidad[i] > 0 else max(visto, tope)
            tarjeta.nema.actualizar(visto, self.rpm_motor[i])

    def actualizar_graficas(self):
        if not self.graficas_pendientes or not self.historial_t:
            return
        self.graficas_pendientes = False
        t = np.asarray(self.historial_t)
        x_max = max(float(t[-1]), 1.0)

        # Curva medida sobre el perfil previsto de cada motor.
        if x_max > self.xmax_vista:
            self.xmax_vista = x_max * 1.05
            self.plot_perfil.setXRange(0, self.xmax_vista, padding=0)
        for i, tarjeta in enumerate(self.tarjetas):
            tarjeta.mostrar_real(t, np.abs(np.asarray(self.historial_rpm[i])))
        pico_real = max(float(np.max(np.abs(np.asarray(self.historial_rpm[i])))) for i in range(N))
        self.plot_perfil.setYRange(0, max(self.pico_plan, pico_real) * 1.2, padding=0)

        for plot, series in ((self.plot_ang, self.historial_ang),
                             (self.plot_vel, self.historial_vel)):
            if not plot.isVisible():
                continue
            curvas = plot.listDataItems()
            for i in range(N):
                curvas[i].setData(t, np.asarray(series[i]), skipFiniteCheck=True)
            plot.setXRange(0.0, x_max, padding=0.02)

        if self.plot_rpm.isVisible():
            curvas = self.plot_rpm.listDataItems()
            for i in range(N):
                rotor = np.abs(np.asarray(self.historial_rpm[i]))
                curvas[i].setData(t, rotor, skipFiniteCheck=True)
                curvas[i + N].setData(t, rotor / REDUCCION[i], skipFiniteCheck=True)
            self.plot_rpm.setXRange(0.0, x_max, padding=0.02)

    def actualizar_pulsos_plot(self):
        """Dibuja los pulsos STEP estimados (instantes calculados desde el perfil previsto)
        solo en la ventana visible. Con zoom se ven pulsos individuales; si hay demasiados
        en pantalla se muestra la envolvente de actividad. DIR: 1 = +DIR, 0 = −DIR."""
        x0, x1 = self.plot_pulsos.getViewBox().viewRange()[0]
        partes = [f"{x0:.4g}–{x1:.4g} s ({(x1 - x0) * 1000:.1f} ms)"]
        denso = False
        for i, nombre in enumerate(NOMBRES):
            base_step = self.fila_y[f"{nombre} STEP"]
            base_dir = self.fila_y[f"{nombre} DIR"]
            t = self.pulsos_t[i]
            lo = max(int(np.searchsorted(t, x0)) - 1, 0)
            hi = min(int(np.searchsorted(t, x1)) + 1, t.size)
            seg = t[lo:hi]
            visibles = int(np.count_nonzero((seg >= x0) & (seg <= x1)))
            partes.append(f"{nombre} {visibles}/{t.size} pasos")

            if 0 < visibles <= MAX_PULSOS_VISTA and seg.size >= 1:
                per = np.diff(t)
                per = np.append(per, per[-1]) if per.size else np.array([1e-3])
                ancho = per[lo:hi] / 2.0
                xs = np.stack([seg, seg, seg + ancho, seg + ancho], axis=1).ravel()
                ys = np.tile([base_step, base_step + 1, base_step + 1, base_step], seg.size)
                self.curvas_pulsos[i].setData(xs, ys)
                self.bandas_pulsos[i].setData([], [])
            elif visibles > MAX_PULSOS_VISTA:
                denso = True
                self.curvas_pulsos[i].setData([], [])
                self.bandas_pulsos[i].setData([seg[0], seg[-1]], [base_step + 1, base_step + 1])
            else:
                self.curvas_pulsos[i].setData([], [])
                self.bandas_pulsos[i].setData([], [])

            # DIR: nivel constante durante el movimiento estimado (0 o 1 sobre su fila).
            if t.size:
                self.curvas_dir[i].setData([0.0, float(t[-1])],
                                           [base_dir + self.pulsos_dir[i]] * 2)
            else:
                self.curvas_dir[i].setData([], [])
        if denso:
            partes.append("acerca para ver pulsos")
        self.plot_pulsos.setTitle("Pulsos STEP/DIR estimados · " + " · ".join(partes),
                                  color=TEXTO, size="9pt")

    def closeEvent(self, event):
        self.guardar_rampas()
        if self.worker is not None and self.worker.isRunning():
            self.worker.detener = True
            self.worker.wait(1200)
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Brazo robotico")
    ventana = BrazoRobotico()
    ventana.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()