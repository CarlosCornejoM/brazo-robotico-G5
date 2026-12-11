"""Configuración común del brazo robótico (la usan control_robot*.py y el simulador).

Si cambias algo mecánico aquí, cambia lo mismo en control_velocidad.h
(ANGULO_PASO, MICROSTEP, REDUCCION_INTERNA, REDUCCION_EXTERNA y RAMPA_DEFECTO).
"""

from dataclasses import dataclass

# control_robot.py / control_robot_qt.py se conectan a COM4 (Arduino real, o el
# extremo COM4 de un par com0com cuyo otro extremo, COM3, abre el simulador).
PUERTO_CLIENTE = "COM10"
PUERTO_SIMULADOR = "COM6"
BAUDIOS = 115200

# Objetivo (grados) que propone la interfaz Qt al abrirse.
OBJETIVO_INICIAL = 180.0


@dataclass(frozen=True)
class MotorCfg:
    nombre: str
    modelo: str
    angulo_paso: float          # grados del rotor por cada micropaso/paso eléctrico
    microstep: int              # micropasos por paso (DRV8825: 4; ULN2003 medio paso: 1)
    modo_paso: str              # descripción del modo de paso del driver
    reduccion_interna: float    # reductora integrada en el motor (28BYJ-48: 64:1)
    reduccion_externa: float    # reductora añadida entre motor y articulación
    rampa_rpm: tuple            # rampa por defecto en rpm del rotor: (mínima, máxima, aceleración en rpm/s)
    pps_recomendado: float      # frecuencia máxima recomendada (par útil del motor)

    @property
    def pasos_por_revolucion(self):
        """Pasos eléctricos por vuelta del rotor (antes de las reductoras)."""
        return 360.0 / self.angulo_paso * self.microstep

    @property
    def pasos_por_revolucion_salida(self):
        """Pasos por vuelta del eje de salida del motor, incluida su reductora interna."""
        return self.pasos_por_revolucion * self.reduccion_interna

    @property
    def angulo_paso_salida(self):
        """Ángulo efectivo en el eje de salida por cada paso eléctrico."""
        return 360.0 / self.pasos_por_revolucion_salida

    @property
    def texto_microstep(self):
        """Modo de paso y micropasos por paso, para mostrar en pantalla."""
        return f"{self.modo_paso} (x{self.microstep})"

    @property
    def reduccion_total(self):
        """Relación total rotor -> articulación (interna × externa)."""
        return self.reduccion_interna * self.reduccion_externa

    @property
    def reduccion(self):
        """Alias de la relación total rotor -> articulación."""
        return self.reduccion_total

    @property
    def pasos_por_grado(self):
        """Pasos eléctricos necesarios por grado de giro de la articulación."""
        return self.pasos_por_revolucion * self.reduccion_total / 360.0

    @property
    def rampa_firmware(self):
        """La misma rampa en pasos/s y pasos/s² (como la envía la interfaz con RAMP)."""
        k = self.pasos_por_revolucion / 60.0
        minima, maxima, acel = (round(v * k) for v in self.rampa_rpm)
        return (float(max(minima, 1)), float(maxima), float(acel))


NEMA = dict(modelo="NEMA 17", angulo_paso=1.8, microstep=4, modo_paso="1/4 de paso",
            reduccion_interna=1.0, pps_recomendado=6000.0)
# 28BYJ-48 + ULN2003 en medio paso: 5.625° por cambio de fase del rotor.
# Su reductora integrada es nominalmente 64:1: el paso efectivo de salida es 5.625°/64.
BYJ = dict(modelo="28BYJ-48", angulo_paso=5.625, microstep=1, modo_paso="medio paso",
           reduccion_interna=64.0, pps_recomendado=1000.0)

MOTORES = (
    MotorCfg(nombre="BASE", reduccion_externa=20.0, rampa_rpm=(30.0, 400.0, 600.0), **NEMA),
    MotorCfg(nombre="LINK1", reduccion_externa=20.0, rampa_rpm=(30.0, 350.0, 600.0), **NEMA),
    MotorCfg(nombre="LINK2", reduccion_externa=4.0, rampa_rpm=(30.0, 300.0, 600.0), **BYJ),
    MotorCfg(nombre="LINK3", reduccion_externa=4.0, rampa_rpm=(30.0, 250.0, 600.0), **BYJ),
    MotorCfg(nombre="LINK4", reduccion_externa=4.0, rampa_rpm=(30.0, 200.0, 600.0), **BYJ),
)