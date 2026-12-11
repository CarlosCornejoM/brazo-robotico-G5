"""Control del brazo robotico desde la consola de Python.

Escribe los comandos del protocolo tal cual y se envian por el puerto serial (COM4).
Todo lo que responde el Arduino (o simulador_nema.py) se imprime en pantalla.

Motores, en orden: BASE, LINK1, LINK2, LINK3, LINK4.

Comandos:
  MOVE <base> [link1 [link2 [link3 [link4]]]]
                                        mover a angulos absolutos (grados); los
                                        motores que no se indican conservan su objetivo
  RAMP <MOTOR> <min> <max> <acel>       rampa en pasos/s y pasos/s^2
  STATUS                                pedir los cinco angulos actuales
  STOP                                  frenar con rampa; responde STOP <angulos> al parar
  ZERO                                  poner la posicion actual como 0 (solo en reposo)
  TELEM <ms>                            telemetria cada <ms> (0 = apagada)
  salir                                 cerrar el programa
"""

import threading
import time

import serial

from config_brazo import BAUDIOS, PUERTO_CLIENTE as PUERTO


def escuchar(conexion):
    """Imprime todo lo que llega por el puerto serial."""
    while conexion.is_open:
        try:
            linea = conexion.readline().decode("ascii", errors="ignore").strip()
        except Exception:
            return
        if linea:
            print("<", linea)


conexion = serial.Serial(PUERTO, BAUDIOS, timeout=0.1)
time.sleep(2)                       # el Arduino se reinicia al abrir el puerto
threading.Thread(target=escuchar, args=(conexion,), daemon=True).start()

print(f"Conectado a {PUERTO}. Escribe un comando ('salir' para terminar).")
while True:
    comando = input("> ").strip()
    if comando.lower() == "salir":
        break
    if comando:
        conexion.write((comando + "\n").encode("ascii"))

conexion.close()