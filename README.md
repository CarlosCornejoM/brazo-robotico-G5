# Brazo robótico

Proyecto de control, monitorización y cálculo cinemático de un brazo robótico de cinco articulaciones.

## Contenido

```text
brazo_robotico/
├── python/
│   ├── cinematica_directa_inversa.py
│   ├── config_brazo.py
│   ├── control_robot.py
│   └── control_robot_qt.py
├── firmware/
│   └── include/
│       ├── control_buzzer.h
│       └── control_velocidad.h
├── requirements.txt
└── README.md
```

### Aplicaciones Python

- `cinematica_directa_inversa.py`: herramienta de cálculo simbólico de cinemática directa e inversa y manipulación de expresiones.
- `control_robot.py`: control del brazo desde consola mediante comandos seriales.
- `control_robot_qt.py`: interfaz Qt para control y monitorización, con comunicación serial en un hilo separado y lectura de mandos compatibles con XInput/DirectInput en Windows.
- `config_brazo.py`: configuración compartida de motores, reducciones, pasos y rampas.

### Firmware Arduino

- `control_velocidad.h`: generación de pasos y rampas de velocidad para dos motores NEMA 17 con DRV8825 y tres motores 28BYJ-48 con ULN2003.
- `control_buzzer.h`: patrones de aviso acústico con prioridades y ejecución no bloqueante.

**Importante:** este repositorio contiene los dos encabezados de firmware recibidos, pero no incluye el archivo principal `.ino` ni otros archivos de comunicación del firmware. Para compilar el firmware completo, esos archivos deben incorporarse al proyecto.

## Requisitos

- Python 3.10 o superior.
- Windows para la detección de mandos XInput/DirectInput incluida en la interfaz Qt.
- Arduino Mega/RAMPS y los drivers indicados, para el hardware descrito por los encabezados.

Instala las dependencias de Python:

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Ejecución

Desde la raíz del repositorio:

```bash
python python/control_robot.py
```

Para abrir la interfaz gráfica:

```bash
python python/control_robot_qt.py
```

La herramienta de cinemática se ejecuta con:

```bash
python "python/cinematica_directa_inversa.py"
```

## Configuración de comunicación y motores

Edita `python/config_brazo.py` para ajustar el puerto serial, velocidad de comunicación, objetivo inicial y parámetros mecánicos.

La configuración entregada define cinco motores en este orden:

| Articulación | Motor | Reducción interna | Reducción externa |
|---|---|---:|---:|
| BASE | NEMA 17 | 1:1 | 20:1 |
| LINK1 | NEMA 17 | 1:1 | 20:1 |
| LINK2 | 28BYJ-48 | 64:1 | 4:1 |
| LINK3 | 28BYJ-48 | 64:1 | 4:1 |
| LINK4 | 28BYJ-48 | 64:1 | 4:1 |

Verifica el puerto COM y el cableado antes de energizar o mover el brazo. Los pines definidos en `control_velocidad.h` deben coincidir con el cableado físico.

## Protocolo serial

La consola documenta estos comandos:

- `MOVE <base> [link1 [link2 [link3 [link4]]]]`: destinos absolutos en grados.
- `RAMP <MOTOR> <min> <max> <acel>`: configura la rampa en pasos/s y pasos/s².
- `STATUS`: solicita las posiciones actuales.
- `STOP`: detiene con desaceleración.
- `ZERO`: establece la posición actual como cero, en reposo.
- `TELEM <ms>`: configura el periodo de telemetría; `0` la desactiva.

## Notas

- `config_brazo.py` es la fuente común de configuración para las aplicaciones Python.
- Mantén sincronizados los parámetros mecánicos de `config_brazo.py` y `control_velocidad.h`.
- No se incluye una licencia de distribución; añade una cuando definas los términos de uso del proyecto.
