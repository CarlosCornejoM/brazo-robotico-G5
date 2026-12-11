#ifndef CONTROL_BUZZER_H
#define CONTROL_BUZZER_H

#include <Arduino.h>

#ifndef BUZZER_PIN
  #define BUZZER_PIN 47
#endif

struct BuzzerPaso {
  uint16_t frecuencia;  // Hz; 0 = silencio
  uint16_t duracion;    // ms
};

// Prioridades: los avisos importantes pueden interrumpir los menos importantes.
static const uint8_t BUZZER_PRIO_COMANDO     = 1;
static const uint8_t BUZZER_PRIO_FIN         = 2;
static const uint8_t BUZZER_PRIO_STOP        = 3;
static const uint8_t BUZZER_PRIO_FIN_STOP    = 4;
static const uint8_t BUZZER_PRIO_ERROR       = 5;
static const uint8_t BUZZER_PRIO_COMUNICACION = 6;
static const uint8_t BUZZER_PRIO_LISTO       = 7;

// Inicio del sistema: dos tonos ascendentes.
static const BuzzerPaso BUZZER_PATRON_LISTO[] = {
  {1400, 100}, {0, 70}, {1900, 160}
};

// Una confirmacion por cada orden MOVE aceptada, no por cada motor.
static const BuzzerPaso BUZZER_PATRON_COMANDO[] = {
  {2300, 55}
};

// Se reproduce una sola vez cuando TERMINAN todos los motores del brazo.
static const BuzzerPaso BUZZER_PATRON_FIN[] = {
  {1200, 90}, {0, 60}, {1800, 150}
};

// STOP recibido: dos tonos descendentes.
static const BuzzerPaso BUZZER_PATRON_STOP[] = {
  {1500, 100}, {0, 60}, {850, 150}
};

// El frenado solicitado por STOP terminó.
static const BuzzerPaso BUZZER_PATRON_FIN_STOP[] = {
  {650, 190}
};

// Comando o parametros no validos.
static const BuzzerPaso BUZZER_PATRON_ERROR[] = {
  {650, 100}, {0, 70}, {650, 100}, {0, 70}, {650, 170}
};

// Trama serial demasiado larga.
static const BuzzerPaso BUZZER_PATRON_COMUNICACION[] = {
  {420, 180}, {0, 90}, {420, 180}, {0, 90}, {420, 240}
};

static const BuzzerPaso* buzzerPatronActual = nullptr;
static uint8_t buzzerCantidadPasos = 0;
static uint8_t buzzerPasoActual = 0;
static uint8_t buzzerPrioridadActual = 0;
static bool buzzerActivo = false;
static unsigned long buzzerInicioPaso = 0;

static void buzzerComenzarPaso() {
  if (!buzzerActivo || buzzerPatronActual == nullptr) return;

  const uint16_t frecuencia = buzzerPatronActual[buzzerPasoActual].frecuencia;
  if (frecuencia == 0) noTone(BUZZER_PIN);
  else tone(BUZZER_PIN, frecuencia);

  buzzerInicioPaso = millis();
}

static void buzzerEjecutarPatron(
  const BuzzerPaso* patron,
  uint8_t cantidad,
  uint8_t prioridad
) {
  if (patron == nullptr || cantidad == 0) return;

  // Una señal nueva solo reemplaza la actual si tiene mayor prioridad.
  if (buzzerActivo && prioridad <= buzzerPrioridadActual) return;

  buzzerPatronActual = patron;
  buzzerCantidadPasos = cantidad;
  buzzerPasoActual = 0;
  buzzerPrioridadActual = prioridad;
  buzzerActivo = true;
  buzzerComenzarPaso();
}

static void buzzerCancelar() {
  noTone(BUZZER_PIN);
  buzzerPatronActual = nullptr;
  buzzerCantidadPasos = 0;
  buzzerPasoActual = 0;
  buzzerPrioridadActual = 0;
  buzzerActivo = false;
}

inline void iniciarBuzzer() {
  pinMode(BUZZER_PIN, OUTPUT);
  buzzerCancelar();
}

inline void buzzerListo() {
  buzzerEjecutarPatron(BUZZER_PATRON_LISTO,
    sizeof(BUZZER_PATRON_LISTO) / sizeof(BUZZER_PATRON_LISTO[0]),
    BUZZER_PRIO_LISTO);
}

inline void buzzerComando() {
  buzzerEjecutarPatron(BUZZER_PATRON_COMANDO,
    sizeof(BUZZER_PATRON_COMANDO) / sizeof(BUZZER_PATRON_COMANDO[0]),
    BUZZER_PRIO_COMANDO);
}

inline void buzzerMovimientoCompletado() {
  buzzerEjecutarPatron(BUZZER_PATRON_FIN,
    sizeof(BUZZER_PATRON_FIN) / sizeof(BUZZER_PATRON_FIN[0]),
    BUZZER_PRIO_FIN);
}

inline void buzzerStopSolicitado() {
  buzzerEjecutarPatron(BUZZER_PATRON_STOP,
    sizeof(BUZZER_PATRON_STOP) / sizeof(BUZZER_PATRON_STOP[0]),
    BUZZER_PRIO_STOP);
}

inline void buzzerMovimientoDetenido() {
  buzzerEjecutarPatron(BUZZER_PATRON_FIN_STOP,
    sizeof(BUZZER_PATRON_FIN_STOP) / sizeof(BUZZER_PATRON_FIN_STOP[0]),
    BUZZER_PRIO_FIN_STOP);
}

inline void buzzerErrorComando() {
  buzzerEjecutarPatron(BUZZER_PATRON_ERROR,
    sizeof(BUZZER_PATRON_ERROR) / sizeof(BUZZER_PATRON_ERROR[0]),
    BUZZER_PRIO_ERROR);
}

inline void buzzerErrorComunicacion() {
  buzzerEjecutarPatron(BUZZER_PATRON_COMUNICACION,
    sizeof(BUZZER_PATRON_COMUNICACION) / sizeof(BUZZER_PATRON_COMUNICACION[0]),
    BUZZER_PRIO_COMUNICACION);
}

// Llamar continuamente desde loop(). No usa delay().
inline void actualizarBuzzer() {
  if (!buzzerActivo || buzzerPatronActual == nullptr) return;

  const unsigned long ahora = millis();
  const uint16_t duracion = buzzerPatronActual[buzzerPasoActual].duracion;
  if (ahora - buzzerInicioPaso < duracion) return;

  ++buzzerPasoActual;
  if (buzzerPasoActual >= buzzerCantidadPasos) {
    buzzerCancelar();
    return;
  }
  buzzerComenzarPaso();
}

#endif  // CONTROL_BUZZER_H