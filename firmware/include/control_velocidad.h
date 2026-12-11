#ifndef CONTROL_VELOCIDAD_H
#define CONTROL_VELOCIDAD_H

#include <Arduino.h>
#include <stdlib.h>
#include <math.h>

// ==================================================
// CONFIGURACION DEL BRAZO Y DE LOS MOTORES
// BASE y LINK1: NEMA 17 con DRV8825 en la RAMPS (STEP/DIR/EN).
// LINK2, LINK3 y LINK4: 28BYJ-48 con ULN2003 (4 bobinas, medio paso).
// ==================================================

#define NUM_MOTORES 5
#define NUM_MOTORES_DRV 2     // los motores 0..1 usan DRV8825; el resto, ULN2003

#define BASE 0
#define LINK1 1
#define LINK2 2
#define LINK3 3
#define LINK4 4

const char *const NOMBRES_MOTORES[NUM_MOTORES] = {"BASE", "LINK1", "LINK2", "LINK3", "LINK4"};

// DRV8825 (RAMPS 1.4: eje X = BASE, eje Y = LINK1).
const byte PIN_STEP[NUM_MOTORES_DRV] = {54, 60};
const byte PIN_DIR[NUM_MOTORES_DRV] = {55, 61};
const byte PIN_EN[NUM_MOTORES_DRV] = {38, 56};

// ULN2003 IN1..IN4 de LINK2, LINK3 y LINK4 (cabezal AUX-4 de la RAMPS).
// VERIFICA estos pines con tu cableado real.
const byte PINES_BOBINA[NUM_MOTORES - NUM_MOTORES_DRV][4] = {
  {23, 25, 27, 29},   // LINK2
  {31, 33, 35, 37},   // LINK3
  {39, 41, 43, 45}    // LINK4
};

// Medio paso del 28BYJ-48: 8 fases.
const byte SECUENCIA_MEDIO_PASO[8][4] = {
  {1, 0, 0, 0}, {1, 1, 0, 0}, {0, 1, 0, 0}, {0, 1, 1, 0},
  {0, 0, 1, 0}, {0, 0, 1, 1}, {0, 0, 0, 1}, {1, 0, 0, 1}
};

// Especificaciones de paso en el ROTOR (antes de las reductoras).
// 28BYJ-48: cada cambio de fase de la secuencia de medio paso mueve el rotor 5.625°.
// Su reductora interna nominal 64:1 deja 0.087890625° por paso en el eje de salida.
const float ANGULO_PASO[NUM_MOTORES] = {1.8f, 1.8f, 5.625f, 5.625f, 5.625f};
const byte MICROSTEP[NUM_MOTORES] = {4, 4, 1, 1, 1};
const float REDUCCION_INTERNA[NUM_MOTORES] = {1.0f, 1.0f, 64.0f, 64.0f, 64.0f};
// Reductoras AÑADIDAS entre el eje de salida del motor y la articulacion.
const float REDUCCION_EXTERNA[NUM_MOTORES] = {20.0f, 20.0f, 4.0f, 4.0f, 4.0f};

// Rampa por defecto: {velocidad minima pps, maxima pps, aceleracion pps/s}.
// Equivale a (rpm del rotor): BASE 30/400/600, LINK1 30/350/600,
// LINK2 30/300/600, LINK3 30/250/600, LINK4 30/200/600.
const float RAMPA_DEFECTO[NUM_MOTORES][3] = {
  {400.0f, 5333.0f, 8000.0f}, {400.0f, 4667.0f, 8000.0f},
  {32.0f, 320.0f, 640.0f}, {32.0f, 267.0f, 640.0f}, {32.0f, 213.0f, 640.0f}
};

const float ANGULO_MAXIMO = 100000.0f;                 // limite de un MOVE (grados)
const unsigned long ANCHO_PULSO_MICROS = 5;            // pulso STEP del DRV8825
const unsigned long LIBERAR_BOBINAS_US = 1000000UL;    // ULN2003: bobinas a 0 tras 1 s quieto (0 = nunca)
const unsigned long DESHABILITAR_DRIVER_US = 500000UL; // DRV8825: EN=HIGH tras 0.5 s quieto (0 = nunca)

// ==================================================
// ESTADO DE CADA MOTOR
// ==================================================

struct EstadoMotor {
  float velocidadMinima, velocidadMaxima, aceleracion, velocidadActual;
  long posicionPasos;
  unsigned long pasosRestantes;
  bool direccionPositiva;
  bool pulsoActivo;             // solo DRV8825
  bool bobinasActivas;          // solo ULN2003
  byte fase;                    // solo ULN2003 (0..7)
  unsigned long inicioPulso;
  unsigned long ultimoPaso;
  unsigned long intervaloPaso;  // us entre los dos ultimos pasos (dato crudo)
};

EstadoMotor motores[NUM_MOTORES];

// ==================================================
// CONVERSIONES
// ==================================================

float obtenerPasosPorGrado(byte motor) {
  // Los pasos se generan en el rotor; ambas reductoras convierten a grados de articulacion.
  float pasosPorRevolucionRotor = 360.0f / ANGULO_PASO[motor] * MICROSTEP[motor];
  float reduccionTotal = REDUCCION_INTERNA[motor] * REDUCCION_EXTERNA[motor];
  return pasosPorRevolucionRotor * reduccionTotal / 360.0f;
}

float obtenerAngulo(byte motor) {
  return (float)motores[motor].posicionPasos / obtenerPasosPorGrado(motor);
}

bool motorMoviendo(byte motor) {
  return motores[motor].pasosRestantes > 0 || motores[motor].pulsoActivo;
}

bool hayMovimiento() {
  for (byte m = 0; m < NUM_MOTORES; m++) {
    if (motorMoviendo(m)) return true;
  }
  return false;
}

// ==================================================
// BOBINAS DEL ULN2003
// ==================================================

void escribirBobinas(byte motor, byte fase) {
  const byte *pines = PINES_BOBINA[motor - NUM_MOTORES_DRV];
  for (byte i = 0; i < 4; i++) {
    digitalWrite(pines[i], SECUENCIA_MEDIO_PASO[fase][i]);
  }
  motores[motor].bobinasActivas = true;
}

void liberarBobinas(byte motor) {
  const byte *pines = PINES_BOBINA[motor - NUM_MOTORES_DRV];
  for (byte i = 0; i < 4; i++) digitalWrite(pines[i], LOW);
  motores[motor].bobinasActivas = false;
}

// ==================================================
// INICIALIZACION
// ==================================================

void iniciarControlMotores() {
  for (byte m = 0; m < NUM_MOTORES; m++) {
    EstadoMotor &mt = motores[m];
    mt.velocidadMinima = RAMPA_DEFECTO[m][0];
    mt.velocidadMaxima = RAMPA_DEFECTO[m][1];
    mt.aceleracion = RAMPA_DEFECTO[m][2];
    mt.velocidadActual = mt.velocidadMinima;
    mt.posicionPasos = 0;
    mt.pasosRestantes = 0;
    mt.direccionPositiva = true;
    mt.pulsoActivo = false;
    mt.bobinasActivas = false;
    mt.fase = 0;
    mt.inicioPulso = 0;
    mt.ultimoPaso = 0;
    mt.intervaloPaso = 0;
  }

  for (byte m = 0; m < NUM_MOTORES_DRV; m++) {
    pinMode(PIN_STEP[m], OUTPUT);
    pinMode(PIN_DIR[m], OUTPUT);
    pinMode(PIN_EN[m], OUTPUT);
    digitalWrite(PIN_STEP[m], LOW);
    digitalWrite(PIN_DIR[m], LOW);
    digitalWrite(PIN_EN[m], HIGH);     // EN en HIGH = driver deshabilitado hasta el primer MOVE
  }

  for (byte m = NUM_MOTORES_DRV; m < NUM_MOTORES; m++) {
    for (byte i = 0; i < 4; i++) {
      pinMode(PINES_BOBINA[m - NUM_MOTORES_DRV][i], OUTPUT);
    }
    liberarBobinas(m);
  }
}

// ==================================================
// CONFIGURAR RAMPA
// ==================================================

void configurarRampa(byte motor, float minima, float maxima, float aceleracionNueva) {
  EstadoMotor &mt = motores[motor];
  if (minima < 1.0f) minima = 1.0f;             // evita dividir entre cero
  if (maxima < minima) maxima = minima;
  if (aceleracionNueva < 1.0f) aceleracionNueva = 1.0f;

  mt.velocidadMinima = minima;
  mt.velocidadMaxima = maxima;
  mt.aceleracion = aceleracionNueva;
}

// ==================================================
// PREPARAR MOVIMIENTO ABSOLUTO
// ==================================================

void moverMotorA(byte motor, float anguloDestino) {
  EstadoMotor &mt = motores[motor];

  float pasosCalculados = anguloDestino * obtenerPasosPorGrado(motor);
  long destinoPasos = (long)(pasosCalculados + (pasosCalculados >= 0 ? 0.5f : -0.5f));
  long diferencia = destinoPasos - mt.posicionPasos;

  mt.direccionPositiva = diferencia >= 0;
  mt.pasosRestantes = (unsigned long)labs(diferencia);

  if (motor < NUM_MOTORES_DRV) {
    digitalWrite(PIN_DIR[motor], mt.direccionPositiva ? HIGH : LOW);
    if (mt.pasosRestantes > 0) digitalWrite(PIN_EN[motor], LOW);   // habilita el driver antes del primer paso
  } else if (mt.pasosRestantes > 0) {
    escribirBobinas(motor, mt.fase);            // despierta las bobinas antes del primer paso
  }

  mt.velocidadActual = mt.velocidadMinima;
  mt.ultimoPaso = micros();
  mt.intervaloPaso = 0;
}

// ==================================================
// ACTUALIZAR RAMPA DE VELOCIDAD
// ==================================================

void actualizarVelocidad(EstadoMotor &mt, unsigned long tiempoTranscurrido) {
  float tiempoSegundos = (float)tiempoTranscurrido / 1000000.0f;

  // 1) Rampa de subida: v aumenta con la aceleracion hasta la velocidad maxima.
  mt.velocidadActual += mt.aceleracion * tiempoSegundos;
  if (mt.velocidadActual > mt.velocidadMaxima) mt.velocidadActual = mt.velocidadMaxima;

  // 2) Curva de frenado: velocidad maxima permitida con estos pasos restantes
  //    para llegar a la velocidad minima justo al ultimo paso:
  //    v^2 = vmin^2 + 2 * a * pasosRestantes.
  //    Sirve igual para el final normal del movimiento y para STOP.
  float limiteFrenado = sqrtf(mt.velocidadMinima * mt.velocidadMinima +
                              2.0f * mt.aceleracion * (float)mt.pasosRestantes);
  if (mt.velocidadActual > limiteFrenado) mt.velocidadActual = limiteFrenado;

  if (mt.velocidadActual < mt.velocidadMinima) mt.velocidadActual = mt.velocidadMinima;
}

// ==================================================
// GENERAR PASOS DE UN MOTOR
// ==================================================

void actualizarMotor(byte motor) {
  EstadoMotor &mt = motores[motor];
  unsigned long ahora = micros();

  if (mt.pulsoActivo) {
    if (ahora - mt.inicioPulso >= ANCHO_PULSO_MICROS) {
      digitalWrite(PIN_STEP[motor], LOW);
      mt.pulsoActivo = false;
    }
    return;
  }

  if (mt.pasosRestantes == 0) {
    if (motor >= NUM_MOTORES_DRV && mt.bobinasActivas && LIBERAR_BOBINAS_US > 0 &&
        ahora - mt.ultimoPaso >= LIBERAR_BOBINAS_US) {
      liberarBobinas(motor);                    // evita calentar el 28BYJ-48 parado
    }
    if (motor < NUM_MOTORES_DRV && DESHABILITAR_DRIVER_US > 0 &&
        digitalRead(PIN_EN[motor]) == LOW &&
        ahora - mt.ultimoPaso >= DESHABILITAR_DRIVER_US) {
      digitalWrite(PIN_EN[motor], HIGH);        // suelta el NEMA parado (sin par de retencion)
    }
    return;
  }

  unsigned long tiempoTranscurrido = ahora - mt.ultimoPaso;
  unsigned long intervalo = (unsigned long)(1000000.0f / mt.velocidadActual);

  if (tiempoTranscurrido < intervalo) return;

  actualizarVelocidad(mt, tiempoTranscurrido);

  if (motor < NUM_MOTORES_DRV) {
    digitalWrite(PIN_STEP[motor], HIGH);
    mt.pulsoActivo = true;
    mt.inicioPulso = ahora;
  } else {
    mt.fase = (mt.fase + (mt.direccionPositiva ? 1 : 7)) & 7;
    escribirBobinas(motor, mt.fase);
  }

  mt.intervaloPaso = tiempoTranscurrido;        // intervalo real medido con micros()
  mt.ultimoPaso = ahora;

  if (mt.direccionPositiva) mt.posicionPasos++;
  else mt.posicionPasos--;

  mt.pasosRestantes--;
}

void actualizarMotores() {
  for (byte m = 0; m < NUM_MOTORES; m++) actualizarMotor(m);
}

// ==================================================
// DETENER (CON DESACELERACION) Y PONER A CERO
// ==================================================

// STOP no corta en seco: deja a cada motor solo los pasos necesarios para pasar de su
// velocidad actual a la minima con su aceleracion: n = (v^2 - vmin^2) / (2 a).
// La curva de frenado de actualizarVelocidad() hace el resto.
void detenerMotores() {
  for (byte m = 0; m < NUM_MOTORES; m++) {
    EstadoMotor &mt = motores[m];
    if (mt.pasosRestantes == 0) continue;

    float v = mt.velocidadActual;
    float necesarios = (v * v - mt.velocidadMinima * mt.velocidadMinima) / (2.0f * mt.aceleracion);
    unsigned long pasosFrenado = necesarios > 0.0f ? (unsigned long)ceilf(necesarios) : 0;

    if (pasosFrenado < mt.pasosRestantes) mt.pasosRestantes = pasosFrenado;
  }
}

void ponerMotoresEnCero() {
  for (byte m = 0; m < NUM_MOTORES; m++) motores[m].posicionPasos = 0;
}

#endif