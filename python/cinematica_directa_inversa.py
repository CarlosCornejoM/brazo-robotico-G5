import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog
import math
import re
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import sympy as sp
from sympy import sin, cos, pi, Matrix, eye, Symbol

# ============================================================
# Notacion S1..Sn / C1..Cn (n articulaciones ARBITRARIAS, sin
# limite fijo) y tambien compuesta tipo S23, C23, S2-3, etc.
# (sumas/restas de indices 1..n con signos +-1)
# ============================================================

def _generar_nombres_s_c_compuestos(n_joints, max_terminos=3):
    """
    Genera todos los nombres validos S/C seguidos de una combinacion de
    indices 1..n_joints con signos, ej: S1, S23, S2-3, C123, etc. Se
    limita a combinaciones de hasta max_terminos indices para no
    explotar el set. n_joints es arbitrario (numero de articulaciones
    del robot actualmente cargado), no un maximo fijo de 6.
    """
    from itertools import combinations, product as iproduct
    nombres = set()
    indices = list(range(1, max(n_joints, 1) + 1))
    for letra in ('S', 'C'):
        for k in range(1, min(max_terminos, len(indices)) + 1):
            for combo in combinations(indices, k):
                for signos in iproduct([1, -1], repeat=k):
                    if signos[0] == -1:
                        continue  # el primer indice siempre positivo por convencion
                    suf = ""
                    for s, idx in zip(signos, combo):
                        suf += str(idx) if s == 1 else f"-{idx}"
                    nombres.add(f"{letra}{suf}")
    return nombres


def _joint_suffix_regex(nombre):
    """
    Convierte un nombre tipo 'S23' o 'C2-3' en (letra, sufijo) evaluable
    con S1..Sn, C1..Cn ya en el contexto, usando identidades
    trigonometricas de suma/resta de angulos. Retorna None si el nombre
    no matchea el patron S/C + indices.
    """
    m = re.match(r'^([SC])((?:-?\d)+)$', nombre)
    if not m:
        return None
    return m.group(1), m.group(2)


# ============================================================
# UTILIDADES SIMBOLICAS D-H (parseo de expresiones, matrices,
# compactacion trigonometrica). Todo trabaja con un numero
# ARBITRARIO de articulaciones: los indices de S1/S2/... y C1/C2/..., t_i, etc.
# se detectan por regex (\d+), no hay tope de 6.
# ============================================================

def parse_expr_dh(text):
    """
    - t1, t2, t3... son las variables articulares (theta_i), cualquier
      indice entero positivo es valido (numero arbitrario de juntas)
    - l1, l2, l3... u otro nombre son constantes
    - numeros puros (ej. -90, 180) se interpretan en GRADOS y se
      convierten a radianes exactos (fraccion de pi)
    - 't2+90' -> t2 + pi/2 (la parte numerica se convierte, la variable no)
    """
    text = text.strip()
    if text == "":
        text = "0"
    try:
        expr = sp.sympify(text)
    except Exception as e:
        raise ValueError(f"No se pudo interpretar '{text}': {e}")

    if expr.has(sp.pi):
        return expr

    def convert_numeric_terms(e):
        if e.is_number:
            conv = e * sp.pi / 180
            return sp.nsimplify(conv, [sp.pi], rational=True)
        if e.is_Add:
            return sp.Add(*[convert_numeric_terms(arg) for arg in e.args])
        return e

    return convert_numeric_terms(sp.expand(expr))


def dh_matrix(theta_expr, d_expr, a_expr, alpha_expr):
    th, d, a, al = theta_expr, d_expr, a_expr, alpha_expr
    return Matrix([
        [cos(th), -cos(al) * sin(th),  sin(al) * sin(th), a * cos(th)],
        [sin(th),  cos(al) * cos(th), -sin(al) * cos(th), a * sin(th)],
        [0,         sin(al),            cos(al),           d],
        [0,         0,                  0,                 1],
    ])


def _simbolo_trig_dh(sym):
    """Devuelve (tipo, indice) para simbolos compactos C1/S1/C12/S23.

    Importante: los nombres compuestos usan SOLO indices positivos.
    Nunca se acepta una notacion del tipo C2-3 o S1-3. El indice es
    arbitrario (no limitado a 1-6).
    """
    m = re.fullmatch(r'^([SC])_?(\d+)$', str(sym))
    if not m:
        return None
    return m.group(1), int(m.group(2))


def _trig_symbols_dh(expr):
    """Lista ordenada de simbolos C/S presentes en una expresion."""
    found = [s for s in expr.free_symbols if _simbolo_trig_dh(s) is not None]
    found.sort(key=lambda s: (_simbolo_trig_dh(s)[1], _simbolo_trig_dh(s)[0]))
    return found


def _positive_joint_suffix_dh(arg):
    """
    Devuelve un sufijo compuesto (ej. '12', '234') SOLO cuando ``arg`` es
    una suma pura t1+t2+... con coeficiente +1 en todos sus terminos.
    Los indices de junta pueden ser cualquier entero positivo (numero
    arbitrario de articulaciones, no limitado a 1-6).

    Si aparece cualquier resta (por ejemplo t2-t3), retorna None.
    Asi se evita producir nombres invalidos como C2-3 o S12-4.
    """
    try:
        arg = sp.expand(arg)
        coeffs = arg.as_coefficients_dict()
        indices = []
        for sym, coeff in coeffs.items():
            if sym == 1:
                if coeff != 0:
                    return None
                continue
            name = str(sym)
            if not (name.startswith('t') and name[1:].isdigit()):
                return None
            if coeff != 1:
                return None
            idx = int(name[1:])
            if idx < 0:
                return None
            indices.append(idx)
        if not indices:
            return None
        indices.sort()
        return ''.join(str(i) for i in indices)
    except Exception:
        return None


def _compact_expr_dh(expr):
    """Compacta trigonometria internamente a C_1..C_n/S_1..S_n y compuestos POSITIVOS.

    Ejemplos:
      cos(t1+t2)     -> C_12
      sin(t2+t3+t4)  -> S_234
      cos(t2-t3)     -> C_2*C_3 + S_2*S_3
      sin(t2-t3)     -> S_2*C_3 - C_2*S_3

    Nunca genera C2-3, S2-3, C12-4, etc. n es arbitrario.
    """
    try:
        e = sp.sympify(expr)

        # Primero simplificamos identidades trigonométricas sin expandirlas.
        try:
            e = sp.trigsimp(e, method='fu')
        except Exception:
            pass

        # Reemplazamos recursivamente cada seno/coseno. Solo se compactan
        # argumentos que sean sumas puras de t_i con coeficientes +1.
        # Las diferencias se expanden con expand_trig y quedan en C_1/C_2/... y S_1/S_2/....
        for _ in range(6):
            replacements = {}
            changed_expand = False
            for term in list(e.atoms(sp.sin, sp.cos)):
                arg = sp.expand(term.args[0])
                suffix = _positive_joint_suffix_dh(arg)
                if suffix is not None:
                    base = 'S' if isinstance(term, sp.sin) else 'C'
                    replacements[term] = Symbol(f'{base}_{suffix}')
                elif any(str(sym).startswith('t') for sym in arg.free_symbols):
                    try:
                        expanded_term = sp.expand_trig(term)
                        if expanded_term != term:
                            replacements[term] = expanded_term
                            changed_expand = True
                    except Exception:
                        pass

            if replacements:
                e2 = e.xreplace(replacements)
                if sp.srepr(e2) == sp.srepr(e) and not changed_expand:
                    break
                e = e2
            else:
                break

            try:
                e = sp.trigsimp(e, method='fu')
            except Exception:
                pass

        # Ultima pasada: senos/cosenos individuales t_i -> S_1/S_2/... y C_1/C_2/....
        final_map = {}
        for term in e.atoms(sp.sin, sp.cos):
            arg = sp.expand(term.args[0])
            if arg.is_Symbol:
                name = str(arg)
                if name.startswith('t') and name[1:].isdigit():
                    idx = int(name[1:])
                    if idx >= 0:
                        base = 'S' if isinstance(term, sp.sin) else 'C'
                        final_map[term] = Symbol(f'{base}_{idx}')
        return e.xreplace(final_map)
    except Exception:
        return expr

def _candidate_orders_dh(expr):
    """Genera pocos ordenes candidatos para Horner; evita una busqueda factorial."""
    trig = _trig_symbols_dh(expr)
    if not trig:
        return [[]]

    pares = {}
    for sym in trig:
        tipo, idx = _simbolo_trig_dh(sym)
        pares.setdefault(idx, {})[tipo] = sym

    indices = sorted(pares)
    pesos = {
        idx: sum(expr.count(sym) for sym in pares[idx].values())
        for idx in indices
    }

    ordenes_idx = [
        indices,
        list(reversed(indices)),
        sorted(indices, key=lambda i: (-pesos[i], i)),
        sorted(indices, key=lambda i: (pesos[i], i)),
    ]

    # Rotaciones limitadas: buena mejora practica con coste muy bajo.
    max_rot = min(3, max(0, len(indices) - 1))
    for k in range(1, max_rot + 1):
        ordenes_idx.append(indices[k:] + indices[:k])

    seen = set()
    result = []
    for order in ordenes_idx:
        key = tuple(order)
        if key in seen:
            continue
        seen.add(key)
        gens = []
        for idx in order:
            if 'C' in pares[idx]:
                gens.append(pares[idx]['C'])
            if 'S' in pares[idx]:
                gens.append(pares[idx]['S'])
        result.append(gens)
    return result



def _factor_score_dh(expr):
    """Puntua una expresion priorizando agrupaciones visibles con parentesis."""
    try:
        ops = int(sp.count_ops(expr, visual=False))
        grouped_products = 0
        nested_groups = 0
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Mul):
                adds = [arg for arg in node.args if isinstance(arg, sp.Add)]
                if adds:
                    grouped_products += len(adds)
                    nested_groups += sum(
                        1 for a in adds for sub in sp.preorder_traversal(a)
                        if isinstance(sub, sp.Mul) and any(isinstance(x, sp.Add) for x in sub.args)
                    )
        return (-grouped_products, -nested_groups, ops)
    except Exception:
        return (10**9, 10**9, 10**9)


def _nested_collect_factor_dh(expr, max_passes=5):
    """Factoriza por agrupacion recursiva para conservar parentesis.

    ``factor()`` solo detecta determinados factores comunes globales. Para
    expresiones de cinematica es muy util extraer factores solo de una parte
    de la suma, por ejemplo:

        C1*C2*X - C1*C2*Y - C1*S2*Z

    ->  C1*(C2*(X-Y) - S2*Z)

    Se usa ``collect`` sobre C1/C2/... y S1/S2/... y se repite tambien dentro de los
    parentesis creados. No se expanden los factores encontrados.
    """
    def score(e):
        return _factor_score_dh(e)

    def rec(e, depth=0):
        if depth > 8:
            return e

        if isinstance(e, sp.Add):
            # Primero intenta factorizar las subexpresiones internas de cada
            # termino (esto es lo que permite anidar parentesis).
            args = [rec(a, depth + 1) for a in e.args]
            current = sp.Add(*args)
            best = current

            trig = _trig_symbols_dh(current)
            # Probar cada C1, C2, ... y S1, S2, ... como variables de agrupacion.
            for g in trig:
                try:
                    cand = sp.collect(current, g, evaluate=True)
                    cand = sp.factor_terms(cand)
                    if score(cand) < score(best):
                        best = cand
                except Exception:
                    pass

            # Probar conjuntamente C1/C2/... y S1/S2/... del mismo joint.
            for idx in sorted({_simbolo_trig_dh(g)[1] for g in trig if _simbolo_trig_dh(g)}):
                pair = [g for g in trig if _simbolo_trig_dh(g) and _simbolo_trig_dh(g)[1] == idx]
                try:
                    cand = sp.collect(current, pair, evaluate=True)
                    cand = sp.factor_terms(cand)
                    if score(cand) < score(best):
                        best = cand
                except Exception:
                    pass
            return best

        if isinstance(e, sp.Mul):
            return sp.Mul(*[rec(a, depth + 1) for a in e.args])
        if isinstance(e, sp.Pow):
            return sp.Pow(rec(e.base, depth + 1), e.exp)
        return e

    current = sp.sympify(expr)
    for _ in range(max_passes):
        candidate = rec(current)
        try:
            ft = sp.factor_terms(candidate)
            if score(ft) < score(candidate):
                candidate = ft
        except Exception:
            pass
        if sp.srepr(candidate) == sp.srepr(current):
            break
        current = candidate
    return current

def _verify_equivalent_dh(original, candidate):
    """Verificacion algebraica exacta sin introducir notacion trigonometrica compuesta."""
    try:
        a = _individual_trig_notation_dh(original)
        b = _individual_trig_notation_dh(candidate)
        return sp.expand(a - b) == 0
    except Exception:
        return False


def _normalize_cse_replacements_dh(replacements):
    """
    Elimina alias triviales del tipo x1 = x0 o x1 = -x0 cuando es posible.
    No hace sustituciones que puedan introducir ciclos ni cambia el significado.
    """
    out = []
    aliases = {}

    def resolve(expr):
        if not aliases:
            return expr
        for _ in range(len(aliases) + 1):
            changed = False
            subs = {}
            for old, new in aliases.items():
                if new != old:
                    subs[old] = new
            if subs:
                expr2 = expr.xreplace(subs)
                changed = expr2 != expr
                expr = expr2
            if not changed:
                break
        return expr

    for sym, expr in replacements:
        expr = resolve(expr)
        # Alias directo: xk = xj o xk = -xj.
        if expr == sym:
            continue
        direct_old = [old for old, _ in aliases.items() if expr == old]
        if direct_old:
            aliases[sym] = direct_old[0]
            continue
        if isinstance(expr, sp.Mul):
            coeff, rest = expr.as_coeff_Mul()
            if coeff in (1, -1) and rest in [old for old, _ in aliases.items()]:
                aliases[sym] = expr.xreplace(aliases)
                continue
        out.append((sym, expr))

    final = []
    for sym, expr in out:
        final.append((sym, resolve(expr)))
    return final


def _replace_aliases_in_exprs_dh(exprs, replacements):
    """Aplica sustituciones CSE a una lista de expresiones, sin expandir."""
    if not replacements:
        return list(exprs)
    submap = dict(replacements)
    result = []
    for e in exprs:
        try:
            result.append(e.xreplace(submap))
        except Exception:
            result.append(e)
    return result



def _factor_priority_dh(factor):
    """
    Orden de presentación de factores para expresiones de cinemática.

    Prioridad:
      0 -> parámetros geométricos a1,a2,...,d1,d2,...
      1 -> cosenos C1,C2,C12,...
      2 -> senos S1,S2,S12,...
      3 -> otras variables
      4 -> expresiones no simbólicas

    Esta rutina solo cambia la presentación de un producto.
    """
    s = str(factor)

    m = re.fullmatch(r'([ad])(\d+)', s)
    if m:
        base, idx = m.groups()
        return (0, 0 if base == 'a' else 1, int(idx))

    m = re.fullmatch(r'C(?:_)?(\d+)', s)
    if m:
        return (1, int(m.group(1)))

    m = re.fullmatch(r'S(?:_)?(\d+)', s)
    if m:
        return (2, int(m.group(1)))

    if isinstance(factor, sp.Symbol):
        return (3, s)

    return (4, s)


def _ordenar_factores_dh(expr):
    """
    Ordena los factores de cada producto, poniendo primero las constantes
    geométricas y después los factores trigonométricos.

    Ejemplos:
        C1*a1   -> a1*C1
        C12*a2  -> a2*C12
        C4*S12  -> C4*S12
    """
    e = sp.sympify(expr)

    def rec(node):
        if isinstance(node, sp.Mul):
            args = [rec(a) for a in node.args]
            coeff, rest = sp.Mul(*args).as_coeff_Mul()

            if isinstance(rest, sp.Mul):
                factors = list(rest.args)
            elif rest == 1:
                factors = []
            else:
                factors = [rest]

            factors = [f for f in factors if f != 1]
            factors.sort(key=_factor_priority_dh)

            # evaluate=False evita que SymPy vuelva a reordenar
            # automáticamente los factores con su orden canónico.
            out = (
                sp.Mul(*factors, evaluate=False)
                if factors else sp.Integer(1)
            )
            if coeff == 1:
                return out
            return sp.Mul(coeff, out, evaluate=False)

        if isinstance(node, sp.Add):
            return sp.Add(*[rec(a) for a in node.args])

        if isinstance(node, sp.Pow):
            return sp.Pow(rec(node.base), rec(node.exp))

        return node

    return rec(e)


def _indices_presentes_dh(expr, minimo=6):
    """
    Devuelve la lista de indices de articulacion (1..N) que podrian
    aparecer en las identidades de suma de angulos para `expr`, de forma
    ARBITRARIA (no limitada a 6): se toma el maximo indice C1/C2/... y S1/S2/.../t_i
    presente en la expresion (o `minimo` si es menor), para cubrir
    tambien combinaciones compuestas que aun no existen literalmente en
    `expr` pero podrian formarse combinando pares vecinos.
    """
    max_idx = -1
    has_zero = False
    for sym in expr.free_symbols:
        name = str(sym)
        m = re.fullmatch(r'[SCt]_?(\d+)', name)
        if m:
            idx = int(m.group(1))
            max_idx = max(max_idx, idx)
            has_zero = has_zero or idx == 0
    if max_idx < 0:
        return []
    start = 0 if has_zero else 1
    return list(range(start, max(max_idx, minimo) + 1))


def _recompactar_sumas_angulos_dh(expr):
    """
    Recompone identidades de suma/resta de ángulos de forma robusta,
    incluso cuando existe un factor común geométrico o trigonométrico.
    Funciona para un numero ARBITRARIO de articulaciones: los indices a
    combinar se determinan a partir de los simbolos presentes en la
    propia expresion, no de un rango fijo 1..6.

    Ejemplos:
        C1*C2-S1*S2              -> C12
        C1*S2+C2*S1              -> S12
        a2*C1*C2-a2*S1*S2        -> a2*C12
        a2*C1*S2+a2*S1*C2        -> a2*S12

    IMPORTANTE:
    Esta función SOLO se utiliza en la ruta de optimización algebraica.
    """
    e = sp.sympify(expr)

    def split_term(term):
        """
        Devuelve coeficiente y factores de un monomio.
        Conserva símbolos compuestos como factores individuales.
        """
        coeff, rest = sp.sympify(term).as_coeff_Mul()
        if rest == 1:
            return coeff, []

        factors = list(rest.args) if isinstance(rest, sp.Mul) else [rest]
        return coeff, factors

    def remove_pair(factors, wanted):
        """
        Elimina exactamente una ocurrencia de cada símbolo de wanted.
        """
        remaining = list(factors)
        for w in wanted:
            found = False
            for k, f in enumerate(remaining):
                if f == w:
                    remaining.pop(k)
                    found = True
                    break
            if not found:
                return None
        return remaining

    def common_key(coeff, factors):
        """
        Representación estructural del factor común.
        """
        return sp.srepr(sp.Mul(coeff, *factors))

    def combine_once(node):
        if not isinstance(node, sp.Add):
            return node, False

        terms = list(node.args)
        indices_dh = _indices_presentes_dh(node)

        # Tratar primero pares de articulaciones (rango arbitrario).
        for i in indices_dh:
            for j in indices_dh:
                if j <= i:
                    continue
                Ci = Symbol(f"C{i}")
                Cj = Symbol(f"C{j}")
                Si = Symbol(f"S{i}")
                Sj = Symbol(f"S{j}")

                Cij = Symbol(f"C{i}{j}")
                Sij = Symbol(f"S{i}{j}")

                # Mapa factor común -> [(indice, tipo_de_patron, coef/signo)]
                groups_c = {}
                groups_s = {}

                # Patrón cos(i+j):
                #   +K*Ci*Cj  y  -K*Si*Sj
                # Patrón sen(i+j):
                #   +K*Si*Cj  y  +K*Ci*Sj
                for idx, term in enumerate(terms):
                    coeff, factors = split_term(term)

                    rem_c_pos = remove_pair(factors, [Ci, Cj])
                    if rem_c_pos is not None:
                        key = common_key(coeff, rem_c_pos)
                        groups_c.setdefault(key, []).append(("cc", idx, coeff, rem_c_pos))

                    rem_c_neg = remove_pair(factors, [Si, Sj])
                    if rem_c_neg is not None:
                        # El signo queda incorporado en coeff.
                        key = common_key(-coeff, rem_c_neg)
                        groups_c.setdefault(key, []).append(("ss", idx, coeff, rem_c_neg))

                    rem_s1 = remove_pair(factors, [Si, Cj])
                    if rem_s1 is not None:
                        key = common_key(coeff, rem_s1)
                        groups_s.setdefault(key, []).append(("sc", idx, coeff, rem_s1))

                    rem_s2 = remove_pair(factors, [Ci, Sj])
                    if rem_s2 is not None:
                        key = common_key(coeff, rem_s2)
                        groups_s.setdefault(key, []).append(("cs", idx, coeff, rem_s2))

                # Buscar coseno de suma.
                for key, entries in groups_c.items():
                    cc = next((x for x in entries if x[0] == "cc"), None)
                    ss = next((x for x in entries if x[0] == "ss"), None)

                    if cc is None or ss is None or cc[1] == ss[1]:
                        continue

                    # El key fue construido de forma que representa el factor
                    # común K con su signo positivo.
                    common_coeff = cc[2]
                    common_factors = cc[3]

                    replacement = common_coeff * sp.Mul(
                        *common_factors, Cij
                    )

                    new_terms = [
                        t for k, t in enumerate(terms)
                        if k not in (cc[1], ss[1])
                    ]
                    new_terms.append(replacement)

                    return sp.Add(*new_terms), True

                # Buscar seno de suma.
                for key, entries in groups_s.items():
                    sc = next((x for x in entries if x[0] == "sc"), None)
                    cs = next((x for x in entries if x[0] == "cs"), None)

                    if sc is None or cs is None or sc[1] == cs[1]:
                        continue

                    common_coeff = sc[2]
                    common_factors = sc[3]

                    replacement = common_coeff * sp.Mul(
                        *common_factors, Sij
                    )

                    new_terms = [
                        t for k, t in enumerate(terms)
                        if k not in (sc[1], cs[1])
                    ]
                    new_terms.append(replacement)

                    return sp.Add(*new_terms), True

        return node, False

    # La detección robusta necesita ver los monomios individuales.
    try:
        e = sp.expand(e)
    except Exception:
        pass

    for _ in range(30):
        old = sp.srepr(e)

        # Buscar pares en cualquier suma.
        changed = False
        if isinstance(e, sp.Add):
            e, changed = combine_once(e)

        if not changed:
            # También recorrer expresiones anidadas.
            replacements = {}
            for node in sp.preorder_traversal(e):
                if isinstance(node, sp.Add):
                    new_node, did_change = combine_once(node)
                    if did_change:
                        replacements[node] = new_node
                        break

            if replacements:
                e = e.xreplace(replacements)
                changed = True

        if not changed:
            break

        try:
            e = sp.expand(e)
        except Exception:
            pass

        if sp.srepr(e) == old:
            break

    return e


def _normalizar_salida_optimizada_dh(expr):
    """
    Formato final de la solución optimizada:
      1) reconstruye sumas angulares;
      2) ordena los factores para presentar a/d delante de trigonometría.

    Esta fase es SOLO de presentación/compactación optimizada.
    """
    e = _recompactar_sumas_angulos_dh(expr)
    e = _ordenar_factores_dh(e)
    return e



def _candidate_sum_angle_forms_dh(expr):
    """
    Genera formas compactas explícitas para identidades de suma angular,
    incluyendo expresiones con factores geométricos. Funciona con un
    numero ARBITRARIO de articulaciones (rango tomado de la expresion).

    Ejemplos:
        C1*a1 + C1*C2*a2 - S1*S2*a2
            -> a1*C1 + a2*C12

        C4*S12 - S4*C12
            -> se mantiene como combinación C12/S12, sin expandir.

    No se usa en modo normal.
    """
    e = sp.sympify(expr)
    out = [e]

    try:
        # Normalizar productos sin perder estructura.
        e0 = sp.expand(e)
    except Exception:
        e0 = e

    indices_dh = _indices_presentes_dh(e0)

    # Patrones base.
    for i in indices_dh:
        for j in indices_dh:
            if j <= i:
                continue
            Ci, Cj = Symbol(f"C{i}"), Symbol(f"C{j}")
            Si, Sj = Symbol(f"S{i}"), Symbol(f"S{j}")
            Cij = Symbol(f"C{i}{j}")
            Sij = Symbol(f"S{i}{j}")

            # Sustituciones directas y con signo.
            patterns = [
                (Ci*Cj - Si*Sj, Cij),
                (Si*Cj + Ci*Sj, Sij),
                (Si*Sj - Ci*Cj, -Cij),
                (-Si*Cj - Ci*Sj, -Sij),
            ]

            for pattern, replacement in patterns:
                try:
                    q, r = sp.div(
                        sp.Poly(e0, Ci, Cj, Si, Sj),
                        sp.Poly(pattern, Ci, Cj, Si, Sj)
                    )
                    # La división multivariable no es fiable para detectar
                    # factores parciales; por eso solo aceptamos q exacto.
                    if r.is_zero:
                        out.append(sp.expand(q.as_expr() * replacement))
                except Exception:
                    pass

    # Recolección dirigida: factor geométrico primero, luego identidad trig.
    try:
        grouped = sp.factor_terms(e0)
        out.append(grouped)
    except Exception:
        pass

    # Intentar convertir expresiones del tipo:
    # k*C1*C2 - k*S1*S2
    # mediante collect() sobre cada par de articulaciones.
    for i in indices_dh:
        for j in indices_dh:
            if j <= i:
                continue
            Ci, Cj = Symbol(f"C{i}"), Symbol(f"C{j}")
            Si, Sj = Symbol(f"S{i}"), Symbol(f"S{j}")
            Cij = Symbol(f"C{i}{j}")
            Sij = Symbol(f"S{i}{j}")

            for atom in list(sp.preorder_traversal(e0)):
                if not isinstance(atom, sp.Add):
                    continue
                for pattern, replacement in (
                    (Ci*Cj - Si*Sj, Cij),
                    (Si*Cj + Ci*Sj, Sij),
                    (Si*Sj - Ci*Cj, -Cij),
                    (-Si*Cj - Ci*Sj, -Sij),
                ):
                    try:
                        delta = sp.expand(atom - pattern)
                        # Si el patrón aparece multiplicado por un factor común,
                        # factor_terms/collect ayuda a exponerlo.
                        fac = sp.factor_terms(atom)
                        if sp.expand(fac - replacement) == 0:
                            out.append(e0.xreplace({atom: replacement}))
                    except Exception:
                        pass

    return out


def _max_algebraic_simplify(expr):
    """
    Optimización simbólica verificada.

    Estrategia:
      - La búsqueda inicial de factorización trabaja con C1,C2,S1,S2...
        para no destruir oportunidades de factor.
      - Después se genera una segunda familia de candidatos aplicando
        C12/S12 sobre cada candidato ya factorizado.
      - Ambas familias compiten; se elige la mejor forma verificada.
      - La recomposición C12/S12 ocurre SOLO en esta ruta optimizada.
    """
    original = sp.sympify(expr)

    # Forma base: trigonometría individual.
    compact = _compact_expr_dh(original)
    verification_base = compact

    # ---------------------------------------------------------
    # FASE 1: candidatos algebraicos sobre C1,C2,S1,S2,...
    # ---------------------------------------------------------
    candidates = [compact]

    for gens in _candidate_orders_dh(compact):
        if not gens:
            continue
        try:
            candidates.append(sp.horner(compact, *gens))
        except Exception:
            pass

    try:
        candidates.append(sp.factor_terms(compact))
    except Exception:
        pass

    try:
        candidates.append(sp.factor(compact))
    except Exception:
        pass

    try:
        candidates.append(_nested_collect_factor_dh(compact))
    except Exception:
        pass

    # ---------------------------------------------------------
    # FASE 2: para CADA candidato factorizado, probar además
    # la recomposición C12/S12.
    #
    # Esto evita el problema anterior:
    # recomponer primero -> perder posibilidades de factorizar.
    # ---------------------------------------------------------
    expanded_candidates = list(candidates)

    for cand in list(candidates):
        try:
            recomposed = _recompactar_sumas_angulos_dh(cand)
            expanded_candidates.append(recomposed)
        except Exception:
            pass

    # También probar una ronda adicional de factorización sobre la
    # expresión ya recomprimida, pero como candidato independiente.
    for cand in list(expanded_candidates):
        try:
            compact2 = _compact_expr_dh(cand)
            expanded_candidates.append(compact2)
        except Exception:
            pass
        try:
            fact2 = _nested_collect_factor_dh(cand)
            expanded_candidates.append(fact2)
        except Exception:
            pass

    # Desduplicar candidatos.
    unique = []
    seen = set()

    for cand in expanded_candidates:
        try:
            key = sp.srepr(cand)
        except Exception:
            continue

        if key not in seen:
            seen.add(key)
            unique.append(cand)

    # ---------------------------------------------------------
    # Generar explícitamente candidatos con sumas angulares.
    # Es importante hacerlo DESPUÉS de la búsqueda de factorización,
    # pero antes de seleccionar el ganador final.
    # ---------------------------------------------------------
    sum_angle_candidates = []

    for cand in list(unique):
        try:
            sum_angle_candidates.extend(_candidate_sum_angle_forms_dh(cand))
        except Exception:
            pass

    # Añadir los candidatos y deduplicar otra vez.
    unique2 = []
    seen2 = set()

    for cand in unique + sum_angle_candidates:
        try:
            key = sp.srepr(cand)
        except Exception:
            continue
        if key not in seen2:
            seen2.add(key)
            unique2.append(cand)

    # ---------------------------------------------------------
    # Verificación exacta.
    # ---------------------------------------------------------
    valid = []

    for cand in unique2:
        try:
            if _verify_equivalent_dh(verification_base, cand):
                valid.append(cand)
        except Exception:
            pass

    if not valid:
        return verification_base

    # ---------------------------------------------------------
    # Score:
    #   1) operaciones totales;
    #   2) penalización MUY pequeña a no usar compuestos angulares
    #      cuando la expresión realmente los puede usar;
    #   3) preferencia por agrupaciones algebraicas.
    #
    # No se fuerza C12/S12 si la forma factorizada realmente es mejor.
    # ---------------------------------------------------------
    def has_sum_angle_symbols(e):
        return any(
            isinstance(s, sp.Symbol)
            and re.fullmatch(r'[CS]_?\d{2,}', str(s))
            for s in e.free_symbols
        )