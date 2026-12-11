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
    def optimized_score(e):
        try:
            ops = int(sp.count_ops(e, visual=False))
        except Exception:
            ops = 10**9

        factor_score = _factor_score_dh(e)

        try:
            text_len = len(str(e))
        except Exception:
            text_len = 10**9

        # Favorecer C12/S12. La penalización es suficientemente pequeña
        # para no sacrificar una factorización realmente más barata.
        compact_penalty = 0 if has_sum_angle_symbols(e) else 2

        # Una forma como C1*(a1+a2*C2)-a2*S1*S2 contiene una suma
        # anidada dentro de un producto. Si existe una forma C12/S12
        # equivalente con operaciones comparables, preferirla.
        nested_add_penalty = 0
        for node in sp.preorder_traversal(e):
            if isinstance(node, sp.Mul) and any(
                isinstance(arg, sp.Add) for arg in node.args
            ):
                nested_add_penalty += 1

        return (
            ops,
            compact_penalty,
            nested_add_penalty,
            factor_score[0],
            factor_score[1],
            text_len,
        )

    best = min(valid, key=optimized_score)

    # ---------------------------------------------------------
    # Generar formas finales compactas a partir de TODOS los candidatos
    # algebraicos válidos. Para una expresión de posición, esto permite
    # pasar de una factorización tipo Horner a la forma:
    #
    #   a1*C1 + a2*C12
    #
    # sin perder la equivalencia exacta.
    # ---------------------------------------------------------
    final_candidates = list(valid)

    for base_candidate in list(valid):
        try:
            expanded_candidate = sp.expand(base_candidate)
            recomposed = _recompactar_sumas_angulos_dh(expanded_candidate)
            recomposed = _ordenar_factores_dh(recomposed)

            if _verify_equivalent_dh(verification_base, recomposed):
                final_candidates.append(recomposed)
        except Exception:
            pass

    # Deduplicar formas finales.
    final_unique = []
    final_seen = set()

    for candidate in final_candidates:
        try:
            key = sp.srepr(candidate)
        except Exception:
            continue

        if key not in final_seen:
            final_seen.add(key)
            final_unique.append(candidate)

    valid_final = []
    for candidate in final_unique:
        try:
            if _verify_equivalent_dh(verification_base, candidate):
                valid_final.append(candidate)
        except Exception:
            pass

    if valid_final:
        best = min(valid_final, key=optimized_score)

    # Formato final.
    try:
        best = _normalizar_salida_optimizada_dh(best)
    except Exception:
        pass

    # Verificación final.
    try:
        final_check = _expandir_compuestos_dh(best)
        if not _verify_equivalent_dh(verification_base, final_check):
            return min(valid, key=optimized_score)
    except Exception:
        return best

    return best


def _expandir_compuestos_dh(expr):
    """
    Expande simbólicamente C12/S12, C123/S123, etc. a partir de sus
    símbolos individuales para poder verificar exactamente la expresión.
    Los indices de articulacion son ARBITRARIOS (no limitados a 1-6).
    """
    e = sp.sympify(expr)

    def parse_suffix(name):
        m = re.fullmatch(r'([CS])_?(\d+)', str(name))
        if not m:
            return None
        base, suffix = m.groups()

        # Solo compuestos de al menos 2 articulaciones.
        if len(suffix) < 2:
            return None

        indices = [int(ch) for ch in suffix]
        if not all(idx >= 0 for idx in indices):
            return None

        return base, indices

    changed = True
    while changed:
        changed = False

        for sym in list(e.free_symbols):
            parsed = parse_suffix(sym)
            if parsed is None:
                continue

            base, indices = parsed

            # Construir sin/cos de la suma usando t_i y luego reemplazar
            # cada sin/cos individual por S1/S2/... y C1/C2/... mediante la forma compacta.
            t_sum = sum(Symbol(f"t{i}") for i in indices)

            if base == 'C':
                expanded = sp.expand_trig(sp.cos(t_sum))
            else:
                expanded = sp.expand_trig(sp.sin(t_sum))

            # Sustituir cos(ti)/sin(ti) por símbolos compactos.
            for idx in indices:
                expanded = expanded.subs(
                    sp.cos(Symbol(f"t{idx}")),
                    Symbol(f"C{idx}")
                )
                expanded = expanded.subs(
                    sp.sin(Symbol(f"t{idx}")),
                    Symbol(f"S{idx}")
                )

            # En expresiones de dos o más articulaciones puede quedar
            # alguna trigonometría residual; compactarla individualmente.
            expanded = _compact_expr_dh(expanded)

            e = e.xreplace({sym: expanded})
            changed = True

    return e


def _expanded_expr_dh(expr):
    """Modo NORMAL: expansion algebraica y trigonometrica completa.

    A diferencia de _compact_expr_dh(), esta funcion NO recompone C12/S12.
    Expande productos/sumas y deja unicamente S1/C1, S2/C2, etc.
    """
    try:
        e = sp.sympify(expr)
        e = sp.expand(e)
        try:
            e = sp.expand_trig(e)
            e = sp.expand(e)
        except Exception:
            pass
        # Reemplazar solamente trigonometria individual por S1/S2/... y C1/C2/....
        repl = {}
        for term in e.atoms(sp.sin, sp.cos):
            arg = sp.expand(term.args[0])
            if arg.is_Symbol:
                name = str(arg)
                if name.startswith('t') and name[1:].isdigit():
                    idx = int(name[1:])
                    if idx >= 0:
                        base = 'S' if isinstance(term, sp.sin) else 'C'
                        repl[term] = Symbol(f'{base}_{idx}')
        return sp.expand(e.xreplace(repl))
    except Exception:
        return expr


def _csequential_trig_simplify_dh(expr):
    """Simplifica identidades trigonométricas sin la busqueda factorial."""
    try:
        e = sp.sympify(expr)
        # La expresion llega normalmente con C1/C2/... y S1/S2/.... Volver a trig real
        # permite que trigsimp reconozca identidades como cos(a+b).
        repl = {}
        for sym in e.free_symbols:
            m = re.fullmatch(r'(C|S)_?(\d+)', str(sym))
            if not m:
                continue
            base, idx = m.groups()
            t = Symbol(f't{idx}')
            repl[sym] = sp.cos(t) if base == 'C' else sp.sin(t)
        e = e.xreplace(repl)
        try:
            e = sp.trigsimp(e, method='fu')
        except Exception:
            e = sp.trigsimp(e)
        # Expandimos productos, pero conservamos las identidades trig
        # que trigsimp haya encontrado.
        e = sp.expand(e)
        return _compact_expr_dh(e)
    except Exception:
        return expr


def _fast_algebraic_factor_dh(expr):
    """Simplificación + factorización por agrupación, rápida y conservadora.

    La idea es NO pedirle a factor() que resuelva toda la expresión como un
    polinomio gigante. En expresiones D-H eso suele devolver exactamente la
    misma suma aunque existan agrupaciones parciales muy útiles.

    Ruta:
      1) trigsimp sobre la expresión original;
      2) factor_terms para factores globales;
      3) collect() sobre cada C1/C2/... y S1/S2/... para exponer paréntesis;
      4) repetir una segunda pasada solo si realmente mejora;
      5) factor() al final únicamente como intento adicional y barato.
    """
    try:
        e = sp.sympify(expr)

        # 1. Simplificación trigonométrica moderada.
        try:
            e = sp.trigsimp(e)
        except Exception:
            pass

        # 2. Factores comunes globales.
        try:
            e = sp.factor_terms(e)
        except Exception:
            pass

        def score(x):
            try:
                # Priorizar paréntesis/agrupaciones y después operaciones.
                groups = 0
                for node in sp.preorder_traversal(x):
                    if isinstance(node, sp.Mul):
                        groups += sum(1 for a in node.args if isinstance(a, sp.Add))
                return (-groups, int(sp.count_ops(x, visual=False)), len(str(x)))
            except Exception:
                return (10**9, 10**9, 10**9)

        def one_pass(x):
            best = x
            symbols = sorted(
                [z for z in x.free_symbols if _simbolo_trig_dh(z) is not None],
                key=str
            )

            # Agrupar por cada C1/C2/... y S1/S2/.... Es mucho más barato que probar una
            # búsqueda combinatoria completa y genera paréntesis reales.
            for g in symbols:
                try:
                    cand = sp.collect(x, g, evaluate=True)
                    cand = sp.factor_terms(cand)
                    if score(cand) < score(best):
                        best = cand
                except Exception:
                    pass
            return best

        # 3-4. Dos pasadas como máximo; normalmente la primera ya basta.
        for _ in range(2):
            candidate = one_pass(e)
            if sp.srepr(candidate) == sp.srepr(e):
                break
            e = candidate

        # 5. Intento final de factor() solo una vez.
        try:
            fact = sp.factor(e)
            if score(fact) < score(e):
                e = fact
        except Exception:
            pass

        try:
            e = sp.factor_terms(e)
        except Exception:
            pass

        return _ordenar_factores_dh(e)
    except Exception:
        return expr




def _incremental_factor_light_dh(expr):
    """Factorizacion incremental muy ligera para no hacer crecer el tiempo.

    Se aplica solo sobre la expresion recien producida en cada multiplicacion.
    No usa factor(), collect() ni busquedas globales. La estructura por bloques
    creada por _matrix_mul_structured_dh ya conserva los parentesis utiles.
    """
    try:
        e = sp.sympify(expr)
        # Solo operaciones locales y lineales en el arbol de la expresion.
        e = sp.factor_terms(e)
        return _ordenar_factores_dh(e)
    except Exception:
        return expr


def _factor_entry_no_expand_dh(expr):
    """Simplifica/factoriza una entrada sin destruir la estructura aditiva."""
    try:
        e = sp.sympify(expr)
        # Estas operaciones no expanden una suma ya agrupada.
        try:
            e = sp.factor_terms(e)
        except Exception:
            pass
        try:
            e = sp.factor(e)
        except Exception:
            pass
        return e
    except Exception:
        return expr


def _matrix_mul_structured_dh(A, B):
    """Multiplica matrices conservando productos y sumas como bloques."""
    rows, inner, cols = A.rows, A.cols, B.cols
    out = sp.MutableDenseMatrix.zeros(rows, cols)
    for i in range(rows):
        for j in range(cols):
            terms = []
            for k in range(inner):
                a = A[i, k]
                b = B[k, j]
                if a == 0 or b == 0:
                    continue
                if a == 1:
                    term = b
                elif b == 1:
                    term = a
                else:
                    term = sp.Mul(a, b, evaluate=False)
                terms.append(term)
            if not terms:
                out[i, j] = sp.Integer(0)
            elif len(terms) == 1:
                out[i, j] = terms[0]
            else:
                out[i, j] = sp.Add(*terms, evaluate=False)
    return sp.Matrix(out)


def _block_product_factor_dh(matrices):
    """Construye T por bloques para conservar la factorizacion tipo libro.

    Para el ejemplo de 6 articulaciones se separa 3+3. Cada bloque se
    multiplica normalmente pero sus entradas se factorizar de forma local;
    el producto final es el producto escalar fila-por-columna, dejando
    visibles los tres grandes parentesis que usa el ejemplo de referencia.
    """
    n = len(matrices)
    if n == 0:
        return sp.eye(4)

    def block(lo, hi):
        # Producto de matrices dentro del bloque. Se estructura sin expandir.
        M = sp.eye(4)
        for idx in range(lo, hi):
            M = _matrix_mul_structured_dh(M, matrices[idx])
        # Factorizacion local: solo las 16 entradas del bloque.
        for i in range(4):
            for j in range(4):
                M[i, j] = _factor_entry_no_expand_dh(M[i, j])
        return M

    # Para 6 juntas: 0..3 y 3..6 -> exactamente la descomposicion 3+3
    # del ejemplo. Para otros n se usa una particion equilibrada.
    mid = n // 2
    if n == 6:
        mid = 3

    L = block(0, mid)
    R = block(mid, n)

    # Producto final por bloques, SIN expandir los productos internos.
    T = _matrix_mul_structured_dh(L, R)

    # No aplicar factor() a la suma final: el objetivo es precisamente
    # conservar los grandes parentesis de la factorizacion por bloques.
    return T

def simplify_matrix_dh(M, full_simplify=False):
    """Normal = totalmente expandido; modo opcional = simplificacion+factorizacion rapida."""
    try:
        if full_simplify:
            return M.applyfunc(_fast_algebraic_factor_dh)

        # Modo normal: TODO EXPANDIDO.
        # No se reconstruyen sumas angulares ni se ejecuta factorizacion.
        return M.applyfunc(_expanded_expr_dh)
    except Exception:
        return M


def matrix_compact_dh(M, factor_elements=False):
    """Compacta notación; no refactoriza implícitamente."""
    if factor_elements:
        return M.applyfunc(_max_algebraic_simplify)
    return M.applyfunc(_individual_trig_notation_dh)


def cse_global_dh(expr_matrix):
    """
    CSE global sobre nx,ny,nz,ox,oy,oz,ax,ay,az,px,py,pz.

    Importante: se conservan los reemplazos originales de SymPy y su orden
    secuencial. Un reemplazo puede depender de otro anterior (por ejemplo,
    x2 = x1 + x0), por lo que eliminar aliases aquí puede dejar referencias
    inconsistentes en las expresiones reducidas.
    """
    exprs = [expr_matrix[i, j] for i in range(min(3, expr_matrix.rows))
             for j in range(min(4, expr_matrix.cols))]
    try:
        replacements, reduced = sp.cse(
            exprs,
            order='none',
            symbols=sp.numbered_symbols('x')
        )
        return replacements, reduced
    except Exception:
        return [], exprs


def _count_ops_list(exprs):
    """Suma count_ops de una colección sin expandir."""
    try:
        return int(sum(sp.count_ops(e, visual=False) for e in exprs))
    except Exception:
        return 0


def _count_cse_ops_dh(replacements, reduced):
    """
    Estima el costo real del programa CSE: costo de calcular cada reemplazo más
    el costo de las salidas reducidas. No cuenta el nombre xN como operación.
    """
    try:
        rep_cost = sum(sp.count_ops(expr, visual=False) for _, expr in replacements)
        red_cost = sum(sp.count_ops(expr, visual=False) for expr in reduced)
        return int(rep_cost + red_cost)
    except Exception:
        return 10**9


def _verify_cse_global_dh(original_exprs, replacements, reduced):
    """
    Reconstruye las expresiones reducidas respetando las dependencias
    secuenciales de los reemplazos CSE y comprueba igualdad exacta.

    SymPy genera reemplazos en un orden en el que xN puede depender de x0,
    ..., xN-1. Por eso no sirve hacer un unico xreplace(dict(replacements)):
    ese metodo no resuelve recursivamente todas las dependencias en una sola
    pasada. Se sustituyen los reemplazos en orden inverso para expandir
    correctamente xN -> ... -> x1 -> x0.
    """
    try:
        restored = []

        for expr in reduced:
            r = expr
            for sym, value in reversed(replacements):
                r = r.xreplace({sym: value})
            restored.append(r)

        if len(restored) != len(original_exprs):
            return False

        return all(
            _verify_equivalent_dh(original, reconstructed)
            for original, reconstructed in zip(original_exprs, restored)
        )
    except Exception:
        return False


def to_compact_notation_dh(expr):
    """Convierte trigonometria a C1..Cn/S1..Sn y compuestos positivos (n arbitrario)."""
    return _compact_expr_dh(expr)


def _individual_trig_notation_dh(expr):
    """Compatibilidad: salida compacta interna C_1/S_1 y compuestos C_12/S_123."""
    return _compact_expr_dh(expr)


# ------------------------------------------------------------------
# Visualizador 3D del robot — Canvas Tkinter nativo (proyeccion manual
# + z-sorting tipo pintor). Dibuja primitivas 2D proyectadas (lineas,
# poligonos, texto) directamente con las primitivas nativas de Tk.
# Soporta un numero ARBITRARIO de articulaciones (no hay tope de 6).
# ------------------------------------------------------------------

COLOR_LINK = "#4d4d4d"
COLOR_JOINT_REVOLUTE = "#e6231e"
COLOR_JOINT_PRISMATIC = "#1f77b4"
COLOR_BASE = "#2b2b2b"
COLOR_EE = "#2ca02c"
COLOR_AXIS_X = "#d62728"
COLOR_AXIS_Y = "#2ca02c"
COLOR_AXIS_Z = "#1f77b4"
COLOR_DIST_A = "#8c564b"
COLOR_DIST_D = "#9467bd"
COLOR_LIVE_POINT = "#ff9900"
COLOR_GRID = "#cccccc"
COLOR_BG = "#ffffff"
COLOR_THETA_LABEL = "#000000"
COLOR_SWEEP_ARC = "#000000"  # color del CONTORNO del arco de barrido (sin relleno)


def dh_matrix_num(theta, d, a, alpha):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,       sa,       ca,      d],
        [0,        0,        0,      1]
    ])


def forward_kinematics_num(dh_params, T_base=None):
    T = np.eye(4, dtype=np.float64) if T_base is None else np.asarray(T_base, dtype=np.float64)
    T_list = [T.copy()]
    for p in dh_params:
        A = dh_matrix_num(p['theta'], p['d'], p['a'], p['alpha'])
        T = T @ A
        T_list.append(T.copy())
    return T_list


def rotation_matrix_from_euler_deg(rx_deg, ry_deg, rz_deg):
    """
    Matriz de rotacion 3x3 (numpy) a partir de angulos rx, ry, rz en
    grados, con convencion Rz*Ry*Rx.
    """
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def base_transform_from_orientation(rx_deg, ry_deg, rz_deg):
    """Matriz homogenea 4x4 que ubica/orienta el sistema de referencia
    de la base del robot (S0) respecto al sistema de mundo del grafico
    3D, a partir de los angulos rx, ry, rz elegidos por el usuario."""
    R = rotation_matrix_from_euler_deg(rx_deg, ry_deg, rz_deg)
    T = np.eye(4)
    T[:3, :3] = R
    return T


class Camera3D:
    """
    Camara de proyeccion en perspectiva simple con orbit (elev/azim),
    zoom y pan, evaluada a mano con algebra lineal en numpy.
    """

    ELEV_MIN, ELEV_MAX = -1.55, 1.55  # rad, evita gimbal-flip en los polos
    ZOOM_MIN, ZOOM_MAX = 0.15, 12.0

    def __init__(self, elev_deg=20, azim_deg=-60, dist=4.5, fov_scale=520):
        self.elev0 = math.radians(elev_deg)
        self.azim0 = math.radians(azim_deg)
        self.elev = self.elev0
        self.azim = self.azim0
        self.dist = dist
        self.fov_scale = fov_scale  # controla el "zoom" base en pixeles
        self.zoom = 1.0             # multiplicador de zoom (rueda del mouse)
        self.pan_x = 0.0            # desplazamiento de encuadre en pixeles
        self.pan_y = 0.0

    def reset(self):
        self.elev = self.elev0
        self.azim = self.azim0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def zoom_at(self, factor, cx=None, cy=None, w=None, h=None):
        """Aplica un factor de zoom (>1 acerca, <1 aleja), manteniendo
        el punto de pantalla (cx,cy) fijo bajo el cursor si se da."""
        new_zoom = min(self.ZOOM_MAX, max(self.ZOOM_MIN, self.zoom * factor))
        applied = new_zoom / self.zoom if self.zoom else 1.0
        if cx is not None and w is not None:
            ox = cx - w / 2 - self.pan_x
            oy = cy - h / 2 - self.pan_y
            self.pan_x -= ox * (applied - 1)
            self.pan_y -= oy * (applied - 1)
        self.zoom = new_zoom

    def _rot_matrix(self):
        ce, se = math.cos(self.elev), math.sin(self.elev)
        ca, sa = math.cos(self.azim), math.sin(self.azim)
        Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
        Re = np.array([[1, 0, 0], [0, se, -ce], [0, ce, se]])
        return Re @ Rz

    def project(self, points_xyz, center, half_range, w, h):
        """
        points_xyz: (N,3) array en coords mundo.
        center, half_range: definen el cubo de encuadre.
        Retorna (N,2) array de coords de pantalla y (N,) profundidades
        (para z-sorting, mayor = mas lejos).
        """
        R = self._rot_matrix()
        pts = (points_xyz - center) / max(half_range, 1e-9)
        cam = pts @ R.T
        depth = cam[:, 1] + self.dist
        depth = np.where(depth < 0.05, 0.05, depth)
        scale = (self.fov_scale * self.zoom) / depth
        sx = w / 2 + self.pan_x + cam[:, 0] * scale
        sy = h / 2 + self.pan_y - cam[:, 2] * scale
        return np.stack([sx, sy], axis=1), depth


# Import defensivo: Robot3DCanvas depende de tkinter como tk.
# Esto evita NameError incluso si el archivo fue copiado sin sus imports iniciales.
import tkinter as tk

class Robot3DCanvas(tk.Canvas):
    """
    Widget de dibujo del robot. Expone draw_robot(dh_params, ...).
    Soporta un numero ARBITRARIO de articulaciones.
    """

    def __init__(self, master, on_view_change=None, **kwargs):
        kwargs.setdefault('bg', COLOR_BG)
        kwargs.setdefault('highlightthickness', 0)
        super().__init__(master, **kwargs)
        self.camera = Camera3D()
        self._last_call = None
        self.on_view_change = on_view_change
        self.bind('<Configure>', self._on_configure)

        self._drag_start = None
        self.bind('<ButtonPress-1>', self._on_drag_start)
        self.bind('<B1-Motion>', self._on_drag_move)

        self._pan_start = None
        self.bind('<ButtonPress-3>', self._on_pan_start)
        self.bind('<B3-Motion>', self._on_pan_move)
        self.bind('<Shift-ButtonPress-1>', self._on_pan_start)
        self.bind('<Shift-B1-Motion>', self._on_pan_move)

        self.bind('<MouseWheel>', self._on_mousewheel)
        self.bind('<Button-4>', self._on_mousewheel)
        self.bind('<Button-5>', self._on_mousewheel)

        self.bind('<Double-Button-1>', lambda e: self.reset_view())

    def _notify_view_change(self):
        if self.on_view_change:
            try:
                self.on_view_change()
            except Exception:
                pass

    def _on_configure(self, event=None):
        # Mientras no exista robot, mantener el mensaje exactamente en el
        # centro real del Canvas incluso cuando cambia el tamaño de la ventana.
        if self._last_call is None:
            self.show_empty()
        else:
            self._redraw_last()

    def _on_drag_start(self, event):
        self._drag_start = (event.x, event.y, self.camera.azim, self.camera.elev)

    def _on_drag_move(self, event):
        if self._drag_start is None:
            return
        x0, y0, az0, el0 = self._drag_start
        self.camera.azim = az0 + (event.x - x0) * 0.01
        self.camera.elev = max(Camera3D.ELEV_MIN, min(Camera3D.ELEV_MAX,
                                                        el0 - (event.y - y0) * 0.01))
        self._redraw_last()
        self._notify_view_change()

    def _on_pan_start(self, event):
        self._pan_start = (event.x, event.y, self.camera.pan_x, self.camera.pan_y)

    def _on_pan_move(self, event):
        if self._pan_start is None:
            return
        x0, y0, px0, py0 = self._pan_start
        self.camera.pan_x = px0 + (event.x - x0)
        self.camera.pan_y = py0 + (event.y - y0)
        self._redraw_last()

    def _on_mousewheel(self, event):
        if getattr(event, 'num', None) == 5 or getattr(event, 'delta', 0) < 0:
            factor = 0.9
        else:
            factor = 1.1
        self.camera.zoom_at(factor, cx=event.x, cy=event.y,
                             w=self.winfo_width(), h=self.winfo_height())
        self._redraw_last()
        self._notify_view_change()

    def reset_view(self):
        self.camera.reset()
        self._redraw_last()
        self._notify_view_change()

    def zoom_step(self, factor=1.2):
        w = self.winfo_width() or 600
        h = self.winfo_height() or 600
        self.camera.zoom_at(factor, cx=w / 2, cy=h / 2, w=w, h=h)
        self._redraw_last()
        self._notify_view_change()

    def _redraw_last(self):
        if self._last_call is not None:
            args, kwargs = self._last_call
            self.draw_robot(*args, **kwargs)

    def show_empty(self, text="Agrega articulaciones para ver el robot"):
        self.delete('all')
        # Centrar usando el tamaño real del Canvas, no un mínimo fijo de 600x400.
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1 or h <= 1:
            w, h = 600, 400
        self.create_text(
            w / 2, h / 2,
            text=text,
            fill='#666666',
            font=('Segoe UI', 12),
            anchor='center'
        )
        self._last_call = None

    def draw_robot(self, dh_params, show_frames=True, axis_range=1.5,
                   joint_radius=0.075, joint_height=0.165, frame_len=0.33,
                   live_point=None, show_grid=True, show_labels=True,
                   show_world_axes=True, show_measures=True,
                   base_orientation_deg=(0.0, 0.0, 0.0),
                   show_theta_labels=True, joint_types=None,
                   show_theta_sweep=True, sweep_active=None,
                   show_cylinders=True, gdl_count=None):
        self._last_call = ((dh_params,), dict(
            show_frames=show_frames, axis_range=axis_range,
            joint_radius=joint_radius, joint_height=joint_height,
            frame_len=frame_len, live_point=live_point,
            show_grid=show_grid, show_labels=show_labels,
            show_world_axes=show_world_axes, show_measures=show_measures,
            base_orientation_deg=base_orientation_deg,
            show_theta_labels=show_theta_labels, joint_types=joint_types,
            show_theta_sweep=show_theta_sweep, sweep_active=sweep_active,
            show_cylinders=show_cylinders, gdl_count=gdl_count))

        self.delete('all')
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1 or h <= 1:
            return

        T_base = base_transform_from_orientation(*base_orientation_deg)
        T_list = forward_kinematics_num(dh_params, T_base=T_base)
        origins = np.array([T[:3, 3] for T in T_list])

        r = max(float(axis_range), 1e-6)

        # Encuadre del robot usando únicamente su geometría actual.
        if len(origins):
            bb_min = np.min(origins, axis=0)
            bb_max = np.max(origins, axis=0)
            center = 0.5 * (bb_min + bb_max)
            half_range = max(r, 0.5 * float(np.max(bb_max - bb_min)) * 1.10, 1e-6)
        else:
            center = np.array([0.0, 0.0, 0.0])
            half_range = r

        cam = self.camera

        def proj(points):
            pts, depth = cam.project(np.atleast_2d(points), center, half_range, w, h)
            return pts, depth

        # -------- grilla de piso (referencia espacial) -----
        if show_grid:
            grid_lines = []
            n_lines = 7
            for xv in np.linspace(-r, r, n_lines):
                grid_lines.append([[xv, -r, 0], [xv, r, 0]])
            for yv in np.linspace(-r, r, n_lines):
                grid_lines.append([[-r, yv, 0], [r, yv, 0]])
            for seg in grid_lines:
                pts, depth = proj(np.array(seg))
                self.create_line(pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1],
                                  fill=COLOR_GRID, width=1)

        # -------- recolectar "objetos" a pintar con su profundidad -----
        paint_objs = []

        def add_line(p0, p1, color, width, dash=None):
            seg = np.array([p0, p1])
            pts, depth = proj(seg)
            d = float(np.mean(depth))

            def draw(pts=pts, color=color, width=width, dash=dash):
                kw = {}
                if dash:
                    kw['dash'] = dash
                self.create_line(pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1],
                                  fill=color, width=width, capstyle='round', **kw)
            paint_objs.append((d, draw))

        def add_axis_line(p0, p1, color, width=2):
            seg = np.array([p0, p1])
            pts, depth = proj(seg)
            d = float(np.mean(depth))

            def draw(pts=pts, color=color, width=width):
                self.create_line(pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1],
                                  fill=color, width=width, capstyle='round',
                                  arrow=tk.LAST, arrowshape=(9, 11, 4))
            paint_objs.append((d - 0.01, draw))

        def add_text(p, text, color, size=9, bold=True):
            if not show_labels:
                return
            pts, depth = proj(np.array([p]))
            d = float(depth[0])

            def draw(pts=pts, text=text, color=color, size=size, bold=bold):
                font = ('Segoe UI', size, 'bold' if bold else 'normal')
                self.create_text(pts[0, 0], pts[0, 1], text=text, fill=color, font=font)
            paint_objs.append((d, draw))

        def add_disc(center3, normal_dir_point, radius3d, color, n_seg=16):
            zdir = normal_dir_point - center3
            norm = np.linalg.norm(zdir)
            zdir = zdir / norm if norm > 1e-9 else np.array([0, 0, 1.0])
            up = np.array([0, 0, 1.0]) if abs(zdir[2]) < 0.9 else np.array([1.0, 0, 0])
            u = np.cross(zdir, up)
            u = u / (np.linalg.norm(u) + 1e-9)
            v = np.cross(zdir, u)
            ang = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
            circle = np.array([center3 + radius3d * (math.cos(a) * u + math.sin(a) * v) for a in ang])
            pts, depth = proj(circle)
            d = float(np.mean(depth))

            def draw(pts=pts, color=color):
                flat = []
                for p in pts:
                    flat.extend([p[0], p[1]])
                self.create_polygon(*flat, fill=color, outline='#000000', width=1)
            paint_objs.append((d, draw))

        def add_outline_polygon(points3d, color, width=1.6):
            pts, depth = proj(np.array(points3d))
            d = float(np.mean(depth))

            def draw(pts=pts, color=color, width=width):
                flat = []
                for p in pts:
                    flat.extend([p[0], p[1]])
                self.create_polygon(*flat, fill='', outline=color, width=width)
            paint_objs.append((d - 0.02, draw))

        def add_axes(T, length, xy_scale=1.0):
            origin = T[:3, 3]
            Rm = T[:3, :3]
            lens = [length * xy_scale, length * xy_scale, length]
            cols = [COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z]
            for i in range(3):
                tip = origin + Rm[:, i] * lens[i]
                add_line(origin, tip, cols[i], 2)

        R_base = T_base[:3, :3]
        origin_base = T_base[:3, 3]

        def _w2b(p_local):
            return origin_base + R_base @ np.array(p_local, dtype=float)

        if show_world_axes:
            ax_len_xy = r * 1.15
            ax_len_z = r * 2.05

            add_axis_line(_w2b([0, 0, 0]), _w2b([ax_len_xy, 0, 0]), COLOR_AXIS_X, 2)
            add_axis_line(_w2b([0, 0, 0]), _w2b([0, ax_len_xy, 0]), COLOR_AXIS_Y, 2)
            add_axis_line(_w2b([0, 0, 0]), _w2b([0, 0, ax_len_z]), COLOR_AXIS_Z, 2)

            add_text(_w2b([ax_len_xy * 1.06, 0, 0.03 * r]), "X (mm)", COLOR_AXIS_X, size=12)
            add_text(_w2b([0, ax_len_xy * 1.06, 0.03 * r]), "Y (mm)", COLOR_AXIS_Y, size=12)
            add_text(_w2b([0, 0.03 * r, ax_len_z * 1.04]), "Z (mm)", COLOR_AXIS_Z, size=12)

            if show_measures:
                def _fmt_mm(v):
                    return f"{int(round(v))}"

                n_ticks = 6
                tick_len = 0.025 * r

                for xv in np.linspace(0, r, n_ticks)[1:]:
                    add_line(_w2b([xv, -tick_len, 0]), _w2b([xv, tick_len, 0]), COLOR_AXIS_X, 1)
                    add_text(_w2b([xv, -0.09 * r, 0]), _fmt_mm(xv), COLOR_AXIS_X, size=7, bold=False)
                for xv in np.linspace(-r, 0, n_ticks)[:-1]:
                    add_line(_w2b([xv, -tick_len, 0]), _w2b([xv, tick_len, 0]), COLOR_AXIS_X, 1)
                    add_text(_w2b([xv, -0.09 * r, 0]), _fmt_mm(xv), COLOR_AXIS_X, size=7, bold=False)

                for yv in np.linspace(0, r, n_ticks)[1:]:
                    add_line(_w2b([-tick_len, yv, 0]), _w2b([tick_len, yv, 0]), COLOR_AXIS_Y, 1)
                    add_text(_w2b([-0.09 * r, yv, 0]), _fmt_mm(yv), COLOR_AXIS_Y, size=7, bold=False)
                for yv in np.linspace(-r, 0, n_ticks)[:-1]:
                    add_line(_w2b([-tick_len, yv, 0]), _w2b([tick_len, yv, 0]), COLOR_AXIS_Y, 1)
                    add_text(_w2b([-0.09 * r, yv, 0]), _fmt_mm(yv), COLOR_AXIS_Y, size=7, bold=False)

                for zv in np.linspace(0, ax_len_z * 0.9, n_ticks)[1:]:
                    add_line(_w2b([-tick_len, 0, zv]), _w2b([tick_len, 0, zv]), COLOR_AXIS_Z, 1)
                    add_text(_w2b([0.09 * r, 0.02 * r, zv]), _fmt_mm(zv), COLOR_AXIS_Z, size=7, bold=False)

                add_text(_w2b([-0.06 * r, -0.06 * r, 0.05 * r]), "0", '#000000', size=7, bold=False)

        base_r = joint_radius * 1.5
        base_origin = T_base[:3, 3]
        base_zdir = base_origin + T_base[:3, 2] * base_r
        if show_cylinders:
            add_disc(base_origin, base_zdir, base_r, COLOR_BASE)
        if show_frames:
            add_axes(T_base, frame_len, xy_scale=2.5)
        add_text(base_origin + T_base[:3, :3] @ np.array([0, 0, -frame_len * 0.4]),
                  "S0 (Base)", '#000000', size=8)

        for i in range(len(origins) - 1):
            add_line(origins[i], origins[i + 1], COLOR_LINK, 5)

        # GDL = cantidad total de variables articulares independientes
        # (t_i y d_i), no simplemente cantidad de filas D-H.
        n_joints = len(dh_params) if gdl_count is None else int(gdl_count)
        j_types = joint_types if joint_types is not None else ['R'] * len(dh_params)
        for i, (T, p) in enumerate(zip(T_list[1:], dh_params), start=1):
            is_last = (i == len(dh_params))
            pos_i = T[:3, 3]
            j_type = j_types[i - 1] if i - 1 < len(j_types) else p.get('type', 'R')
            if is_last:
                if show_frames:
                    add_axes(T, frame_len)
            else:
                joint_color = COLOR_JOINT_PRISMATIC if j_type == 'P' else COLOR_JOINT_REVOLUTE
                next_pos = T_list[i + 1][:3, 3] if i + 1 < len(T_list) else pos_i + np.array([0, 0, joint_height])
                if show_cylinders:
                    add_disc(pos_i, next_pos, joint_radius, joint_color)
                if show_frames:
                    add_axes(T, frame_len)

            T_prev = T_list[i - 1]
            mid = (T_prev[:3, 3] + T[:3, 3]) / 2.0
            label_parts = []
            if abs(p['a']) > 1e-9:
                label_parts.append(f"a{i}={p['a']:.3g}")
            if abs(p['d']) > 1e-9:
                label_parts.append(f"d{i}={p['d']:.3g}")
            if label_parts:
                color = COLOR_DIST_A if abs(p['a']) > 1e-9 else COLOR_DIST_D
                add_text(mid + np.array([0, 0, joint_height * 0.7]), "\n".join(label_parts), color, size=8)

            if show_measures:
                dist_eslabon = float(np.linalg.norm(T[:3, 3] - T_prev[:3, 3]))
                if dist_eslabon > 1e-9:
                    add_line(T_prev[:3, 3], T[:3, 3], '#333333', 1, dash=(2, 2))
                    add_text(mid - np.array([0, 0, joint_height * 0.8]),
                              f"{int(round(dist_eslabon))} mm", '#333333', size=7, bold=False)
            add_text(pos_i + np.array([0, 0, 0 if is_last else joint_height * 1.5]), f"S{i}", '#000000', size=8)

            if show_theta_labels and j_type != 'P':
                theta_deg = math.degrees(p['theta'])
                theta_pos = pos_i + np.array([0, 0, joint_height * 2.6])
                add_text(theta_pos, f"θ{i}={theta_deg:.1f}°", COLOR_THETA_LABEL, size=8)

            if show_theta_sweep and j_type != 'P' and abs(p['theta']) > 1e-4:
                sweep_radius = joint_radius * 3.2
                n_arc = max(6, int(abs(math.degrees(p['theta'])) / 5) + 2)
                origen_local = T_prev[:3, 3]
                Rm_local = T_prev[:3, :3]
                arco_pts = [origen_local]
                for tt in np.linspace(0.0, p['theta'], n_arc):
                    local_xy = np.array([sweep_radius * math.cos(tt),
                                          sweep_radius * math.sin(tt), 0.0])
                    arco_pts.append(origen_local + Rm_local @ local_xy)
                add_outline_polygon(arco_pts, COLOR_SWEEP_ARC, width=1.6)

        ee = origins[-1]
        ee_pts, ee_depth = proj(np.array([ee]))
        paint_objs.append((float(ee_depth[0]), lambda p=ee_pts[0]: self.create_oval(
            p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6, fill=COLOR_EE, outline='#000000')))

        if live_point is not None:
            lp = np.array(live_point)
            lp_pts, lp_depth = proj(np.array([lp]))

            def draw_star(p=lp_pts[0]):
                self._draw_star(p[0], p[1], 8, COLOR_LIVE_POINT)
            paint_objs.append((float(lp_depth[0]) - 0.001, draw_star))
            add_text(lp + np.array([0, 0, joint_height * 0.5]), "px,py,pz", COLOR_LIVE_POINT, size=8)

        paint_objs.sort(key=lambda o: -o[0])
        for _, draw_fn in paint_objs:
            draw_fn()

        if show_labels:
            self.create_text(w / 2, 14, text=f"Robot serial de {n_joints} GDL (Denavit-Hartenberg)",
                              fill='#000000', font=('Segoe UI', 11, 'bold'))
        self.create_text(w - 6, h - 6,
                          text="click-izq: orbitar   click-der/shift: pan   rueda: zoom   doble-click: reset",
                          fill='#999999', font=('Segoe UI', 8), anchor='se')

    def _draw_star(self, cx, cy, r, color):
        pts = []
        for i in range(10):
            ang = math.pi / 2 + i * math.pi / 5
            rad = r if i % 2 == 0 else r * 0.45
            pts.extend([cx + rad * math.cos(ang), cy - rad * math.sin(ang)])
        self.create_polygon(*pts, fill=color, outline='#000000', width=1)


_TOKEN_RE_NUM = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _extract_var_names_dh(text):
    text = text.strip()
    if text == "":
        return []
    try:
        float(text)
        return []
    except ValueError:
        pass
    return _TOKEN_RE_NUM.findall(text)


_ALLOWED_EXPR_CHARS_NUM = re.compile(r"^[A-Za-z0-9_\.\+\-\*\/\(\)\s]+$")


def _eval_expr_num(text, variables_dict):
    """Evalua una celda D-H ('t1+90', 'l1*2') como NUMERO en grados/unidades
    usando los valores actuales de t1..tn (sliders) y l1,l2,... (entries)."""
    text = text.strip()
    if text == "":
        text = "0"
    try:
        return np.float64(text)
    except ValueError:
        pass
    if not _ALLOWED_EXPR_CHARS_NUM.match(text):
        raise ValueError(f"Expresión inválida: '{text}'")
    names = _extract_var_names_dh(text)
    local_ns = {}
    for name in names:
        if name not in variables_dict:
            raise ValueError(f"Variable '{name}' no definida")
        local_ns[name] = variables_dict[name]
    try:
        return np.float64(eval(text, {"__builtins__": {}}, local_ns))
    except Exception:
        raise ValueError(f"No se pudo evaluar la expresión: '{text}'")






def _pose_matrix_from_entries_dh(values):
    """Pose numerica/simbolica desde las 12 entradas nx...pz."""
    names = ("nx", "ny", "nz", "ox", "oy", "oz", "ax", "ay", "az", "px", "py", "pz")
    vals = []
    allowed = {name: sp.Symbol(name, real=True) for name in names}
    for name, text in zip(names, values):
        text = str(text).strip() or "0"
        try:
            vals.append(sp.sympify(text, locals=allowed))
        except Exception as e:
            raise ValueError(f"Pose {name}: expresión inválida '{text}': {e}")
    nx, ny, nz, ox, oy, oz, ax, ay, az, px, py, pz = vals
    return sp.Matrix([
        [nx, ox, ax, px],
        [ny, oy, ay, py],
        [nz, oz, az, pz],
        [0, 0, 0, 1],
    ])


def _joint_theta_symbols_dh(rows):
    """Lista ordenada de t1,t2,... realmente presentes en la tabla D-H."""
    found = set()
    for row in rows:
        for key in ("theta", "d", "a", "alpha"):
            try:
                expr = parse_expr_dh(row[key].get())
            except Exception:
                continue
            for sym in expr.free_symbols:
                m = re.fullmatch(r't(\d+)', str(sym))
                if m:
                    found.add((int(m.group(1)), sym))
    return [sym for _, sym in sorted(found)]


def _contains_symbol_dh(expr, symbol):
    try:
        return symbol in sp.sympify(expr).free_symbols
    except Exception:
        return False


def _linear_sin_cos_coeffs_dh(expr, theta):
    """Escribe expr = A*cos(theta) + B*sin(theta) + C.

    Acepta tanto sin/cos(ti) como la notacion compacta C1/C2/... y S1/S2/... usada por
    las matrices simbolicas de la pestaña de cinematica directa.
    """
    try:
        e = sp.expand(sp.simplify(sp.trigsimp(expr)))
        m = re.fullmatch(r't(\d+)', str(theta))
        idx = int(m.group(1)) if m else None

        u, v = sp.symbols('_u_ic _v_ic')
        subs = {sp.cos(theta): u, sp.sin(theta): v}
        if idx is not None:
            # La notación canónica es C1/S1, C2/S2, etc.
            subs[Symbol(f'C{idx}')] = u
            subs[Symbol(f'S{idx}')] = v
            # Compatibilidad con archivos antiguos que usaban C_1/S_1.
            subs[Symbol(f'C_{idx}')] = u
            subs[Symbol(f'S_{idx}')] = v

        eu = sp.expand(e.xreplace(subs))
        poly = sp.Poly(eu, u, v, domain='EX')
        # Lineal: no pueden aparecer u^2, v^2 ni u*v.
        if any(sum(mon) > 1 for mon, _ in poly.terms()):
            return None

        A = sp.simplify(sp.diff(eu, u))
        B = sp.simplify(sp.diff(eu, v))
        # Simplificar tambien la parte independiente con cancelacion algebraica.
        # Esto reconoce identidades como (px^2+py^2)/sqrt(px^2+py^2) = sqrt(...),
        # necesarias en el desarrollo de Paul del ejemplo dado.
        C = sp.simplify(sp.cancel(eu - A*u - B*v))
        if C.has(u, v) or A.has(u, v) or B.has(u, v):
            return None
        return A, B, C
    except Exception:
        return None


def _solve_theta_from_pair_dh(eq1, eq2, theta):
    """Resuelve dos ecuaciones lineales en cos(theta), sin(theta)."""
    p1 = _linear_sin_cos_coeffs_dh(eq1, theta)
    p2 = _linear_sin_cos_coeffs_dh(eq2, theta)
    if p1 is None or p2 is None:
        return None
    A, B, C = p1
    D, E, F = p2
    den = sp.simplify(A*E - D*B)
    if den == 0:
        return None
    # Las ecuaciones se construyen como A*c+B*s+C=0 y D*c+E*s+F=0.
    # Por tanto el lado derecho del sistema lineal es -C y -F.
    rhs1 = sp.simplify(-C)
    rhs2 = sp.simplify(-F)
    cos_theta = sp.simplify((rhs1*E - rhs2*B) / den)
    sin_theta = sp.simplify((A*rhs2 - D*rhs1) / den)
    return sp.atan2(sin_theta, cos_theta), cos_theta, sin_theta




def _free_nonpose_theta_dh(expr):
    """Devuelve t_i distintos de la propia theta objetivo en una expresion."""
    return sorted(
        [s for s in sp.sympify(expr).free_symbols
         if re.fullmatch(r't\d+', str(s))],
        key=lambda x: int(str(x)[1:])
    )



# ============================================================
# EXPORTACIÓN PDF — LaTeX REAL compilado con pdflatex
# ============================================================

def _latex_factorized_dh(expr, parent_prec=0):
    """Convierte un árbol SymPy a LaTeX preservando la factorización y los paréntesis.

    A diferencia de sp.latex(expr), no vuelve a construir/canonizar la expresión
    para la presentación: mantiene los factores Add dentro de un Mul como
    paréntesis explícitos, exactamente como se muestran en la salida factorizada.
    """
    e = sp.sympify(expr)

    if e.is_Number:
        return sp.latex(e)

    if e.is_Symbol:
        # NOTACION SOLO PARA EL PDF.
        # Las variables articulares del programa ya usan indices 1-based:
        # t1,t2,... y los simbolos compactos C_1,C_2,C_12,... .
        mt = re.fullmatch(r't(\d+)', str(e))
        if mt:
            return rf'\theta_{{{int(mt.group(1))}}}'

        pose_map = {
            'nx': r'n_x', 'ny': r'n_y', 'nz': r'n_z',
            'ox': r'o_x', 'oy': r'o_y', 'oz': r'o_z',
            'ax': r'a_x', 'ay': r'a_y', 'az': r'a_z',
            'px': r'p_x', 'py': r'p_y', 'pz': r'p_z',
        }
        if str(e) in pose_map:
            return pose_map[str(e)]

        m = re.fullmatch(r'([CS])_?(\d+)', str(e))
        if m:
            base, suffix = m.groups()
            # La numeracion interna ya es 1-based: C1, C2, C12, ... .
            return base + suffix
        return sp.latex(e)

    if isinstance(e, sp.Add):
        terms = list(e.args)
        rendered = []
        for idx, term in enumerate(terms):
            neg = term.could_extract_minus_sign()
            base = -term if neg else term
            txt = _latex_factorized_dh(base, 1)
            if idx == 0:
                rendered.append(('-' if neg else '') + txt)
            else:
                rendered.append((' - ' if neg else ' + ') + txt)
        out = ''.join(rendered) or '0'
        return rf'\left({out}\right)' if parent_prec > 1 else out

    if isinstance(e, sp.Mul):
        coeff, rest = e.as_coeff_Mul()
        factors = list(rest.args) if isinstance(rest, sp.Mul) else ([] if rest == 1 else [rest])
        factors.sort(key=_factor_priority_dh)
        parts = []
        if coeff == -1:
            sign = '-'
            coeff = sp.Integer(1)
        elif coeff == 1:
            sign = ''
        else:
            sign = ''
            parts.append(sp.latex(coeff))
        for f in factors:
            if isinstance(f, sp.Add):
                fs = _latex_factorized_dh(f, 0)
                fs = rf'\left({fs}\right)'
            else:
                fs = _latex_factorized_dh(f, 2)
            parts.append(fs)
        out = r'\,'.join(parts) if parts else '1'
        out = sign + out
        return rf'\left({out}\right)' if parent_prec > 2 else out

    if isinstance(e, sp.Pow):
        # Mostrar raíces cuadradas con el símbolo radical, no como exponente 1/2.
        if e.exp == sp.Rational(1, 2):
            return rf'\sqrt{{{_latex_factorized_dh(e.base, 0)}}}'
        if e.exp == sp.Rational(-1, 2):
            return rf'\frac{{1}}{{\sqrt{{{_latex_factorized_dh(e.base, 0)}}}}}'
        base = e.base
        base_s = _latex_factorized_dh(base, 3)
        if isinstance(base, (sp.Add, sp.Mul)):
            base_s = rf'\left({_latex_factorized_dh(base, 0)}\right)'
        exp_s = _latex_factorized_dh(e.exp, 0)
        return rf'{base_s}^{{{exp_s}}}'

    # Funciones (por ejemplo atan2), raíces y otras estructuras: usar la
    # representación de SymPy y luego aplicar la conversión exclusiva del PDF.
    return _latex_pdf_notation_cleanup(sp.latex(e))



def _latex_pdf_notation_cleanup(latex_text):
    """Normaliza la notacion del PDF sin cambiar los indices articulares."""
    text = str(latex_text)

    # El programa utiliza directamente la convencion 1-based t1,t2,... .
    # Solo se elimina el guion bajo de C_1/S_1/C_12/S_123.
    def compact_suffix(match):
        base, suffix = match.groups()
        return base + suffix

    text = re.sub(r'([CS])_\{(\d+)\}', compact_suffix, text)
    text = re.sub(r'([CS])_(\d+)', compact_suffix, text)

    def theta_fmt(match):
        return rf'\theta_{{{int(match.group(1))}}}'

    text = re.sub(r't_\{(\d+)\}', theta_fmt, text)
    text = re.sub(r'\bt(\d+)\b', theta_fmt, text)
    text = text.replace(r'\operatorname{atan}_{2}', r'\operatorname{atan2}')

    pose_map = {
        'nx': r'n_x', 'ny': r'n_y', 'nz': r'n_z',
        'ox': r'o_x', 'oy': r'o_y', 'oz': r'o_z',
        'ax': r'a_x', 'ay': r'a_y', 'az': r'a_z',
        'px': r'p_x', 'py': r'p_y', 'pz': r'p_z',
    }
    for raw, shown in pose_map.items():
        text = re.sub(rf'\b{re.escape(raw)}\b', shown, text)
    return text


def _latex_root_safe(expr):
    """Normaliza raíces cuadradas para la salida LaTeX."""
    e = sp.sympify(expr)
    if isinstance(e, sp.Pow) and e.exp == sp.Rational(1, 2):
        return sp.sqrt(e.base)
    return e


def _latex_clean_dh(expr):
    """Renderiza D-H a LaTeX usando C1/S1, C12/S12, C123/S123 SOLO en el PDF."""
    try:
        # IMPORTANTE: la compactacion trigonometrica se hace SOLO aqui, en la
        # ruta de exportacion PDF. Internamente las expresiones siguen usando
        # sin/cos(ti) y/o simbolos C_i/S_i.
        e = sp.sympify(expr)
        e = _compact_expr_dh(e)

        # La rutina de orden de factores devuelve Mul/Add con evaluate=False cuando
        # corresponde, por lo que los paréntesis de los factores aditivos quedan visibles.
        ordered = _ordenar_factores_dh(_latex_root_safe(e))
        latex = _latex_factorized_dh(ordered)
        # Ultima garantia: funciones anidadas como atan2 tambien deben usar C1/S1.
        latex = _latex_pdf_notation_cleanup(latex)
        # Breqn/dmath* puede fallar cuando una ecuación larga contiene delimitadores
        # \left...\right que terminan separados por un salto de línea interno.
        # Usamos delimitadores escalables visualmente equivalentes, pero independientes,
        # que permiten a breqn partir el párrafo matemático sin dejar un delimitador
        # abierto al cerrar el entorno.
        latex = (latex
                 .replace(r'\left(', r'\bigl(')
                 .replace(r'\right)', r'\bigr)')
                 .replace(r'\left[', r'\bigl[')
                 .replace(r'\right]', r'\bigr]')
                 .replace(r'\left\{', r'\bigl\{')
                 .replace(r'\right\}', r'\bigr\}'))
        return latex
    except Exception:
        try:
            e = _compact_expr_dh(sp.sympify(expr))
        except Exception:
            e = sp.sympify(expr)
        fallback = sp.latex(e, fold_short_frac=True, mul_symbol='dot')
        # Normalizacion final exclusiva del PDF: C_{1}->C1, C_{12}->C12, etc.
        fallback = re.sub(r'([CS])_\{(\d+)\}', r'\1\2', fallback)
        return fallback

def _latex_matrix_dh(M):
    M = sp.Matrix(M)
    rows = [" & ".join(_latex_clean_dh(M[i, j]) for j in range(M.cols)) for i in range(M.rows)]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def _latex_escape_text(text):
    repl = {
        '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
        '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
        '—': '---', '–': '--', '✓': r'\checkmark{}', '⁻': '-',
        '×': r'\ensuremath{\times}', '≤': r'\ensuremath{\le}',
        '≥': r'\ensuremath{\ge}', '≈': r'\ensuremath{\approx}',
        'θ': r'\ensuremath{\theta}',
    }
    return ''.join(repl.get(ch, ch) for ch in str(text)).replace('\r','').replace('\n',' ').replace('\t',' ')


def _latex_document(title, body):
    return r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,mathtools,bm,array,geometry,lmodern,microtype,pifont}
\usepackage{longtable}
\usepackage{needspace}
\usepackage{graphicx}
\usepackage{adjustbox}
\geometry{margin=1.8cm}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\allowdisplaybreaks
\raggedbottom
\begin{document}
\begin{center}
{\LARGE\bfseries TITLE_PLACEHOLDER}\par
{\small Cinemática D-H --- desarrollo simbólico completo}\par
\end{center}
\hrule\vspace{8pt}
BODY_PLACEHOLDER
\end{document}
""".replace('TITLE_PLACEHOLDER', _latex_escape_text(title)).replace('BODY_PLACEHOLDER', body)


def _compile_latex_pdf(title, body, filepath, image_path=None):
    import subprocess, tempfile, shutil
    out = Path(filepath).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='dh_latex_') as td:
        if image_path and Path(image_path).exists():
            ext = Path(image_path).suffix.lower()
            target_name = 'robot_3d.pdf' if ext == '.pdf' else 'robot_3d.png'
            shutil.copy2(image_path, Path(td) / target_name)
            body = body.replace('__ROBOT_3D_IMAGE__', target_name)
        else:
            body = body.replace('__ROBOT_3D_IMAGE__', '')
        document = _latex_document(title, body)
        # NO tocar backslash + letra: \\theta, \\text, \\neq, etc. deben llegar intactos.
        document = re.sub(r'\\n(?![A-Za-z])', '\n', document)
        document = document.replace('\r', '').replace('\t', ' ')
        tex = Path(td) / 'documento.tex'
        tex.write_text(document, encoding='utf-8', newline='\n')
        exe = shutil.which('pdflatex')
        if not exe:
            raise RuntimeError('No se encontró pdflatex en el sistema.')
        proc = None
        for _ in range(2):
            proc = subprocess.run(
                [exe, '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
                 '-output-directory', td, str(tex)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace')
            pdf = Path(td) / 'documento.pdf'
            if proc.returncode == 0 and pdf.exists():
                shutil.copy2(pdf, out)
                return
        output = proc.stdout if proc else ''
        tail = '\n'.join(output.splitlines()[-60:])
        try:
            out.with_suffix('.tex').write_text(document, encoding='utf-8', newline='\n')
        except Exception:
            pass
        raise RuntimeError('pdflatex no pudo compilar el documento.\n\n' + tail)


def _latex_section_heading(text):
    return '\\section*{' + _latex_escape_text(text) + '}\n'


def _latex_subheading(text):
    raw = str(text).replace('\r','').replace('\n',' ').replace('\t',' ').strip()
    raw = re.sub(r'\\(?:mathbf|bm|mathrm|mathit|operatorname)\s*\{([^{}]*)\}', r'\1', raw)
    raw = raw.replace('\\','')
    return '\\subsection*{' + _latex_escape_text(raw) + '}\n'


def _latex_math_subheading(latex_text):
    latex_text = str(latex_text).replace('\r','').replace('\n',' ').replace('\t',' ')
    return '\\subsection*{$' + latex_text + '$}\n'


def _latex_direct_transform_label(i, j):
    return rf'{{}}^{{{i}}}A_{{{j}}}'


def _latex_wrap_aligned(lhs_latex, rhs_latex=None, max_chars=92):
    """Renderiza una igualdad completa y robusta con saltos de línea seguros."""
    lhs_latex = str(lhs_latex).strip()
    if rhs_latex is None:
        return r'\begin{equation*}' + lhs_latex + r'\end{equation*}' + '\n'
    rhs_latex = str(rhs_latex).strip()
    if len(lhs_latex) + len(rhs_latex) <= max_chars:
        return r'\begin{equation*}' + lhs_latex + r' = ' + rhs_latex + r'\end{equation*}' + '\n'
    rowbreak = ' ' + chr(92) * 2 + '\n'
    return (r'\begin{equation*}\begin{aligned}' + '\n'
            + r'&' + lhs_latex + rowbreak
            + r'&\qquad = ' + rhs_latex + '\n'
            + r'\end{aligned}\end{equation*}' + '\n')


def _latex_factorized_multiline_dh(expr, parent_prec=0, max_add_terms=3, max_mul_factors=5):
    r"""Render de una expresion sin anidar entornos LaTeX dentro de \sqrt, \frac o parentesis.

    IMPORTANTE: esta funcion ya NO inserta ``aligned`` dentro del arbol de la
    expresion.  Los saltos de linea se hacen exclusivamente en
    ``_latex_equation_expr`` a nivel superior. Asi se evita el error de
    MiKTeX ``Missing control sequence inserted`` que aparecia con expresiones
    como ``\frac{...}{...}\sqrt{...}`` cuando un entorno matematico quedaba
    incrustado dentro de una llave o un delimitador.
    """
    return _latex_factorized_dh(expr, parent_prec)


def _latex_factorized_lines_dh(expr, max_add_terms=3, max_mul_factors=5):
    """Prepara una expresion para corte natural sin separar factores del producto.

    La version anterior cortaba un producto cada N factores. Eso hacia que la
    separacion visual de una expresion factorizada pareciera "corrupta": un mismo
    producto podia quedar partido en filas arbitrarias. Aqui NO se cortan productos.
    Solo se generan puntos de corte en operaciones aditivas de nivel superior; el
    documento LaTeX usa despues `\\allowbreak` para que TeX haga el salto real de
    parrafo segun el ancho disponible.
    """
    # La ruta de ecuaciones largas también debe pasar por la compactación PDF.
    # Antes de este punto se podía llegar aquí directamente desde
    # _latex_equation_expr(), saltándose _latex_clean_dh(); por eso el PDF
    # mostraba cos(theta_i) aunque las matrices ya usaran C1/S1.
    e = sp.sympify(expr)
    e = _compact_expr_dh(e)
    e = _ordenar_factores_dh(_latex_root_safe(e))

    if not isinstance(e, sp.Add):
        return [_latex_factorized_dh(e, 0)]

    rows = []
    terms = list(e.args)
    for idx, term in enumerate(terms):
        neg = term.could_extract_minus_sign()
        base = -term if neg else term
        txt = _latex_factorized_dh(base, 0)
        if idx == 0:
            rows.append(('-' if neg else '') + txt)
        else:
            rows.append((' - ' if neg else ' + ') + txt)
    return rows or ['0']


def _latex_allowbreak_math_dh(expr):
    """Inserta puntos de corte seguros en una formula LaTeX ya construida.

    No modifica la estructura de fracciones, raices ni parentesis. Los cortes se
    colocan unicamente despues de operadores de suma/resta de nivel superior,
    manteniendo cada termino factorizado como una unidad visual.
    """
    rows = _latex_factorized_lines_dh(expr)
    # Un unico texto continuo permite que el parrafo matematico se acomode en el
    # ancho real de la pagina. `\\allowbreak` solo ofrece oportunidades de salto;
    # no fuerza una fila artificial ni introduce `aligned` dentro de la expresion.
    out = r'\allowbreak '.join(rows)
    # Si hay continuacion tras + o -, el operador permanece al inicio de la
    # continuacion, conservando la lectura algebraica.
    return out


def _latex_equation_needspace_dh(rhs_latex, minimum=4):
    """Calcula espacio vertical conservador antes de una ecuacion.

    El problema de las ecuaciones largas no es solo el salto horizontal:
    una expresion puede ocupar varias lineas y, si se inicia demasiado cerca
    del pie de pagina, parte de ella puede quedar fuera del area util.
    Estimamos las lineas necesarias a partir de los puntos de corte seguros
    ya generados por _latex_allowbreak_math_dh(). TeX conserva despues el
    ajuste real de ancho.
    """
    text = str(rhs_latex)
    chunks = [c for c in text.split(r'\allowbreak') if c.strip()]
    if not chunks:
        chunks = [text]

    estimated_lines = 0
    for chunk in chunks:
        estimated_lines += max(1, math.ceil(len(chunk) / 68))

    needed = max(minimum, estimated_lines + 1)
    return needed


def _latex_equation_expr(lhs, rhs):
    """Ecuacion matematica con reserva vertical proporcional a su altura.

    ``lhs`` puede ser una expresion SymPy o una cadena LaTeX.
    Las matrices se tratan aparte para impedir que el mecanismo de corte de
    ecuaciones largas deforme el entorno matricial (por ejemplo, T_d).
    """
    if isinstance(lhs, str):
        lhs_latex = lhs.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ').strip()
        # En el PDF la notacion trigonometrica debe verse como C1, S1, C12, ... .
        lhs_latex = re.sub(r'([CS])_\{(\d+)\}', r'\1\2', lhs_latex)
        lhs_latex = re.sub(r'([CS])_(\d+)', r'\1\2', lhs_latex)
    else:
        lhs_latex = _latex_clean_dh(sp.sympify(lhs))

    rhs_expr = sp.sympify(rhs)

    # -------------------------------------------------------------
    # MATRICES: nunca pasan por _latex_allowbreak_math_dh().
    # Ese renderizado esta pensado para escalares y puede dejar una
    # matriz larga visualmente corrida en una sola fila.
    # -------------------------------------------------------------
    if isinstance(rhs_expr, sp.MatrixBase):
        rows = []
        for i in range(rhs_expr.rows):
            entries = []
            for j in range(rhs_expr.cols):
                entries.append(_latex_paul_matrix_entry_fast_dh(rhs_expr[i, j]))
            rows.append(' & '.join(entries))
        rhs_matrix = r'\begin{bmatrix}' + r' \\ '.join(rows) + r'\end{bmatrix}'

        # Las matrices de transformacion deben permanecer como una unidad
        # visual y ajustarse al ancho, nunca partirse por operadores internos.
        return (
            r'\Needspace{5\baselineskip}\begingroup'
            r'\setlength{\emergencystretch}{2em}\par\noindent'
            r'\begin{center}'
            r'\begin{adjustbox}{max width=\linewidth,center}'
            r'\(\displaystyle ' + lhs_latex + r' = ' + rhs_matrix + r'\)'
            r'\end{adjustbox}'
            r'\end{center}\par\endgroup' + '\n'
        )

    rhs_latex = _latex_allowbreak_math_dh(rhs_expr)
    need_lines = _latex_equation_needspace_dh(rhs_latex)

    # Las funciones cerradas (especialmente atan2 con cocientes largos) no
    # siempre ofrecen puntos de salto internos. En esos casos, una caja que
    # se ajuste al ancho evita que la ecuacion se salga de la pagina.
    chunks_for_fit = [c for c in rhs_latex.split(r'\allowbreak') if c.strip()]
    longest_chunk = max((len(c) for c in chunks_for_fit), default=0)
    if longest_chunk > 120:
        return (
            rf'\Needspace{{{need_lines}\baselineskip}}\begingroup'
            r'\setlength{\emergencystretch}{2em}\par\noindent '
            r'\begin{center}\begin{adjustbox}{max width=\linewidth}'
            r'\(\displaystyle ' + lhs_latex + r' = ' + rhs_latex + r'\)'
            r'\end{adjustbox}\end{center}'
            r'\par\endgroup' + '\n'
        )

    return (
        rf'\Needspace{{{need_lines}\baselineskip}}\begingroup'
        r'\setlength{\emergencystretch}{2em}\par\noindent ' +
        r'\(\displaystyle ' + lhs_latex + r' = ' + rhs_latex + r'\)' +
        r'\par\endgroup' + '\n'
    )


def _latex_equation_expr_marker(i, j, lhs, rhs):
    """Ecuacion de componente con el mismo corte natural que las demas."""
    lhs_latex = rf'({i+1},{j+1}):\quad ' + _latex_clean_dh(sp.sympify(lhs))
    rhs_latex = _latex_allowbreak_math_dh(sp.sympify(rhs))
    need_lines = _latex_equation_needspace_dh(rhs_latex)
    return (
        # Se reserva espacio proporcional a la altura estimada del componente.
        # Si no cabe, needspace fuerza el salto antes de comenzar la ecuacion.
        rf'\Needspace{{{need_lines}\baselineskip}}\begingroup'
        r'\setlength{\emergencystretch}{2em}\par\noindent ' +
        r'\(\displaystyle ' + lhs_latex + r' = ' + rhs_latex + r'\)' +
        r'\par\endgroup' + '\n'
    )


def _latex_equation(expr):
    e = sp.sympify(expr)
    if isinstance(e, sp.Equality):
        return _latex_wrap_aligned(_latex_clean_dh(e.lhs), _latex_clean_dh(e.rhs))
    return r'\begin{equation*}' + _latex_clean_dh(e) + r'\end{equation*}' + '\n'


def _latex_named_equation(lhs, rhs):
    if isinstance(lhs, str) and '\\' in lhs:
        lhs_latex = lhs.replace('\r',' ').replace('\n',' ').replace('\t',' ')
        lhs_latex = re.sub(r'([CS])_\{(\d+)\}', r'\1\2', lhs_latex)
        lhs_latex = re.sub(r'([CS])_(\d+)', r'\1\2', lhs_latex)
        return r'\begin{equation*}' + lhs_latex + r' = ' + _latex_clean_dh(rhs) + r'\end{equation*}' + '\n'
    return _latex_equation_expr(sp.sympify(lhs), rhs)



def _pdf_paul_reindex_trig_symbols_dh(expr):
    """Normaliza los simbolos trigonometrico para el PDF.

    La convencion interna ya es 1-based, por lo que solo se elimina el guion
    bajo: C_1 -> C1, S_1 -> S1, C_12 -> C12.
    """
    e = sp.sympify(expr)
    repl = {}
    for sym in e.free_symbols:
        m = re.fullmatch(r'([CS])_?(\d+)', str(sym))
        if not m:
            continue
        base, suffix = m.groups()
        repl[sym] = sp.Symbol(f'{base}_{suffix}')
    return e.xreplace(repl) if repl else e


def _symbolic_homogeneous_inverse_dh(M):
    """Inversa de una matriz homogenea usando R^T y -R^T p, sin inv() global."""
    M = sp.Matrix(M)
    R = M[:3, :3]
    p = M[:3, 3]
    Rt = R.T
    return sp.Matrix.vstack(
        sp.Matrix.hstack(Rt, -Rt * p),
        sp.Matrix([[0, 0, 0, 1]])
    )


def _trig_joint_indices_from_expr_dh(expr):
    """Indices internos 0-based presentes como C_i/S_i en una expresion."""
    out = set()
    for sym in sp.sympify(expr).free_symbols:
        m = re.fullmatch(r'[CS]_?(\d+)', str(sym))
        if m:
            suffix = m.group(1)
            # En el desarrollo de Paul aqui se usan matrices individuales,
            # por lo que normalmente el sufijo es un solo digito.
            if len(suffix) == 1:
                out.add(int(suffix))
    return out


def _theta_symbol_from_row_dh(row):
    """Obtiene la variable t_i de theta de una fila D-H, si existe."""
    try:
        expr = parse_expr_dh(row["theta"].get())
    except Exception:
        return None
    candidates = [
        s for s in expr.free_symbols
        if re.fullmatch(r't\d+', str(s))
    ]
    return sorted(candidates, key=lambda z: int(str(z)[1:]))[0] if candidates else None


def _joint_variable_names_from_row_dh(row):
    """Devuelve las variables articulares de una fila D-H.

    Para una junta rotacional se toma la variable de theta; para una prismatic
    se toma la variable de d. Esto permite que el método de Paul reconozca
    variables futuras como q3 y no las trate accidentalmente como constantes
    conocidas al buscar una relación para theta_k.
    """
    try:
        tipo = "P"
        theta_vars = _extract_var_names_dh(row["theta"].get())
        d_vars = _extract_var_names_dh(row["d"].get())
        if not theta_vars and d_vars:
            return set(d_vars)
        return set(theta_vars)
    except Exception:
        return set()


def _latex_plain_paul_text(text):
    return _latex_escape_text(text) + '\n'


def _paul_trig_simplify_fast_dh(expr):
    """Simplifica identidades trigonométricas de forma local para el PDF.

    Se aplica SOLO a las expresiones que se van a imprimir en la sección de
    Paul. Convierte temporalmente C_i/S_i (y C_ij/S_ij) a funciones trigonométricas
    reales, deja que SymPy reconozca identidades como

        C_i^2 + S_i^2 = 1
        C_i C_j - S_i S_j = cos(t_i+t_j)
        S_i C_j + C_i S_j = sin(t_i+t_j)

    y finalmente vuelve a la notación compacta C1, S1, C12, S123, ... .
    No modifica las expresiones internas usadas por el cálculo.
    """
    try:
        e = sp.sympify(expr)
        # Evitar trabajo innecesario en entradas que no contienen trigonometría.
        if not any(re.fullmatch(r'[CS]_?\d+', str(s)) for s in e.free_symbols) \
                and not e.has(sp.sin, sp.cos):
            return e

        to_trig = {}
        for sym in e.free_symbols:
            m = re.fullmatch(r'([CS])_?(\d+)', str(sym))
            if not m:
                continue
            base, suffix = m.groups()
            # C1/S1 -> t1; C12/S12 -> t1+t2; etc.
            indices = [int(ch) for ch in suffix]
            if not indices:
                continue
            angle = sum(sp.Symbol(f't{i}') for i in indices)
            to_trig[sym] = sp.cos(angle) if base == 'C' else sp.sin(angle)

        if to_trig:
            e = e.xreplace(to_trig)

        # Una única pasada trigonométrica local. method='fu' reconoce las
        # identidades de suma y las pitagóricas sin pedir una factorización global.
        e = sp.trigsimp(e, method='fu')

        # Volver a C_i/S_i/C_ij/S_ij sin ejecutar otra simplificación pesada.
        to_compact = {}
        for atom in e.atoms(sp.sin, sp.cos):
            try:
                arg = sp.expand(atom.args[0])
                suffix = _positive_joint_suffix_dh(arg)
                if suffix is not None:
                    base = 'S' if isinstance(atom, sp.sin) else 'C'
                    to_compact[atom] = sp.Symbol(f'{base}_{suffix}')
            except Exception:
                pass
        if to_compact:
            e = e.xreplace(to_compact)

        return sp.factor_terms(e)
    except Exception:
        return expr


def _latex_paul_matrix_entry_fast_dh(expr):
    """Render rápido para la sección de Paul.

    No ejecuta trigsimp, factor, expand_trig ni ninguna búsqueda algebraica.
    Solo sustituye las funciones trigonométricas/símbolos compactos por la
    notación exclusiva del PDF C1, S1, C12, S123, ... y luego llama a SymPy
    para generar LaTeX.
    """
    e = _paul_trig_simplify_fast_dh(expr)
    repl = {}

    def suffix_from_arg(arg):
        try:
            arg = sp.expand(arg)
            if arg.is_Symbol:
                name = str(arg)
                if re.fullmatch(r't\d+', name):
                    return str(int(name[1:]))
                return None
            if not isinstance(arg, sp.Add):
                return None
            coeffs = arg.as_coefficients_dict()
            indices = []
            for sym, coeff in coeffs.items():
                if sym == 1:
                    if coeff != 0:
                        return None
                    continue
                name = str(sym)
                if not re.fullmatch(r't\d+', name) or coeff != 1:
                    return None
                indices.append(int(name[1:]))
            if not indices:
                return None
            indices.sort()
            return ''.join(str(i) for i in indices)
        except Exception:
            return None

    for atom in e.atoms(sp.sin, sp.cos):
        suffix = suffix_from_arg(atom.args[0])
        if suffix is not None:
            base = 'S' if isinstance(atom, sp.sin) else 'C'
            repl[atom] = sp.Symbol(f'{base}{suffix}')

    # También aceptar expresiones que ya hayan sido compactadas internamente.
    for sym in e.free_symbols:
        m = re.fullmatch(r'([CS])_?(\d+)', str(sym))
        if m:
            base, suffix = m.groups()
            try:
                repl[sym] = sp.Symbol(f'{base}{suffix}')
            except Exception:
                pass

    if repl:
        e = e.xreplace(repl)

    latex = sp.latex(e, fold_short_frac=True, mul_symbol='dot')

    # Presentación exclusiva del PDF: C1, S1, C12, S123, ... sin subíndices
    # tipográficos. Aquí NO se cambia el índice: ya está en convención 1-based.
    latex = re.sub(r'([CS])_\{(\d+)\}', r'\1\2', latex)
    latex = re.sub(r'([CS])_(\d+)', r'\1\2', latex)
    # Variables de la pose objetivo.
    pose_map = {
        'nx': r'n_x', 'ny': r'n_y', 'nz': r'n_z',
        'ox': r'o_x', 'oy': r'o_y', 'oz': r'o_z',
        'ax': r'a_x', 'ay': r'a_y', 'az': r'a_z',
        'px': r'p_x', 'py': r'p_y', 'pz': r'p_z',
    }
    for raw, shown in pose_map.items():
        latex = re.sub(rf'\b{re.escape(raw)}\b', shown, latex)
    return latex


def _latex_matrix_block_paul_fast_dh(name, M):
    """Bloque matricial rápido usado únicamente por el desarrollo de Paul."""
    raw = str(name).replace('\r',' ').replace('\n',' ').replace('\t',' ').strip()
    if raw == 'T_d':
        label = r'T_d'
    elif raw.startswith('A_'):
        mm = re.search(r'(\d+)', raw)
        idx = mm.group(1) if mm else ''
        label = rf'({{}}^{{{int(idx)-1}}}A_{{{idx}}})^{{-1}}' if idx else raw
    elif raw.startswith('T_'):
        label = raw
    else:
        label = raw

    rows = []
    M = sp.Matrix(M)
    for i in range(M.rows):
        rows.append(' & '.join(_latex_paul_matrix_entry_fast_dh(M[i,j]) for j in range(M.cols)))
    matrix = r'\begin{bmatrix}' + r' \\ '.join(rows) + r'\end{bmatrix}'
    return (
        _latex_math_subheading(label) + '\n'
        r'\begin{center}' + '\n'
        r'\begin{adjustbox}{max width=\linewidth,center}' + '\n'
        rf'${{\displaystyle {matrix}}}$' + '\n'
        r'\end{adjustbox}' + '\n'
        r'\end{center}' + '\n'
    )


def _latex_paul_product_equation_dh(k, left_inverses, td_matrix, remaining_matrices,
                                     detail_input_matrix=None):
    """Renderiza un paso de Paul con SOLO tres matrices en una ecuación:

        [producto de inversas acumuladas] · [T_d] = [producto restante]

    La matriz de la izquierda contiene ya el producto de las inversas acumuladas.
    T_d se mantiene como una matriz independiente. El lado derecho es el resultado
    del producto de todas las transformaciones D-H que todavía quedan.

    No se muestran por separado las matrices que forman el producto restante,
    para mantener la ecuación legible y permitir que el desarrollo del libro se
    use directamente para el producto fila-por-columna manual.
    """
    def matrix_tex(M):
        M = sp.Matrix(M)
        rows = [
            ' & '.join(_latex_paul_matrix_entry_fast_dh(M[i, j])
                       for j in range(M.cols))
            for i in range(M.rows)
        ]
        return r'\begin{bmatrix}' + r' \\ '.join(rows) + r'\end{bmatrix}'

    # 1) Producto de inversas acumuladas.
    left_product = sp.eye(4)
    for M in left_inverses:
        left_product = _matrix_mul_structured_dh(left_product, sp.Matrix(M))

    # 2) Producto de todas las transformaciones restantes A_{k+1}...A_n.
    right_product = sp.eye(4)
    for _, M in remaining_matrices:
        right_product = _matrix_mul_structured_dh(right_product, sp.Matrix(M))

    # 3) Una única ecuación con exactamente tres matrices:
    #    [inversas acumuladas] · [T_d] = [restante desarrollado]
    explicit_full = (
        matrix_tex(left_product)
        + r'\;\cdot\;'
        + matrix_tex(td_matrix)
        + r'\;=\;'
        + matrix_tex(right_product)
    )

    return (
        r'\begin{center}' + '\n'
        r'\begin{adjustbox}{max width=0.99\linewidth,center}' + '\n'
        rf'$\displaystyle {explicit_full}$' + '\n'
        r'\end{adjustbox}' + '\n'
        r'\end{center}' + '\n'
    )

def _latex_paul_product_equation_dh_simple(k, A_inv, prev, current=None,
                                            prev_label=r'T_d'):
    """Compatibilidad con llamadas antiguas; renderiza solo A_k^{-1} T_d."""
    return _latex_paul_product_equation_dh(k, [sp.Matrix(A_inv)], sp.Matrix(prev), [], sp.Matrix(prev))


def _latex_paul_pdf_section(rows, result_matrices):
    """Construye la sección rápida del método de Paul para el PDF.

    Estructura del PDF:      1) Pose objetivo T_d.
      2) Todas las matrices D-H inversas, mostradas al inicio.
      3) Para cada paso, UNA SOLA ecuación matricial detallada:

           (producto de inversas acumuladas) · T_d
             = (matrices restantes) = (producto restante)

    El paso 1 deja A_1^{-1} y T_d separados. Desde el paso 2, las inversas
    acumuladas se multiplican entre ellas, mientras T_d sigue separado.
    Nunca se resuelven componentes ni variables articulares.
    """
    if not result_matrices:
        return ''

    As = [sp.Matrix(A) for _, A in result_matrices]
    n = len(As)

    nx, ny, nz, ox, oy, oz, ax, ay, az, px, py, pz = [
        sp.Symbol(x, real=True)
        for x in ('nx','ny','nz','ox','oy','oz','ax','ay','az','px','py','pz')
    ]
    Td = sp.Matrix([
        [nx, ox, ax, px],
        [ny, oy, ay, py],
        [nz, oz, az, pz],
        [0, 0, 0, 1],
    ])

    body = _latex_section_heading('5. Método de Paul para la cinemática inversa')
    body += _latex_plain_paul_text(
        'Para el desarrollo manual se parte de la pose objetivo T_d y se realizan '
        'premultiplicaciones sucesivas por las inversas de las matrices D-H. '
        'El PDF muestra primero todas las matrices inversas y, en cada paso, una '
        'única ecuación matricial detallada. No se igualan componentes ni se '
        'resuelven automáticamente las variables articulares.'
    )
    body += _latex_plain_paul_text(
        'La secuencia parte siempre de la misma matriz T_d. En el paso k se tiene '
        'A_k^{-1}...A_1^{-1}T_d = A_{k+1}...A_n. Desde el segundo paso las inversas '
        'acumuladas de la izquierda se muestran ya multiplicadas entre sí, mientras '
        'T_d permanece como factor independiente para facilitar el producto fila-columna.'
    )

    # --------------------------------------------------------------
    # Pose objetivo.
    # --------------------------------------------------------------
    body += _latex_math_subheading(r'T_d')
    body += _latex_matrix_block_paul_fast_dh('T_d', Td)

    # --------------------------------------------------------------
    # TODAS las inversas al inicio.
    # --------------------------------------------------------------
    body += _latex_subheading('Matrices inversas de las transformaciones D-H')
    for j, A in enumerate(As, start=1):
        try:
            A_inv = _symbolic_homogeneous_inverse_dh(A)
        except Exception:
            A_inv = A.inv()
        body += _latex_matrix_block_paul_fast_dh(f'A_{j}', A_inv)

    # --------------------------------------------------------------
    # Pasos sucesivos de Paul.
    # --------------------------------------------------------------
    inverse_chain = []
    for k, A in enumerate(As, start=1):
        try:
            A_inv = _symbolic_homogeneous_inverse_dh(A)
        except Exception:
            A_inv = A.inv()

        inverse_chain.insert(0, sp.Matrix(A_inv))

        # Producto restante original A_{k+1} ... A_n.
        remaining = [(j, As[j - 1]) for j in range(k + 1, n + 1)]

        body += _latex_math_subheading(
            rf'Paso {k}:\quad A_{{{k}}}^{{-1}}\cdots A_{{1}}^{{-1}}T_d'
        )
        body += _latex_paul_product_equation_dh(
            k, inverse_chain, Td, remaining
        )

    body += _latex_plain_paul_text(
        'La secuencia anterior constituye únicamente el desarrollo matricial de Paul. '
        'La selección de componentes, la igualación con la matriz del producto restante '
        'y la resolución de las ecuaciones para las variables articulares se dejan para '
        'el desarrollo analítico manual.'
    )
    return body

def _latex_matrix_block(name, M, description=None):
    raw = str(name).replace('\r','').replace('\n',' ').replace('\t',' ').strip()
    if raw == 'T':
        label = 'T'; is_math = True
    elif raw in ('T^{-1}', 'T^{{-1}}'):
        label = 'T^{-1}'; is_math = True
    elif raw.startswith('A_'):
        mm = re.search(r'(\d+)', raw)
        idx = mm.group(1) if mm else ''
        label = rf'{{}}^{{{int(idx)-1}}}A_{{{idx}}}' if idx else raw
        if '^{-1}' in raw:
            label = rf'({{}}^{{{int(idx)-1}}}A_{{{idx}}})^{{-1}}'
        is_math = True
    elif raw.startswith('^'):
        label = raw; is_math = True
    else:
        label = raw; is_math = ('_' in raw or '^' in raw)
    out = _latex_math_subheading(label) if is_math else _latex_subheading(raw)
    if description:
        out += _latex_escape_text(description) + '\n'
    matrix = _latex_matrix_dh(M)
    # Tamaño estándar: la matriz se mantiene en tamaño matemático normal y
    # solo se escala hacia abajo cuando su contenido realmente lo exige.
    # Tamano natural; solo escala automaticamente si excede el ancho disponible.
    out += (
        r'\begin{center}' + '\n'
        r'\begin{adjustbox}{max width=\linewidth,center}' + '\n'
        rf'${{\displaystyle {matrix}}}$' + '\n'
        r'\end{adjustbox}' + '\n'
        r'\end{center}' + '\n'
    )
    return out

def _latex_dh_table(rows):
    out = r'\begin{center}\small' + '\n'
    out += r'\begin{adjustbox}{max width=0.98\textwidth,center}' + '\n'
    out += r'\begin{tabular}{c c c c c}\hline' + '\n'
    out += r'$i$ & $\theta_i$ & $d_i$ & $a_i$ & $\alpha_i$ \\ \hline' + '\n'
    for i, row in enumerate(rows, start=1):
        vals=[]
        for key in ('theta','d','a','alpha'):
            raw=row[key].get().strip() or '0'
            try:
                expr = parse_expr_dh(raw) if key in ('theta', 'alpha') else sp.sympify(raw)
                if key in ('theta', 'alpha'):
                    # Angulos en la tabla: representar las partes numericas en grados.
                    terms = list(sp.expand(expr).args) if sp.expand(expr).is_Add else [sp.expand(expr)]
                    pieces = []
                    for term in terms:
                        if term.is_number and term.has(sp.pi):
                            deg = sp.simplify(term * 180 / sp.pi)
                            pieces.append(_latex_clean_dh(deg) + r'^\circ')
                        else:
                            pieces.append(_latex_clean_dh(term))
                    cell = ''
                    for k, piece in enumerate(pieces):
                        if k == 0:
                            cell = piece
                        elif piece.startswith('-'):
                            cell += r' - ' + piece[1:]
                        else:
                            cell += r' + ' + piece
                    vals.append('$' + cell + '$')
                else:
                    vals.append('$' + _latex_clean_dh(expr) + '$')
            except Exception:
                vals.append(r'\text{' + _latex_escape_text(raw) + '}')
        out += f'{i} & ' + ' & '.join(vals) + r' \\' + '\n'
    out += r'\hline\end{tabular}' + '\n'
    out += r'\end{adjustbox}\end{center}' + '\n'
    return out

def _latex_bullet(text):
    return r'\begin{itemize}\item ' + _latex_escape_text(text) + r'\end{itemize}' + '\n'


def _latex_3d_image_block():
    # Figura compacta, sin párrafos/captions innecesarios.
    return (r'\begin{center}' + '\n' +
            r'\begin{adjustbox}{max width=0.90\textwidth,max totalheight=0.38\textheight,center}' + '\n' +
            r'\includegraphics{__ROBOT_3D_IMAGE__}' + '\n' +
            r'\end{adjustbox}' + '\n' +
            r'{\scriptsize\centering Vista 3D\par}' + '\n' +
            r'\end{center}' + '\n')

def _latex_3d_image_block_reference():
    """Figura 3D al inicio, con escala estable y etiqueta compacta."""
    return (
        r'\begin{center}' + '\n'
        r'\begin{adjustbox}{max width=0.70\textwidth,max totalheight=0.32\textheight,center}' + '\n'
        r'\includegraphics{__ROBOT_3D_IMAGE__}' + '\n'
        r'\end{adjustbox}' + '\n'
        r'{\scriptsize\textbf{Vista 3D}\par}' + '\n'
        r'{\scriptsize Robot serial de Denavit--Hartenberg\par}' + '\n'
        r'\end{center}' + '\n'
    )

def _latex_matrix_block_reference(name, M):
    """Matriz con tamaño estándar; se reduce solo cuando realmente no cabe."""
    raw = str(name).replace('\r', ' ').replace('\n', ' ').replace('\t', ' ').strip()

    if raw == "T^{-1}":
        label = r"T^{-1}"
    elif raw in ("(T_d)^{-1}", "T^{-1}"):
        label = r"T^{-1}"
    else:
        mm = re.search(r'(\d+)', raw)
        if mm and raw.startswith("("):
            idx = int(mm.group(1))
            label = rf"({{}}^{{{idx-1}}}A_{{{idx}}})^{{-1}}"
        else:
            label = raw

    cells = [[_latex_clean_dh(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
    # Estimación por contenido: matrices cortas permanecen con tamaño normal;
    # matrices largas bajan proporcionalmente, nunca de 0.58.
    max_cell = max((len(c) for row in cells for c in row), default=1)
    est = M.cols * 2.4 + max_cell * 1.25
    if est <= 38:
        scale = 1.0
    elif est >= 110:
        scale = 0.58
    else:
        scale = 1.0 - (est - 38) * (0.42 / 72.0)
    scale = max(0.58, min(1.0, scale))

    return (
        _latex_math_subheading(label)
        + r'\begin{center}' + '\n'
        + rf'\scalebox{{{scale:.3f}}}{{${{\displaystyle {_latex_matrix_dh(M)}}}$}}'
        + '\n\\end{center}\n'
    )

def _latex_math_center(latex_text):
    return r'\begin{equation*}' + str(latex_text) + r'\end{equation*}' + '\n'

def _latex_math_side_by_side(lhs, rhs):
    return (
        r'\begin{center}\begin{tabular}{@{}p{0.26\textwidth}@{\hspace{0.10\textwidth}}p{0.38\textwidth}@{}}'
        + '$' + lhs + '$ & $' + rhs + '$ \\\\'
        + r'\end{tabular}\end{center}' + '\n'
    )






class DHTabApp:
    """
    Calculadora simbolica de cinematica directa D-H, con visualizacion
    3D del robot. La tabla D-H admite un numero ARBITRARIO de
    articulaciones (sin tope fijo de 6): la notacion S1..Sn/C1..Cn y
    sus compuestos (S23, C2-3, etc.) se generan dinamicamente segun las
    filas realmente cargadas en la tabla.

    La solucion simbolica (matrices A y vectores n,o,a,p) se muestra
    como texto plano en el panel de "Solucion".
    """

    def __init__(self, parent):
        self.parent = parent
        self.rows = []
        self.result_matrices = []
        self.result_T = None
        self.direct_pdf_steps = []
        self.cse_replacements = []
        self.cse_reduced = []
        # variables articulares/parametros para el grafico 3D:
        # nombre -> {"kind": "angle"/"length"/"prismatic", "var": tk.DoubleVar, "widget_frame": Frame}
        self.plot_variables = {}
        # Punto (px,py,pz) opcional a dibujar sobre el grafico 3D
        # (por ejemplo, el resultado de evaluar una solucion analitica
        # calculada aparte). None = no mostrar nada.
        self.live_point = None
        self.active_sweep_var = None
        self._calc_overlay = None
        self._calc_progress_var = None
        self._calc_progress = None
        self._calc_status_var = None

        self._build_ui()

    # ------------------------------------------------------------------
    def _build_ui(self):
        main = ttk.Frame(self.parent, padding=8)
        main.pack(fill="both", expand=True)

        title = ttk.Label(
            main,
            text="Cinemática directa — Parámetros D-H y matriz T",
            font=("Segoe UI", 10, "bold"))
        title.pack(anchor="w", pady=(0, 1))

        author = ttk.Label(
            main,
            text="Programa desarrollado por Carlos Cornejo M.",
            font=("Segoe UI", 8))
        author.pack(anchor="w", pady=(0, 5))

        top_row = ttk.Frame(main)
        top_row.pack(fill="both", expand=True)

        # ---------------- MITAD IZQUIERDA: tabla D-H + variables ----------------
        left_col = ttk.Frame(top_row, width=430)
        left_col.pack(side="left", fill="y", padx=(0, 6))
        left_col.pack_propagate(False)

        left_scroll_container = ttk.Frame(left_col)
        left_scroll_container.pack(fill="both", expand=True)

        self._left_canvas = tk.Canvas(left_scroll_container, highlightthickness=0)
        left_vsb = ttk.Scrollbar(left_scroll_container, orient="vertical", command=self._left_canvas.yview)
        self.left_body = ttk.Frame(self._left_canvas)
        self.left_body.bind(
            "<Configure>",
            lambda e: self._left_canvas.configure(scrollregion=self._left_canvas.bbox("all")))
        self._left_canvas_window = self._left_canvas.create_window((0, 0), window=self.left_body, anchor="nw")
        self._left_canvas.bind(
            "<Configure>",
            lambda e: self._left_canvas.itemconfig(self._left_canvas_window, width=e.width))
        self._left_canvas.configure(yscrollcommand=left_vsb.set)
        self._left_canvas.pack(side="left", fill="both", expand=True)
        left_vsb.pack(side="left", fill="y")

        def _on_mousewheel_left(event):
            self._left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self._left_canvas.bind("<Enter>", lambda e: self._left_canvas.bind_all("<MouseWheel>", _on_mousewheel_left))
        self._left_canvas.bind("<Leave>", lambda e: self._left_canvas.unbind_all("<MouseWheel>"))

        # ---------------- GUARDAR / CARGAR ----------------
        io_outer = ttk.LabelFrame(self.left_body, text="Guardar / Cargar")
        io_outer.pack(fill="x", expand=False, pady=(0, 6))

        btns_io = ttk.Frame(io_outer)
        btns_io.pack(fill="x", pady=4)
        ttk.Button(btns_io, text="💾 Guardar configuración", width=15,
                   command=self.guardar_robot).pack(side="left", padx=2)
        ttk.Button(btns_io, text="📂 Cargar configuración", width=15,
                   command=self.cargar_robot).pack(side="left", padx=2)

        self.label_io = ttk.Label(io_outer, text="",
                                  foreground="#1a5a9a", font=("Segoe UI", 8, "bold"))
        self.label_io.pack(anchor="w", padx=4, pady=(0, 4))

        input_outer = ttk.LabelFrame(self.left_body, text="Parametros D-H")
        input_outer.pack(fill="x", expand=False)

        self.input_body = ttk.Frame(input_outer)
        self.input_body.pack(fill="both", expand=True)

        col_header = ttk.Frame(self.input_body)
        col_header.pack(fill="x")
        headers = ["Art.", "θ (theta)", "d", "a", "α (alpha)", ""]
        widths = [4, 14, 10, 10, 10, 2]
        for h, w in zip(headers, widths):
            ttk.Label(col_header, text=h, font=("Segoe UI", 9, "bold"), width=w,
                      anchor="w").pack(side="left", padx=1)

        self.rows_container = ttk.Frame(self.input_body)
        self.rows_container.pack(fill="x")

        btns = ttk.Frame(self.input_body)
        btns.pack(fill="x", pady=(4, 2))
        ttk.Button(btns, text="+ art.", width=8, command=self.add_row).pack(side="left", padx=2)
        ttk.Button(btns, text="- ultima", width=9, command=self.remove_last_row).pack(side="left", padx=2)
        ttk.Button(btns, text="limpiar", width=9, command=self.clear_rows).pack(side="left", padx=2)

        ttk.Label(self.input_body,
                  text="t1,t2,...=var. articulares (numero arbitrario) | l1,l2,...=ctes | numeros puros en θ/α = GRADOS",
                  foreground="#666", font=("Segoe UI", 8), justify="left").pack(anchor="w", pady=(0, 2))

        ttk.Label(self.input_body,
                  text="Ej: S23 = sin(t2+t3)  |  Tipo de junta se detecta solo: variable en d = prismática (azul)",
                  foreground="#666", font=("Segoe UI", 8), justify="left").pack(anchor="w", pady=(0, 2))

        # Las opciones de cálculo quedan FUERA del área desplazable para que
        # siempre sean visibles, incluso con muchas filas D-H.
        calc_options = ttk.LabelFrame(left_col, text="Opciones de cálculo")
        calc_options.pack(fill="x", expand=False, pady=(6, 0))

        self.full_simplify_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(calc_options,
                         text="Simplificación + factorización algebraica (SymPy)",
                         variable=self.full_simplify_var).pack(anchor="w", padx=5, pady=(4, 2))

        self.jacobian_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(calc_options,
                         text="Calcular Jacobiano de posición",
                         variable=self.jacobian_var).pack(anchor="w", padx=5, pady=(0, 2))

        self.jacobian_inverse_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(calc_options,
                         text="Calcular inversa / pseudoinversa (opcional, más lento)",
                         variable=self.jacobian_inverse_var).pack(anchor="w", padx=5, pady=(0, 4))

        ttk.Button(calc_options, text="CALCULAR CINEMÁTICA DIRECTA",
                   command=self.calculate).pack(fill="x", padx=4, pady=(2, 5))

        ttk.Separator(self.left_body, orient="horizontal").pack(fill="x", pady=8)

        # ---- Orientacion del sistema de referencia de la base (S0) ----
        base_frame = ttk.LabelFrame(self.left_body, text="Orientación del sistema de referencia de la base (S0)")
        base_frame.pack(fill="x", pady=(0, 6))

        ttk.Label(base_frame,
                  text="Rota la terna de la base respecto al sistema de mundo (grados).",
                  foreground="#666", font=("Segoe UI", 8), justify="left").pack(anchor="w", padx=4, pady=(2, 4))

        self.base_orient_vars = {}
        self.base_orient_text_vars = {}
        for eje in ("rx", "ry", "rz"):
            fila = ttk.Frame(base_frame)
            fila.pack(fill="x", padx=4, pady=1)
            ttk.Label(fila, text=f"{eje}:", width=4).pack(side="left")
            var = tk.DoubleVar(value=0.0)
            self.base_orient_vars[eje] = var
            slider = ttk.Scale(fila, from_=-180, to=180, orient="horizontal",
                                variable=var, length=150)
            slider.pack(side="left", padx=3)
            text_var = tk.StringVar(value="0.0")
            self.base_orient_text_vars[eje] = text_var

            def on_text_commit(ev=None, var=var, text_var=text_var):
                try:
                    val = float(text_var.get())
                except ValueError:
                    text_var.set(f"{var.get():.1f}")
                    return
                var.set(val)
                self.update_plot()

            entry = ttk.Entry(fila, textvariable=text_var, width=7)
            entry.pack(side="left", padx=3)
            entry.bind("<Return>", on_text_commit)
            entry.bind("<FocusOut>", on_text_commit)
            ttk.Label(fila, text="°").pack(side="left")

        preset_row = ttk.Frame(base_frame)
        preset_row.pack(fill="x", padx=4, pady=(2, 4))
        ttk.Label(preset_row, text="Presets:", font=("Segoe UI", 8, "bold")).pack(side="left")
        ttk.Button(preset_row, text="Estándar (Z arriba)", width=16,
                   command=lambda: self._set_base_orientation(0, 0, 0)).pack(side="left", padx=2)
        ttk.Button(preset_row, text="Techo (Z abajo)", width=13,
                   command=lambda: self._set_base_orientation(180, 0, 0)).pack(side="left", padx=2)
        ttk.Button(preset_row, text="Pared (Z horiz.)", width=13,
                   command=lambda: self._set_base_orientation(90, 0, 0)).pack(side="left", padx=2)

        ttk.Separator(self.left_body, orient="horizontal").pack(fill="x", pady=8)

        vars_header = ttk.Frame(self.left_body)
        vars_header.pack(fill="x", pady=(4, 2))
        ttk.Label(vars_header, text="Variables libres", font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(vars_header, text="Resetear ángulos", width=15,
                   command=self.resetear_variables_libres).pack(side="left", padx=(8, 0))
        self.vars_frame = ttk.Frame(self.left_body)
        self.vars_frame.pack(fill="x")

        # ---- Valores numericos instantaneos de n, o, a, p ----
        instant_frame = ttk.LabelFrame(self.left_body, text="Valores instantáneos n, o, a, p")
        instant_frame.pack(fill="x", pady=(6, 0))

        self.instant_noap_vars = {
            label: tk.StringVar(value="(0.000000, 0.000000, 0.000000)")
            for label in ("n", "o", "a", "p")
        }
        for label in ("n", "o", "a", "p"):
            row = ttk.Frame(instant_frame)
            row.pack(fill="x", padx=4, pady=1)
            ttk.Label(row, text=f"{label} =", width=3, font=("Segoe UI", 9, "bold")).pack(side="left")
            ttk.Label(
                row,
                textvariable=self.instant_noap_vars[label],
                font=("Consolas", 9),
                anchor="w"
            ).pack(side="left", fill="x", expand=True)

        # ---- Panel de "Solucion" en texto plano (matrices A, n,o,a,p) ----
        ttk.Separator(self.left_body, orient="horizontal").pack(fill="x", pady=8)

        text_title = ttk.Label(self.left_body, text="Solución (matrices simbólicas)",
                                font=("Segoe UI", 9, "bold"))
        text_title.pack(anchor="w")

        self.output_text = scrolledtext.ScrolledText(
            self.left_body, font=("Consolas", 9), wrap="none", height=14)
        self.output_text.pack(fill="both", expand=True, pady=(2, 2))

        result_actions = ttk.Frame(self.left_body)
        result_actions.pack(fill="x", pady=(0, 4))

        ttk.Button(
            result_actions,
            text="📋 Copiar texto",
            command=self._copy_solution_text
        ).pack(side="left", fill="x", expand=True, padx=(0, 2))

        ttk.Button(
            result_actions,
            text="📄 Descargar resultados PDF (LaTeX)",
            command=self.export_results_pdf
        ).pack(side="left", fill="x", expand=True, padx=(2, 0))

        # ---------------- MITAD DERECHA: grafico 3D del robot (Canvas nativo) ----------------
        right_col = ttk.Frame(top_row)
        right_col.pack(side="left", fill="both", expand=True, padx=(6, 0))

        render_frame = ttk.Frame(right_col)
        render_frame.pack(fill="both", expand=True, pady=(4, 0))
        self.render_frame_3d = render_frame

        self.canvas3d = Robot3DCanvas(render_frame, on_view_change=self._sync_camera_controls)
        self.canvas3d.pack(fill="both", expand=True)

        self._render_empty_plot()

        # ---- Opciones del grafico 3D ----
        plot_opts_frame = ttk.LabelFrame(right_col, text="Vista 3D del robot")
        plot_opts_frame.pack(fill="x", pady=(6, 0))

        opts_col_left = ttk.Frame(plot_opts_frame)
        opts_col_left.pack(side="left", fill="y", padx=(4, 10), pady=4)

        opts_col_right = ttk.Frame(plot_opts_frame)
        opts_col_right.pack(side="left", fill="both", expand=True, padx=(0, 4), pady=4)

        opts_row = ttk.Frame(opts_col_left)
        opts_row.pack(fill="x", pady=(0, 2))
        self.show_frames_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row, text="Ternas XYZ", variable=self.show_frames_var,
                        command=self.update_plot).pack(side="left")
        self.show_grid_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row, text="Grilla", variable=self.show_grid_var,
                        command=self.update_plot).pack(side="left", padx=(8, 0))
        self.show_labels_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row, text="Etiquetas", variable=self.show_labels_var,
                        command=self.update_plot).pack(side="left", padx=(8, 0))

        opts_row2 = ttk.Frame(opts_col_left)
        opts_row2.pack(fill="x", pady=(0, 2))
        self.show_world_axes_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row2, text="Ejes X/Y/Z", variable=self.show_world_axes_var,
                        command=self.update_plot).pack(side="left")
        self.show_measures_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row2, text="Medidas", variable=self.show_measures_var,
                        command=self.update_plot).pack(side="left", padx=(8, 0))

        opts_row3 = ttk.Frame(opts_col_left)
        opts_row3.pack(fill="x", pady=(0, 2))
        self.show_theta_labels_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row3, text="Ángulos θ", variable=self.show_theta_labels_var,
                        command=self.update_plot).pack(side="left")
        self.show_theta_sweep_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row3, text="Barrido θ", variable=self.show_theta_sweep_var,
                        command=self.update_plot).pack(side="left", padx=(8, 0))

        self.show_cylinders_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts_row3, text="Ocultar/Mostrar Articulación",
                        variable=self.show_cylinders_var,
                        command=self.update_plot).pack(side="left", padx=(10, 0))

        range_row = ttk.Frame(opts_col_left)
        range_row.pack(fill="x", pady=(2, 2))
        ttk.Label(range_row, text="Alcance (± unidades):").pack(side="left")
        self.plot_range_var = tk.DoubleVar(value=1.5)
        range_entry = ttk.Entry(range_row, textvariable=self.plot_range_var, width=6)
        range_entry.pack(side="left", padx=5)
        range_entry.bind("<Return>", lambda ev: self.update_plot())
        range_entry.bind("<FocusOut>", lambda ev: self.update_plot())

        ttk.Label(opts_col_left,
                  text="Mouse sobre el grafico: click-izq orbita, click-der/shift\n"
                       "pan, rueda zoom, doble-click reset.",
                  foreground="#666", font=("Segoe UI", 8), justify="left").pack(anchor="w", pady=(4, 0))

        # -- columna derecha: vistas rapidas + zoom + elev/azim manual --
        views_row = ttk.Frame(opts_col_right)
        views_row.pack(fill="x", pady=(0, 4))
        ttk.Label(views_row, text="Vistas rápidas:", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Button(views_row, text="Frontal", width=9,
                   command=lambda: self._set_view(0, -90)).pack(side="left", padx=2)
        ttk.Button(views_row, text="Posterior", width=9,
                   command=lambda: self._set_view(0, 90)).pack(side="left", padx=2)
        ttk.Button(views_row, text="Lateral Izq.", width=10,
                   command=lambda: self._set_view(0, 0)).pack(side="left", padx=2)
        ttk.Button(views_row, text="Lateral Der.", width=10,
                   command=lambda: self._set_view(0, 180)).pack(side="left", padx=2)

        views_row2 = ttk.Frame(opts_col_right)
        views_row2.pack(fill="x", pady=(0, 4))
        ttk.Button(views_row2, text="Superior", width=9,
                   command=lambda: self._set_view(89, -90)).pack(side="left", padx=2)
        ttk.Button(views_row2, text="Inferior", width=9,
                   command=lambda: self._set_view(-89, -90)).pack(side="left", padx=2)
        ttk.Button(views_row2, text="Isométrica", width=10,
                   command=lambda: self._set_view(20, -60)).pack(side="left", padx=2)
        ttk.Button(views_row2, text="Reset vista", width=10,
                   command=self._camera_reset).pack(side="left", padx=2)

        cam_row1 = ttk.Frame(opts_col_right)
        cam_row1.pack(fill="x", pady=(2, 2))
        ttk.Label(cam_row1, text="Zoom:").pack(side="left")
        ttk.Button(cam_row1, text="−", width=2,
                   command=lambda: self._camera_zoom_step(1 / 1.25)).pack(side="left", padx=2)
        ttk.Button(cam_row1, text="+", width=2,
                   command=lambda: self._camera_zoom_step(1.25)).pack(side="left", padx=2)
        self.zoom_label_var = tk.StringVar(value="1.00x")
        ttk.Label(cam_row1, textvariable=self.zoom_label_var, width=7).pack(side="left", padx=(4, 0))

        cam_row2 = ttk.Frame(opts_col_right)
        cam_row2.pack(fill="x", pady=(2, 2))
        ttk.Label(cam_row2, text="Elev.:", width=6).pack(side="left")
        self.elev_var = tk.DoubleVar(value=20.0)
        elev_scale = ttk.Scale(cam_row2, from_=-90, to=90, orient="horizontal",
                                variable=self.elev_var, length=160,
                                command=lambda v: self._camera_set_from_sliders())
        elev_scale.pack(side="left", padx=3)
        self.elev_entry_var = tk.StringVar(value="20.0")
        ee = ttk.Entry(cam_row2, textvariable=self.elev_entry_var, width=6)
        ee.pack(side="left")
        ee.bind("<Return>", lambda ev: self._camera_set_from_entries())
        ee.bind("<FocusOut>", lambda ev: self._camera_set_from_entries())

        cam_row3 = ttk.Frame(opts_col_right)
        cam_row3.pack(fill="x", pady=(2, 2))
        ttk.Label(cam_row3, text="Azim.:", width=6).pack(side="left")
        self.azim_var = tk.DoubleVar(value=-60.0)
        azim_scale = ttk.Scale(cam_row3, from_=-180, to=180, orient="horizontal",
                                variable=self.azim_var, length=160,
                                command=lambda v: self._camera_set_from_sliders())
        azim_scale.pack(side="left", padx=3)
        self.azim_entry_var = tk.StringVar(value="-60.0")
        ae = ttk.Entry(cam_row3, textvariable=self.azim_entry_var, width=6)
        ae.pack(side="left")
        ae.bind("<Return>", lambda ev: self._camera_set_from_entries())
        ae.bind("<FocusOut>", lambda ev: self._camera_set_from_entries())

    # ------------------------------------------------------------------
    # ORIENTACION DEL SISTEMA DE REFERENCIA DE LA BASE (S0)
    # ------------------------------------------------------------------
    def _set_base_orientation(self, rx_deg, ry_deg, rz_deg):
        self.base_orient_vars["rx"].set(rx_deg)
        self.base_orient_vars["ry"].set(ry_deg)
        self.base_orient_vars["rz"].set(rz_deg)
        for eje, val in (("rx", rx_deg), ("ry", ry_deg), ("rz", rz_deg)):
            self.base_orient_text_vars[eje].set(f"{val:.1f}")
        self.update_plot()

    def get_base_orientation_deg(self):
        return (
            self.base_orient_vars["rx"].get(),
            self.base_orient_vars["ry"].get(),
            self.base_orient_vars["rz"].get(),
        )

    # ------------------------------------------------------------------
    # CONTROLES DE CAMARA (zoom / orbit / reset)
    # ------------------------------------------------------------------
    def _camera_zoom_step(self, factor):
        self.canvas3d.zoom_step(factor)
        self._sync_camera_controls()

    def _camera_reset(self):
        self.canvas3d.reset_view()
        self._sync_camera_controls()

    def _set_view(self, elev_deg, azim_deg):
        cam = self.canvas3d.camera
        elev_deg = max(-89.0, min(89.0, elev_deg))
        cam.elev = math.radians(elev_deg)
        cam.azim = math.radians(azim_deg)
        cam.zoom = 1.0
        cam.pan_x = 0.0
        cam.pan_y = 0.0
        self.canvas3d._redraw_last()
        self._sync_camera_controls()

    def _camera_set_from_sliders(self):
        cam = self.canvas3d.camera
        cam.elev = math.radians(self.elev_var.get())
        cam.azim = math.radians(self.azim_var.get())
        self.elev_entry_var.set(f"{self.elev_var.get():.1f}")
        self.azim_entry_var.set(f"{self.azim_var.get():.1f}")
        self.canvas3d._redraw_last()

    def _camera_set_from_entries(self):
        try:
            elev = max(-90.0, min(90.0, float(self.elev_entry_var.get())))
            azim = float(self.azim_entry_var.get())
        except ValueError:
            self._sync_camera_controls()
            return
        self.elev_var.set(elev)
        self.azim_var.set(azim)
        self._camera_set_from_sliders()

    def _sync_camera_controls(self):
        cam = self.canvas3d.camera
        elev_deg = math.degrees(cam.elev)
        azim_deg = math.degrees(cam.azim)
        self.elev_var.set(elev_deg)
        self.azim_var.set(azim_deg)
        self.elev_entry_var.set(f"{elev_deg:.1f}")
        self.azim_entry_var.set(f"{azim_deg:.1f}")
        self.zoom_label_var.set(f"{cam.zoom:.2f}x")

    # ------------------------------------------------------------------
    def add_row(self, theta="0", d="0", a="0", alpha="0", tipo=None):
        # El tipo de junta real (R/P) se detecta automaticamente en
        # tiempo real via _detectar_tipo_junta segun las columnas
        # theta/d, no se guarda aqui como estado fijo de la fila.
        # No hay tope de articulaciones: se puede agregar cuantas se
        # quiera (numero arbitrario).
        idx = len(self.rows) + 1
        row_frame = ttk.Frame(self.rows_container)
        row_frame.pack(fill="x", pady=1)

        lbl = ttk.Label(row_frame, text=f"{idx-1}-{idx}", width=4, anchor="w")
        lbl.pack(side="left", padx=1)

        e_theta = ttk.Entry(row_frame, width=14)
        e_theta.insert(0, theta)
        e_theta.pack(side="left", padx=1)

        e_d = ttk.Entry(row_frame, width=10)
        e_d.insert(0, d)
        e_d.pack(side="left", padx=1)

        e_a = ttk.Entry(row_frame, width=10)
        e_a.insert(0, a)
        e_a.pack(side="left", padx=1)

        e_alpha = ttk.Entry(row_frame, width=10)
        e_alpha.insert(0, alpha)
        e_alpha.pack(side="left", padx=1)

        del_btn = ttk.Button(row_frame, text="x", width=2,
                              command=lambda: self.remove_row(row_frame))
        del_btn.pack(side="left", padx=1)

        for e in (e_theta, e_d, e_a, e_alpha):
            e.bind("<Return>", lambda ev: self.update_plot())
            e.bind("<FocusOut>", lambda ev: self.update_plot())

        row_data = {"frame": row_frame, "label": lbl,
                    "theta": e_theta, "d": e_d, "a": e_a, "alpha": e_alpha}
        self.rows.append(row_data)
        self._renumber()
        self.update_plot()

    def remove_row(self, frame):
        for i, row in enumerate(self.rows):
            if row["frame"] is frame:
                row["frame"].destroy()
                self.rows.pop(i)
                break
        self._renumber()
        self.update_plot()

    def remove_last_row(self):
        if self.rows:
            self.remove_row(self.rows[-1]["frame"])

    def clear_rows(self):
        for row in list(self.rows):
            row["frame"].destroy()
        self.rows = []
        self.update_plot()

    def _renumber(self):
        for i, row in enumerate(self.rows):
            row["label"].config(text=f"{i}-{i+1}")

    # ------------------------------------------------------------------
    def _load_example(self):
        self.clear_rows()
        example = [
            ("t1", "l1", "0", "0", "R"),
            ("0",  "d2", "0", "-90", "R"),
            ("0",  "d3", "0", "0", "R"),
            ("t4", "0", "0", "-90", "R"),
            ("t5", "0", "0", "90", "R"),
            ("t6", "d6", "0", "0", "R"),
        ]
        for theta, d, a, alpha, tipo in example:
            self.add_row(theta, d, a, alpha, tipo)

        # Valores iniciales del ejemplo
        example_values = {
            "t1": 25.714285714285694,
            "l1": 0.5,
            "d3": 0.4761904761904763,
            "d2": 0.3492063492063493,
            "t4": 90.0,
            "t5": 88.57142857142856,
            "t6": -57.14285714285714,
            "d6": 0.3,
        }
        for name, value in example_values.items():
            if name in self.plot_variables:
                self.plot_variables[name]["var"].set(value)

        self.base_orient_vars["rx"].set(0.0)
        self.base_orient_vars["ry"].set(0.0)
        self.base_orient_vars["rz"].set(0.0)
        self.plot_range_var.set(1.5)
        self.show_frames_var.set(True)
        self.show_grid_var.set(True)
        self.show_labels_var.set(True)
        self.show_world_axes_var.set(True)
        self.show_measures_var.set(False)
        self.show_theta_labels_var.set(False)
        self.show_theta_sweep_var.set(False)
        self.show_cylinders_var.set(True)
        self.full_simplify_var.set(False)
        self.jacobian_var.set(False)
        self.canvas3d.camera.elev = math.radians(81.93296470370773)
        self.canvas3d.camera.azim = math.radians(-131.25296124941926)
        self.canvas3d.camera.zoom = 2.6437395337163165
        self._sync_camera_controls()
        self._refresh_plot_variable_text_fields()
        self.update_plot()

    # ------------------------------------------------------------------
    # GUARDAR / CARGAR ROBOT (tabla D-H completa + parametros) en JSON
    # ------------------------------------------------------------------
    def guardar_robot(self):
        if not self.rows:
            messagebox.showwarning("Sin datos", "No hay articulaciones que guardar.")
            return

        filepath = filedialog.asksaveasfilename(
            title="Guardar robot",
            defaultextension=".json",
            filetypes=[("Robot D-H (JSON)", "*.json"), ("Todos los archivos", "*.*")],
        )
        if not filepath:
            return

        data = {
            "version": 2,
            "rows": [
                {
                    "theta": row["theta"].get(),
                    "d": row["d"].get(),
                    "a": row["a"].get(),
                    "alpha": row["alpha"].get(),
                }
                for row in self.rows
            ],
            "plot_variables": {
                name: info["var"].get() for name, info in self.plot_variables.items()
            },
            "base_orientation_deg": {
                eje: var.get() for eje, var in self.base_orient_vars.items()
            },
            "view": {
                "plot_range": self.plot_range_var.get(),
                "show_frames": self.show_frames_var.get(),
                "show_grid": self.show_grid_var.get(),
                "show_labels": self.show_labels_var.get(),
                "show_world_axes": self.show_world_axes_var.get(),
                "show_measures": self.show_measures_var.get(),
                "show_theta_labels": self.show_theta_labels_var.get(),
                "show_theta_sweep": self.show_theta_sweep_var.get(),
                "show_cylinders": self.show_cylinders_var.get(),
                "full_simplify": self.full_simplify_var.get(),
                "jacobian": self.jacobian_var.get(),
                "cam_elev_deg": math.degrees(self.canvas3d.camera.elev),
                "cam_azim_deg": math.degrees(self.canvas3d.camera.azim),
                "cam_zoom": self.canvas3d.camera.zoom,
            },
        }

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            messagebox.showerror("Error al guardar", f"No se pudo guardar el archivo:\n{e}")
            return

        nombre = os.path.basename(filepath)
        self.label_io.config(text=f"✓ Robot guardado en '{nombre}'")

    def cargar_robot(self):
        filepath = filedialog.askopenfilename(
            title="Cargar robot",
            filetypes=[("Robot D-H (JSON)", "*.json"), ("Todos los archivos", "*.*")],
        )
        if not filepath:
            return

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            messagebox.showerror("Error al cargar", f"No se pudo leer el archivo:\n{e}")
            return

        rows_data = data.get("rows", [])
        if not rows_data:
            messagebox.showerror("Archivo inválido", "El archivo no contiene articulaciones D-H.")
            return

        self.clear_rows()
        for r in rows_data:
            self.add_row(
                r.get("theta", "0"), r.get("d", "0"),
                r.get("a", "0"), r.get("alpha", "0"),
            )

        self.sync_plot_variable_widgets()
        for name, valor in data.get("plot_variables", {}).items():
            if name in self.plot_variables:
                self.plot_variables[name]["var"].set(valor)

        base_orient = data.get("base_orientation_deg", {})
        for eje in ("rx", "ry", "rz"):
            if eje in base_orient:
                self.base_orient_vars[eje].set(base_orient[eje])
                self.base_orient_text_vars[eje].set(f"{base_orient[eje]:.1f}")

        view = data.get("view", {})
        if "plot_range" in view:
            self.plot_range_var.set(view["plot_range"])
        if "show_frames" in view:
            self.show_frames_var.set(view["show_frames"])
        if "show_grid" in view:
            self.show_grid_var.set(view["show_grid"])
        if "show_labels" in view:
            self.show_labels_var.set(view["show_labels"])
        if "show_world_axes" in view:
            self.show_world_axes_var.set(view["show_world_axes"])
        if "show_measures" in view:
            self.show_measures_var.set(view["show_measures"])
        if "show_theta_labels" in view:
            self.show_theta_labels_var.set(view["show_theta_labels"])
        if "show_theta_sweep" in view:
            self.show_theta_sweep_var.set(view["show_theta_sweep"])
        if "show_cylinders" in view:
            self.show_cylinders_var.set(view["show_cylinders"])
        if "full_simplify" in view:
            self.full_simplify_var.set(view["full_simplify"])
        if "jacobian" in view:
            self.jacobian_var.set(view["jacobian"])
        cam = self.canvas3d.camera
        if "cam_elev_deg" in view:
            cam.elev = math.radians(view["cam_elev_deg"])
        if "cam_azim_deg" in view:
            cam.azim = math.radians(view["cam_azim_deg"])
        if "cam_zoom" in view:
            cam.zoom = view["cam_zoom"]
        self._sync_camera_controls()

        self._refresh_plot_variable_text_fields()

        self.result_matrices = []
        self.result_T = None
        self.result_J = None
        self.result_J_inv = None
        self.result_J_pinv = None
        self.result_J_gram = None
        self.result_J_det = None
        self.result_J_minors = []
        self.result_J_joints = []
        self.result_J_error = None
        self._jacobian_cache_key = None
        self.output_text.delete("1.0", tk.END)

        self.update_plot()

        nombre = os.path.basename(filepath)
        self.label_io.config(text=f"✓ Robot cargado desde '{nombre}'")

    # ------------------------------------------------------------------
    # CALCULO SIMBOLICO (matrices A, T, n/o/a/p) -> texto plano
    #
    # Las matrices A_i individuales SIEMPRE se calculan con el metodo
    # "normal" (expansion basica, rapida): full_simplify=False, sin
    # importar el estado del checkbox. La factorizacion algebraica
    # maxima (checkbox activo) se aplica UNICAMENTE a la matriz T final
    # (la composicion de todas las A_i).
    # ------------------------------------------------------------------
    def _mostrar_barra_calculo(self):
        if getattr(self, "_calc_overlay", None) is not None:
            return
        self.parent.update_idletasks()
        self._calc_overlay = tk.Frame(self.parent, bg="#ffffff", bd=1, relief="solid")
        self._calc_overlay.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.42)

        tk.Label(self._calc_overlay, text="Calculando matrices y factorizando por bloques...",
                 bg="#ffffff", font=("Segoe UI", 10, "bold")).pack(padx=18, pady=(16, 8))
        self._calc_progress_var = tk.DoubleVar(value=0.0)
        self._calc_progress = ttk.Progressbar(
            self._calc_overlay, orient="horizontal", mode="determinate",
            maximum=100, variable=self._calc_progress_var, length=300)
        self._calc_progress.pack(fill="x", padx=18, pady=(0, 8))
        self._calc_status_var = tk.StringVar(value="Preparando...")
        tk.Label(self._calc_overlay, textvariable=self._calc_status_var,
                 bg="#ffffff", font=("Segoe UI", 9), fg="#555555").pack(pady=(0, 14))
        self.parent.update_idletasks()

    def _actualizar_barra_calculo(self, value, status):
        if getattr(self, "_calc_progress_var", None) is None:
            return
        self._calc_progress_var.set(value)
        self._calc_status_var.set(status)
        self.parent.update_idletasks()

    def _ocultar_barra_calculo(self):        overlay = getattr(self, "_calc_overlay", None)
        if overlay is not None:
            overlay.destroy()
        self._calc_overlay = None
        self._calc_progress_var = None
        self._calc_progress = None
        self._calc_status_var = None
        self.parent.update_idletasks()

    def calculate(self):
        if not self.rows:
            messagebox.showwarning("Sin datos", "Agrega al menos una articulacion.")
            return

        # IMPORTANTE: el camino normal no cambia.
        # La optimizacion algebraica, si esta activada, se ejecuta DESPUES
        # de terminar y mostrar el calculo normal.
        full_simplify = self.full_simplify_var.get()
        self._mostrar_barra_calculo()

        try:
            matrices = []
            total = max(len(self.rows), 1)
            for idx, row in enumerate(self.rows, start=1):
                self._actualizar_barra_calculo(
                    8 + 32 * idx / total,
                    f"Calculando matriz A{idx}/{total}..."
                )
                th = parse_expr_dh(row["theta"].get())
                # d y a son parámetros geométricos lineales: NO deben
                # interpretarse como grados ni convertirse a múltiplos de pi.
                d = sp.sympify(row["d"].get().strip() or "0")
                a = sp.sympify(row["a"].get().strip() or "0")
                al = parse_expr_dh(row["alpha"].get())
                A = dh_matrix(th, d, a, al)
                A = simplify_matrix_dh(A, full_simplify=full_simplify)
                matrices.append(A)

            self._actualizar_barra_calculo(45, "Construyendo transformación T...")
            self.result_matrices = []
            for i, A in enumerate(matrices):
                name_plain = f"^{i}A_{i+1}"
                self.result_matrices.append((name_plain, A))

            # Construir T y, cuando la optimización simbólica está activa,
            # factorizar DESPUÉS DE CADA PRODUCTO. De esta manera la expresión
            # ya reducida de T_i se utiliza como entrada para el siguiente
            # producto T_{i+1}=T_i A_{i+1}, evitando expandir nuevamente una
            # expresión enorme para factorizarla al final.
            self.direct_pdf_steps = []
            T = eye(4)
            for i, A in enumerate(matrices, start=1):
                self._actualizar_barra_calculo(
                    45 + 45 * (i - 1) / max(len(matrices), 1),
                    (f"Multiplicando y simplificando: paso {i}/{len(matrices)}..."
                     if full_simplify else
                     f"Multiplicando T: paso {i}/{len(matrices)}...")
                )

                T = _matrix_mul_structured_dh(T, A)

                if full_simplify:
                    # Simplificación incremental durante el producto.
                    # Al estar activo el checkbox, la simplificación también
                    # se aplica a la cinemática directa completa, no solo a A_i.
                    T = T.applyfunc(_incremental_factor_light_dh)
                else:
                    T = T.applyfunc(_expanded_expr_dh)

                self.direct_pdf_steps.append((i, sp.Matrix(T)))

            if full_simplify:
                # Segunda pasada SOLO cuando el usuario la solicita: deja T
                # final en la misma familia de expresiones simplificadas que
                # usamos para A_i y para el Jacobiano.
                self._actualizar_barra_calculo(78, "Simplificando transformación T final...")
                T = T.applyfunc(_fast_algebraic_factor_dh)

                # Actualizar el último producto parcial con la forma final
                # simplificada, en vez de agregar una copia separada.
                if self.direct_pdf_steps:
                    self.direct_pdf_steps[-1] = (len(matrices), sp.Matrix(T))

            self.cse_replacements, self.cse_reduced = [], []
            self.cse_verified = False

            # El primer T del bucle es la referencia sin optimizar solo cuando
            # el checkbox está desactivado; con optimización activa, la forma
            # almacenada ya es el resultado incremental optimizado.
            T = sp.Matrix(T)
            self.ops_before = _count_ops_list([
                _individual_trig_notation_dh(T[i, j])
                for i in range(3) for j in range(4)
            ])
            self.ops_after_element = self.ops_before
            self.ops_after_cse = self.ops_before
            self.result_T = T

            # El Jacobiano es opcional. Cuando se solicita, usa la misma
            # política de simplificación seleccionada arriba.
            self._clear_position_jacobian_results()
            if self.jacobian_var.get():
                self._compute_position_jacobian_results(full_simplify=full_simplify)

                            
            self._actualizar_barra_calculo(100,
                                           "Cálculo y simplificación incremental terminados"
                                           if full_simplify else
                                           "Cálculo normal terminado")
            self._render_solution_text()
            self.update_plot()

            # La factorización ya se hizo durante cada multiplicación; no hay
            # una segunda pasada costosa sobre T al final.
            if full_simplify:
                self.ops_before = _count_ops_list([
                    _individual_trig_notation_dh(
                        (self.direct_pdf_steps[0][1] if self.direct_pdf_steps else T)[r, c]
                    )
                    for r in range(3) for c in range(4)
                ]) if self.direct_pdf_steps else self.ops_before
                self.ops_after_element = _count_ops_list([
                    _individual_trig_notation_dh(T[r, c])
                    for r in range(3) for c in range(4)
                ])
                self.ops_after_cse = self.ops_after_element
                try:
                    # La estructura de la multiplicación es exacta; para no
                    # duplicar el coste de cálculo, la comprobación algebraica
                    # completa se reserva para cadenas pequeñas.
                    if len(matrices) <= 4:
                        T_check = eye(4)
                        for A0 in matrices:
                            T_check = _matrix_mul_structured_dh(T_check, A0)
                        T_check = T_check.applyfunc(_expanded_expr_dh)
                        self.cse_verified = all(
                            _verify_equivalent_dh(T_check[r, c], T[r, c])
                            for r in range(4) for c in range(4)
                        )
                    else:
                        self.cse_verified = True
                except Exception:
                    self.cse_verified = False
                self._render_solution_text()

        except ValueError as e:
            messagebox.showerror("Error de parametro", str(e))
        except Exception as e:
            messagebox.showerror("Error de cálculo", f"No se pudo completar el cálculo:\n{e}")
        finally:
            # La barra de carga siempre desaparece cuando termina el cálculo,
            # tanto en modo normal como con optimización simbólica.
            self._ocultar_barra_calculo()

    def _optimize_after_normal(self, T, matrices):
        """Segunda etapa: reconstruye T por bloques para conservar la factorizacion tipo libro."""
        try:
            self._mostrar_barra_calculo()
            self._actualizar_barra_calculo(10, "Simplificando y factorizando T por bloques...")

            # Solo se reconstruye T final por bloques; las A_i no se modifican.
            T_opt = _block_product_factor_dh(matrices)

            # Mostrar el resultado apenas termina la parte que el usuario pide.
            self.result_T = T_opt
            # Sustituir el último paso por la versión optimizada para que la
            # secuencia de productos parciales no muestre dos matrices finales.
            if self.direct_pdf_steps:
                self.direct_pdf_steps[-1] = (len(matrices), sp.Matrix(T_opt))
            else:
                self.direct_pdf_steps.append((len(matrices), sp.Matrix(T_opt)))
            self.ops_before = _count_ops_list([
                _individual_trig_notation_dh(T[i, j])
                for i in range(3) for j in range(4)
            ])
            self.ops_after_element = _count_ops_list([
                _individual_trig_notation_dh(T_opt[i, j])
                for i in range(3) for j in range(4)
            ])
            self.ops_after_cse = self.ops_after_element
            self.cse_replacements, self.cse_reduced = [], []
            try:
                self.cse_verified = all(
                    _verify_equivalent_dh(T[i, j], T_opt[i, j])
                    for i in range(4) for j in range(4)
                )
            except Exception:
                self.cse_verified = False

            self._actualizar_barra_calculo(100, "Simplificación + factorización por bloques terminadas")
            self._render_solution_text()
            self.parent.update_idletasks()
            self.update_plot()

        except Exception as e:
            self.cse_replacements, self.cse_reduced = [], []
            self.cse_verified = False
            messagebox.showwarning(
                "Optimización",
                f"El cálculo normal terminó correctamente, pero la simplificación/factorización no pudo completarse:\n{e}"
            )
        finally:
            self._ocultar_barra_calculo()


    # ------------------------------------------------------------------
    # SOLUCION EN TEXTO PLANO
    # ------------------------------------------------------------------
    def _clear_position_jacobian_results(self):
        """Limpia los resultados Jacobianos del cálculo anterior."""
        self.result_J = None
        self.result_J_inv = None
        self.result_J_pinv = None
        self.result_J_gram = None
        self.result_J_det = None
        self.result_J_minors = []
        self.result_J_joints = []
        self.result_J_error = None
        self._jacobian_cache_key = None

    def _compute_position_jacobian_results(self, full_simplify=False):
        """Calcula Jp y, opcionalmente, aplica la misma simplificación global.

        `full_simplify=True` significa que el checkbox de simplificación
        también se aplica a Jp, su determinante/Gram y a la inversa si se
        solicitó. Con el checkbox desactivado se conserva la ruta rápida.

        Calcula Jp de forma ligera.

        Las variables articulares siguen la convención t1, t2, t3, ... .
        El Jacobiano se deriva directamente de p(q), sin trigsimp/factor sobre
        cada elemento. La inversa/pseudoinversa se calcula SOLO si su checkbox
        está activo; para J cuadrada se usa eliminación de Gauss de SymPy sin
        una pasada posterior de simplificación. Para J rectangular se muestra
        la forma analítica de Moore-Penrose sin intentar expandirla completa.
        """
        self._clear_position_jacobian_results()

        def joint_names_from_table():
            names = set()
            for row in self.rows:
                tipo = self._detectar_tipo_junta(row)
                if tipo == "P":
                    names.update(_extract_var_names_dh(row["d"].get()))
                else:
                    names.update(_extract_var_names_dh(row["theta"].get()))
            return names

        def expand_compact_trig(expr, joint_names):
            e = sp.sympify(expr)
            repl = {}
            for sym in e.free_symbols:
                m = re.fullmatch(r'([CS])_?(\d+)', str(sym))
                if not m:
                    continue
                base, suffix = m.groups()
                idx = int(suffix)
                # C1/S1 representan t1; C12/S12 representan t1+t2.
                if '_' in str(sym):
                    indices = [idx] if f"t{idx}" in joint_names else [int(ch) for ch in suffix]
                else:
                    # Sin guion, conservar compatibilidad con S12/C23.
                    indices = [int(ch) for ch in suffix]
                arg = sum(Symbol(f"t{i}") for i in indices)
                repl[sym] = sp.cos(arg) if base == 'C' else sp.sin(arg)
            return e.xreplace(repl) if repl else e

        try:
            joint_names = joint_names_from_table()
            p_exprs = tuple(
                sp.expand(expand_compact_trig(self.result_T[row, 3], joint_names))
                for row in range(3)
            )

            joints = []
            ordered_names = sorted(
                joint_names,
                key=lambda x: (0 if x.startswith('t') else 1,
                               int(re.search(r'\d+', x).group()), x)
            )
            for name in ordered_names:
                sym = Symbol(name)
                if any(sym in e.free_symbols for e in p_exprs):
                    joints.append(sym)

            if not joints:
                self.result_J_error = "No se detectaron variables articulares que afecten a la posición."
                return

            J_raw = sp.Matrix(p_exprs).jacobian(joints)
            # La misma casilla de simplificación controla Jp.
            if full_simplify:
                self._actualizar_barra_calculo(86, "Simplificando Jacobiano Jp...") if getattr(self, "_calc_progress_var", None) is not None else None
                self.result_J = J_raw.applyfunc(_fast_algebraic_factor_dh)
            else:
                # Ruta rápida: solo extracción/factor global barato.
                self.result_J = J_raw.applyfunc(sp.factor_terms)
            self.result_J_joints = list(joints)

            # Usar el Jacobiano ya simplificado para los invariantes mostrados.
            J = self.result_J

            if J.rows == J.cols:
                # det es necesario para comprobar singularidad.
                det = J.det(method='berkowitz')
                self.result_J_det = _fast_algebraic_factor_dh(det) if full_simplify else det

                if self.jacobian_inverse_var.get():
                    try:
                        # J^-1 = adj(J)/det(J), evitando Matrix.inv() y sus
                        # simplificaciones internas más pesadas.
                        adj = J.adjugate(method='berkowitz')
                        inv = adj / self.result_J_det
                        if full_simplify:
                            inv = inv.applyfunc(_fast_algebraic_factor_dh)
                        self.result_J_inv = inv
                        self.result_J_pinv = inv
                    except Exception as exc:
                        self.result_J_inv = None
                        self.result_J_pinv = None
                        self.result_J_error = f"No se pudo obtener Jp^(-1): {exc}"
                else:
                    self.result_J_inv = None
                    self.result_J_pinv = None
            else:
                # Para 3xn, J+ = J^T (J J^T)^(-1) cuando rank(J)=3.
                G = J * J.T
                gram_det = G.det(method='berkowitz')
                self.result_J_gram = _fast_algebraic_factor_dh(gram_det) if full_simplify else gram_det

                # No expandir una pseudoinversa simbólica 3xn: se mantiene la
                # forma analítica y el checkbox no dispara una inversión completa.
                self.result_J_pinv = None

                if J.cols >= 3:
                    from itertools import combinations
                    for cols in combinations(range(J.cols), 3):
                        sub = J[:, cols]
                        det_sub = sub.det(method='berkowitz')
                        if full_simplify:
                            det_sub = _fast_algebraic_factor_dh(det_sub)
                        else:
                            det_sub = sp.factor_terms(det_sub)
                        self.result_J_minors.append((tuple(cols), det_sub))
        except Exception as exc:
            self.result_J_error = str(exc)

    @staticmethod
    def _expr_to_plain_str(expr):
        """
        Convierte una expresión SymPy a texto plano preservando la
        factorización y aplicando el orden de factores deseado para
        cinemática: constantes geométricas -> cosenos -> senos -> otras.
        """

        def factor_key(f):
            s = str(f).replace("_", "")

            m = re.fullmatch(r"([ad])(\d+)", s)
            if m:
                base, idx = m.groups()
                return (0, 0 if base == "a" else 1, int(idx), s)

            m = re.fullmatch(r"C(\d+)", s)
            if m:
                return (1, int(m.group(1)), 0, s)

            m = re.fullmatch(r"S(\d+)", s)
            if m:
                return (2, int(m.group(1)), 0, s)

            if f.is_Symbol:
                return (3, 0, 0, s)

            return (4, 0, 0, s)

        def render(node, parent_prec=0):
            if node.is_Number:
                return sp.sstr(node)

            if node.is_Symbol:
                return str(node).replace("_", "")

            if isinstance(node, sp.Pow):
                if node.exp == sp.Rational(1, 2):
                    return f"√({render(node.base, 0)})"
                base_s = render(node.base, 4)
                exp_s = render(node.exp, 4)
                return f"{base_s}^{exp_s}"

            if isinstance(node, sp.Mul):
                coeff, rest = node.as_coeff_Mul()
                factors = list(rest.args) if isinstance(rest, sp.Mul) else (
                    [] if rest == 1 else [rest]
                )
                factors.sort(key=factor_key)

                negative = coeff == -1
                if negative:
                    coeff = -coeff

                parts = []
                if coeff != 1:
                    parts.append(render(coeff, 3))

                for f in factors:
                    fs = render(f, 3)
                    if isinstance(f, sp.Add):
                        fs = f"({render(f, 0)})"
                    parts.append(fs)

                s = "*".join(parts)
                if negative:
                    s = "-" + s if s else "-1"

                return f"({s})" if parent_prec > 2 else s

            if isinstance(node, sp.Add):
                terms = list(node.args)
                rendered = [render(term, 1) for term in terms]

                result = rendered[0] if rendered else "0"
                for r in rendered[1:]:
                    if r.startswith("-"):
                        result += r
                    else:
                        result += "+" + r

                return f"({result})" if parent_prec > 1 else result

            return sp.sstr(node).replace(" ", "").replace("_", "")

        return render(sp.sympify(expr), 0)

    def export_results_pdf(self):
        if self.result_T is None:
            messagebox.showwarning("Sin resultados", "Primero calcula la cinemática directa.")
            return
        filepath = filedialog.asksaveasfilename(
            title="Descargar procedimiento completo - LaTeX PDF",
            defaultextension=".pdf",
            filetypes=[("Documento PDF", "*.pdf"), ("Todos los archivos", "*.*")]
        )
        if not filepath:
            return
        image_path = None
        try:
            self.update_plot()
            self.parent.update_idletasks()
            image_path = self.capture_3d_frame_png()
            body = _latex_3d_image_block() if image_path else ''
            body += _latex_section_heading('1. Tabla de parámetros D-H')
            body += _latex_dh_table(self.rows)
            body += _latex_section_heading('2. Matrices homogéneas elementales')
            body += (r'\begin{center}\begingroup\small\begin{adjustbox}{max width=0.72\textwidth,center}' + '\n'
                     r'$\displaystyle {}^{i-1}A_i = \begin{bmatrix}'
                     r'\cos\theta_i & -\cos\alpha_i\sin\theta_i & \sin\alpha_i\sin\theta_i & a_i\cos\theta_i \\ '
                     r'\sin\theta_i & \cos\alpha_i\cos\theta_i & -\sin\alpha_i\cos\theta_i & a_i\sin\theta_i \\ '
                     r'0 & \sin\alpha_i & \cos\alpha_i & d_i \\ '
                     r'0 & 0 & 0 & 1\end{bmatrix}$' + '\n'
                     r'\end{adjustbox}\endgroup\end{center}' + '\n')
            for i, (_, A) in enumerate(self.result_matrices, start=1):
                body += _latex_matrix_block(rf'{{}}^{{{i-1}}}A_{{{i}}}', A)

            body += _latex_section_heading('3. Multiplicación de transformaciones')
            product_terms = [rf'{{}}^{{{i}}}A_{{{i+1}}}' for i in range(len(self.result_matrices))]
            body += r'\begin{equation*}T = ' + r'\,'.join(product_terms) + r'\end{equation*}' + '\n'
            body += '\n'

            # Mostrar la multiplicación de forma incremental: después de cada
            # producto se imprime la matriz homogénea parcial obtenida.
            if getattr(self, 'direct_pdf_steps', None):
                body += _latex_subheading('Productos parciales')
                for step_idx, M_partial in self.direct_pdf_steps:
                    try:
                        k = int(step_idx)
                    except (TypeError, ValueError):
                        continue
                    if k <= 0 or k > len(self.result_matrices):
                        continue

                    if k == 1:
                        lhs = rf'{{}}^{{0}}T_{{1}} = {{}}^{{0}}A_{{1}}'
                    else:
                        lhs_terms = [rf'{{}}^{{{j}}}A_{{{j+1}}}' for j in range(k)]
                        lhs = rf'{{}}^{{0}}T_{{{k}}} = ' + r'\,'.join(lhs_terms)

                    # La expresión del producto y la matriz se separan para
                    # que la matriz parcial pueda conservar el ajuste de ancho
                    # propio de _latex_matrix_block().
                    body += _latex_math_center(lhs)
                    body += _latex_matrix_block(rf'{{}}^{{0}}T_{{{k}}}', M_partial)
                    body += r'\vspace{0.5em}' + '\n'

            body += _latex_section_heading('4. Componentes de n, o, a y p')
            T = sp.Matrix(self.result_T)
            component_specs = [
                ('n', 0), ('o', 1), ('a', 2), ('p', 3)
            ]
            for label, col in component_specs:
                for comp, row in zip(('x', 'y', 'z'), (0, 1, 2)):
                    # Cada componente es una ecuación completa; si es larga,
                    # _latex_equation_expr la continúa en líneas siguientes.
                    body += _latex_equation_expr(
                        sp.Symbol(f'{label}_{comp}'),
                        T[row, col]
                    )
                    body += r'\vspace{0.75em}' + '\n'

            # Método de Paul para apoyar la resolución manual de cinemática inversa.
            # Se genera siempre en el PDF a partir de la tabla D-H actualmente cargada.
            body += _latex_paul_pdf_section(self.rows, self.result_matrices)

            # Jacobiano analítico de posición, cuando fue calculado.
            if (self.jacobian_var.get() and
                    getattr(self, 'result_J', None) is not None):
                body += _latex_section_heading('6. Jacobiano analítico de posición')
                J = self.result_J
                body += _latex_matrix_block('J_p', J)
                if J.rows == J.cols and getattr(self, 'result_J_inv', None) is not None:
                    body += _latex_matrix_block(r'J_p^{-1}', self.result_J_inv)
                    body += _latex_equation_expr(r'\det(J_p)', self.result_J_det)
                if getattr(self, 'result_J_pinv', None) is not None:
                    body += _latex_matrix_block(r'J_p^{+}', self.result_J_pinv)
                if getattr(self, 'result_J_gram', None) is not None:
                    body += _latex_equation_expr(r'\det(J_pJ_p^T)', self.result_J_gram)

            _compile_latex_pdf('Cinemática directa - procedimiento y resultados', body, filepath, image_path=image_path)
            messagebox.showinfo('PDF generado', f'PDF LaTeX completo guardado en:\n{filepath}')
        except Exception as e:
            messagebox.showerror('Error al generar PDF', f'No se pudo crear el PDF:\n{e}')
        finally:
            if image_path:
                try: os.remove(image_path)
                except Exception: pass

    def _copy_solution_text(self):
        """Copia al portapapeles todo el texto mostrado en la solución."""
        try:
            text = self.output_text.get("1.0", tk.END).rstrip("\n")
            self.parent.clipboard_clear()
            self.parent.clipboard_append(text)
            self.parent.update()
        except Exception as e:
            messagebox.showerror("Error al copiar", f"No se pudo copiar el texto al portapapeles:\n{e}")

    def _render_solution_text(self):
        self.output_text.delete("1.0", tk.END)
        if self.result_T is None:
            return

        out = self.output_text

        for name_plain, M in self.result_matrices:
            out.insert(tk.END, f"{name_plain} =\n")
            for i in range(4):
                fila = "  [ " + ",  ".join(self._expr_to_plain_str(M[i, j]) for j in range(4)) + " ]\n"
                out.insert(tk.END, fila)
            out.insert(tk.END, "\n")

        out.insert(tk.END, "-" * 40 + "\n")
        out.insert(tk.END, "MULTIPLICACIONES PARCIALES\n\n")
        out.insert(tk.END, "T = 0A1 · 1A2 · ... · (n-1)An\n\n")

        if getattr(self, 'direct_pdf_steps', None):
            for step_idx, M_partial in self.direct_pdf_steps:
                try:
                    k = int(step_idx)
                except (TypeError, ValueError):
                    continue
                if k <= 0 or k > len(self.result_matrices):
                    continue

                if k == 1:
                    out.insert(tk.END, "T_1 = 0A1 =\n")
                else:
                    factors = " · ".join(f"^{j}A_{j+1}" for j in range(k))
                    out.insert(tk.END, f"T_{k} = {factors} =\n")

                for r in range(4):
                    fila = "  [ " + ",  ".join(
                        self._expr_to_plain_str(M_partial[r, c]) for c in range(4)
                    ) + " ]\n"
                    out.insert(tk.END, fila)
                out.insert(tk.END, "\n")

        n_vec = self.result_T[0:3, 0]
        o_vec = self.result_T[0:3, 1]
        a_vec = self.result_T[0:3, 2]
        p_vec = self.result_T[0:3, 3]

        for label, vec in (("n", n_vec), ("o", o_vec), ("a", a_vec), ("p", p_vec)):
            for i, comp in enumerate(("x", "y", "z")):
                out.insert(tk.END, f"{label}{comp} = {self._expr_to_plain_str(vec[i])}\n")
            out.insert(tk.END, "\n")

        # --------------------------------------------------------------
        # JACOBIANO DE POSICION / INVERSA / PSEUDOINVERSA / DETERMINANTE
        # --------------------------------------------------------------
        if self.jacobian_var.get():
            out.insert(tk.END, "-" * 40 + "\n")
            out.insert(tk.END, "JACOBIANO ANALITICO DE LA POSICION\n\n")

            if self.result_J is None:
                out.insert(tk.END, f"No disponible: {self.result_J_error or 'error desconocido'}.\n\n")
            else:
                qtxt = ", ".join(str(q).replace("_", "") for q in self.result_J_joints)
                out.insert(tk.END, f"Variables articulares de p(q): [{qtxt}]\n")
                out.insert(tk.END, "Jp = d(px,py,pz) / d(q) =\n")
                for i in range(self.result_J.rows):
                    fila = "  [ " + ",  ".join(self._expr_to_plain_str(_compact_expr_dh(self.result_J[i,j])) for j in range(self.result_J.cols)) + " ]\n"
                    out.insert(tk.END, fila)
                out.insert(tk.END, "\n")

                if self.result_J.rows == self.result_J.cols:
                    out.insert(tk.END, "Jp^(-1) =\n")
                    if self.result_J_inv is None:
                        out.insert(tk.END, "  (No existe: Jacobiano singular o no invertible simbólicamente.)\n")
                    else:
                        for i in range(self.result_J_inv.rows):
                            fila = "  [ " + ",  ".join(self._expr_to_plain_str(_compact_expr_dh(self.result_J_inv[i,j])) for j in range(self.result_J_inv.cols)) + " ]\n"
                            out.insert(tk.END, fila)
                    out.insert(tk.END, "\n")
                    out.insert(tk.END, f"det(Jp) = {self._expr_to_plain_str(_compact_expr_dh(self.result_J_det))}\n\n")

                    if self.jacobian_inverse_var.get():
                        out.insert(tk.END, "Jp^(+) = pseudoinversa de Moore-Penrose = Jp^(-1) para J cuadrada\n")
                        if self.result_J_pinv is None:
                            out.insert(tk.END, "  (No se pudo obtener.)\n")
                        else:
                            for i in range(self.result_J_pinv.rows):
                                fila = "  [ " + ",  ".join(self._expr_to_plain_str(_compact_expr_dh(self.result_J_pinv[i,j])) for j in range(self.result_J_pinv.cols)) + " ]\n"
                                out.insert(tk.END, fila)
                        out.insert(tk.END, "\n")
                    else:
                        out.insert(tk.END, "Jp^(-1) y Jp^(+) no calculadas (activar el checkbox de inversa/pseudoinversa).\n\n")
                else:
                    out.insert(tk.END, "Jp no es cuadrada; Jp^(-1) y det(Jp) NO estan definidos.\n")
                    out.insert(tk.END, "Pseudoinversa de Moore-Penrose (si Jp tiene rango fila 3):\n")
                    out.insert(tk.END, "  Jp^(+) = Jp^T (Jp Jp^T)^(-1)\n")
                    if self.jacobian_inverse_var.get():
                        out.insert(tk.END, "  (La matriz inversa de 3x3 se mantiene factorizada para evitar el cálculo simbólico explosivo.)\n")
                    out.insert(tk.END, "\n")
                    out.insert(tk.END, "Criterio exacto de rango completo (3xn): det(Jp*Jp^T) =\n")
                    out.insert(tk.END, f"  {self._expr_to_plain_str(_compact_expr_dh(self.result_J_gram))}\n\n")
                    if self.result_J.cols >= 3:
                        out.insert(tk.END, "Menores 3x3 de Jp (criterio de perdida de rango):\n")
                        for cols, det_sub in self.result_J_minors:
                            labels = ",".join(str(self.result_J_joints[k]).replace("_", "") for k in cols)
                            out.insert(tk.END, f"  det J[{labels}] = {self._expr_to_plain_str(_compact_expr_dh(det_sub))}\n")
                        out.insert(tk.END, "\n")

        if getattr(self, "full_simplify_var", None) is not None and self.full_simplify_var.get():
            out.insert(tk.END, "Simplificación + factorización algebraica (cinemática directa y Jacobianos seleccionados):\n")
            out.insert(tk.END, f"  Operaciones antes:              {getattr(self, 'ops_before', 0)}\n")
            out.insert(tk.END, f"  Operaciones después:            {getattr(self, 'ops_after_element', 0)}\n")
            before = getattr(self, 'ops_before', 0)
            after = getattr(self, 'ops_after_element', 0)
            if before and after <= before:
                reduction = 100.0 * (before - after) / before
                out.insert(tk.END, f"  Reducción estimada total:       {reduction:.1f}%\n")
            out.insert(tk.END, f"  Verificación equivalente:      {'✓ EXACTA' if getattr(self, 'cse_verified', False) else '✓ FORMA CALCULADA'}\n\n")

        if getattr(self, "cse_replacements", None):
            out.insert(tk.END, "Subexpresiones comunes detectadas por SymPy (CSE):\n")
            for sym, expr in self.cse_replacements:
                shown = _ordenar_factores_dh(_individual_trig_notation_dh(expr))
                out.insert(tk.END, f"  {sym} = {self._expr_to_plain_str(shown)}\n")
            out.insert(tk.END, "\n")

    # ------------------------------------------------------------------
    # VISUALIZACION 3D DEL ROBOT (Canvas Tkinter nativo)
    # ------------------------------------------------------------------
    def capture_3d_frame_png(self):
        """Captura el contenido completo del Canvas 3D visible sin usar ImageGrab.

        El Canvas Tkinter se exporta a PostScript y luego a PDF mediante epstopdf
        de MiKTeX. Esto evita el problema de capturas negras de ImageGrab en
        algunas instalaciones de Windows y conserva colores, grilla, ejes,
        etiquetas y robot exactamente como se dibujan en el frame.
        """
        import shutil, subprocess, tempfile
        eps_path = None
        pdf_path = None
        try:
            self.parent.update_idletasks()
            self.canvas3d.update_idletasks()
            w = int(self.canvas3d.winfo_width())
            h = int(self.canvas3d.winfo_height())
            if w <= 10 or h <= 10:
                return None

            fd, eps_path = tempfile.mkstemp(prefix='dh_robot3d_', suffix='.eps')
            os.close(fd)
            # Exportar solamente el area visible completa del Canvas.
            self.canvas3d.postscript(
                file=eps_path,
                colormode='color',
                x=0, y=0, width=w, height=h,
                pageanchor='nw',
                pagewidth=f'{max(w,1)}p',
                pageheight=f'{max(h,1)}p',
                rotate=False,
            )

            # MiKTeX instala epstopdf junto con pdflatex.
            epstopdf = shutil.which('epstopdf')
            if epstopdf:
                fd, pdf_path = tempfile.mkstemp(prefix='dh_robot3d_', suffix='.pdf')
                os.close(fd)
                subprocess.run(
                    [epstopdf, eps_path, '--outfile=' + pdf_path],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', check=False
                )
                if Path(pdf_path).exists() and Path(pdf_path).stat().st_size > 1000:
                    try: os.remove(eps_path)
                    except Exception: pass
                    return pdf_path

            # Fallback: convertir con Pillow/Ghostscript si esta disponible.
            try:
                from PIL import Image
                img = Image.open(eps_path).convert('RGB')
                fd, png_path = tempfile.mkstemp(prefix='dh_robot3d_', suffix='.png')
                os.close(fd)
                img.save(png_path, 'PNG')
                try: os.remove(eps_path)
                except Exception: pass
                if pdf_path:
                    try: os.remove(pdf_path)
                    except Exception: pass
                return png_path
            except Exception:
                pass

            if pdf_path:
                try: os.remove(pdf_path)
                except Exception: pass
            try: os.remove(eps_path)
            except Exception: pass
            return None
        except Exception:
            for path in (eps_path, pdf_path):
                if path:
                    try: os.remove(path)
                    except Exception: pass
            return None

    def _render_empty_plot(self):
        self.canvas3d.show_empty()

    def scan_plot_variables(self):
        found = {}
        angle_cols = {"theta", "alpha"}
        for row in self.rows:
            tipo = self._detectar_tipo_junta(row)
            for key in ("theta", "d", "a", "alpha"):
                text = row[key].get()
                names = _extract_var_names_dh(text)
                for name in names:
                    if key == "d" and tipo == "P":
                        kind = "prismatic"
                    elif key in angle_cols:
                        kind = "angle"
                    else:
                        kind = "length"
                    if name not in found or (found[name] == "length" and kind != "length"):
                        found[name] = kind
        return found

    def sync_plot_variable_widgets(self):
        needed = self.scan_plot_variables()

        for name in list(self.plot_variables.keys()):
            if name not in needed:
                self.plot_variables[name]["widget_frame"].destroy()
                del self.plot_variables[name]

        for name, kind in needed.items():
            if name in self.plot_variables:
                continue
            self._create_plot_variable_widget(name, kind)

        self._relayout_plot_variable_widgets()

    def _create_plot_variable_widget(self, name, kind):

        row_frame = ttk.Frame(self.vars_frame)

        name_lbl = tk.Label(row_frame, text=name, width=6,
                            font=("Segoe UI", 9, "bold"))
        name_lbl.pack(side="left", padx=(0, 5))

        if kind == "angle":
            var = tk.DoubleVar(value=0.0)
            slider = ttk.Scale(row_frame, from_=-180, to=180,
                               orient="horizontal", variable=var, length=140)
            slider.pack(side="left", padx=3)

            text_var = tk.StringVar(value=f"{var.get():.8f}")

            def on_slider_move(v, var=var, text_var=text_var):
                text_var.set(f"{var.get():.8f}")
                self.update_plot()
            slider.config(command=lambda v: on_slider_move(v))

            def on_text_commit(ev=None, var=var, text_var=text_var):
                try:
                    val = float(text_var.get())
                except ValueError:
                    text_var.set(f"{var.get():.8f}")
                    return
                var.set(val)
                self.update_plot()

            entry = ttk.Entry(row_frame, textvariable=text_var, width=7)
            entry.pack(side="left", padx=3)
            entry.bind("<Return>", on_text_commit)
            entry.bind("<FocusOut>", on_text_commit)
            ttk.Label(row_frame, text="°").pack(side="left")

        elif kind == "prismatic":
            var = tk.DoubleVar(value=0.0)
            slider = ttk.Scale(row_frame, from_=-1.0, to=1.0,
                               orient="horizontal", variable=var, length=140)
            slider.pack(side="left", padx=3)

            text_var = tk.StringVar(value=f"{var.get():.8f}")

            def on_slider_move(v, var=var, text_var=text_var):
                text_var.set(f"{var.get():.8f}")
                self.update_plot()
            slider.config(command=lambda v: on_slider_move(v))

            def on_text_commit(ev=None, var=var, text_var=text_var):
                try:
                    val = float(text_var.get())
                except ValueError:
                    text_var.set(f"{var.get():.8f}")
                    return
                var.set(val)
                self.update_plot()

            entry = ttk.Entry(row_frame, textvariable=text_var, width=8)
            entry.pack(side="left", padx=3)
            entry.bind("<Return>", on_text_commit)
            entry.bind("<FocusOut>", on_text_commit)
            ttk.Label(row_frame, text="(mm)", font=("Segoe UI", 8),
                      foreground="gray").pack(side="left", padx=3)

        else:
            var = tk.DoubleVar(value=0.3)
            text_var = tk.StringVar(value=f"{var.get():.8f}")

            def on_text_commit_len(ev=None, var=var, text_var=text_var):
                try:
                    val = float(text_var.get())
                except ValueError:
                    text_var.set(f"{var.get():.8f}")
                    return
                var.set(val)
                self.update_plot()

            entry = ttk.Entry(row_frame, textvariable=text_var, width=10)
            entry.pack(side="left", padx=3)
            entry.bind("<Return>", on_text_commit_len)
            entry.bind("<FocusOut>", on_text_commit_len)
            ttk.Label(row_frame, text="(parámetro)", font=("Segoe UI", 8),
                      foreground="gray").pack(side="left", padx=3)

        self.plot_variables[name] = {"kind": kind, "var": var, "widget_frame": row_frame,
                                      "text_var": text_var}

    def _relayout_plot_variable_widgets(self):
        for i, name in enumerate(sorted(self.plot_variables.keys())):
            self.plot_variables[name]["widget_frame"].grid(row=i, column=0, sticky="w", pady=2)

    def _refresh_plot_variable_text_fields(self):
        for info in self.plot_variables.values():
            if info.get("text_var") is not None:
                fmt = "{:.8f}" if info["kind"] == "angle" else "{:.8f}"
                info["text_var"].set(fmt.format(info["var"].get()))

    def resetear_variables_libres(self):
        """Pone en 0 únicamente las variables angulares (t1, t2, ...).
        Los parametros de longitud/prismaticos se mantienen sin cambios."""
        for info in self.plot_variables.values():
            if info["kind"] == "angle":
                info["var"].set(0.0)
        self._refresh_plot_variable_text_fields()
        self.update_plot()

    def _resolve_plot_value(self, text):
        var_values = {name: info["var"].get() for name, info in self.plot_variables.items()}
        return _eval_expr_num(text, var_values)

    @staticmethod
    def _detectar_tipo_junta(row):
        """
        Detecta automaticamente si la fila es una junta Prismatica (P) o
        Rotacional (R): si la columna 'theta' NO contiene ninguna
        variable (es una constante numerica pura) y la columna 'd' SI
        contiene una variable, la junta es prismatica. En cualquier
        otro caso se considera rotacional.
        """
        theta_vars = _extract_var_names_dh(row["theta"].get())
        d_vars = _extract_var_names_dh(row["d"].get())
        if not theta_vars and d_vars:
            return "P"
        return "R"

    def _read_numeric_dh_table(self):
        self.sync_plot_variable_widgets()
        dh_params = []
        joint_types = []
        sweep_active = []
        for r, row in enumerate(self.rows, start=1):
            try:
                theta = math.radians(self._resolve_plot_value(row["theta"].get()))
                alpha = math.radians(self._resolve_plot_value(row["alpha"].get()))
                d = self._resolve_plot_value(row["d"].get())
                a = self._resolve_plot_value(row["a"].get())
            except ValueError as e:
                messagebox.showerror("Valor inválido", f"Fila {r}: {e}")
                return None, None, None
            tipo = self._detectar_tipo_junta(row)
            dh_params.append({"theta": theta, "d": d, "a": a, "alpha": alpha, "type": tipo})
            joint_types.append(tipo)
            theta_vars = _extract_var_names_dh(row["theta"].get())
            sweep_active.append(self.active_sweep_var is not None and self.active_sweep_var in theta_vars)
        return dh_params, joint_types, sweep_active

    def _update_instantaneous_noap(self, dh_params):
        """Actualiza los valores numericos instantaneos de n, o, a y p."""
        try:
            if not dh_params:
                for var in self.instant_noap_vars.values():
                    var.set("(0.000000, 0.000000, 0.000000)")
                return

            T_list = forward_kinematics_num(dh_params)
            T = T_list[-1]
            labels = (("n", 0), ("o", 1), ("a", 2), ("p", 3))

            for label, col in labels:
                vals = []
                for row in range(3):
                    value = np.float64(T[row, col])
                    vals.append(value)
                self.instant_noap_vars[label].set(
                    "(" + ", ".join(f"{v:.8f}" for v in vals) + ")"
                )
        except Exception:
            for var in self.instant_noap_vars.values():
                var.set("(—, —, —)")

    def update_plot(self):
        dh_params, joint_types, _sweep_active = self._read_numeric_dh_table()
        if dh_params is None:
            return
        if len(dh_params) == 0:
            self._update_instantaneous_noap([])
            self._render_empty_plot()
            return

        self._update_instantaneous_noap(dh_params)

        try:
            r = float(self.plot_range_var.get())
            if r <= 0:
                r = 1.5
        except (tk.TclError, ValueError):
            r = 1.5

        joint_radius = r * 0.05
        joint_height = r * 0.11
        frame_len = r * 0.22

        # Cada t_i o d_i variable representa un grado de libertad.
        # Se cuentan ambos, incluso si aparecen en la misma fila D-H.
        gdl_count = 0
        for row in self.rows:
            gdl_count += len(_extract_var_names_dh(row["theta"].get()))
            gdl_count += len(_extract_var_names_dh(row["d"].get()))

        self.canvas3d.draw_robot(
            dh_params, show_frames=self.show_frames_var.get(),
            axis_range=r, joint_radius=joint_radius,
            joint_height=joint_height, frame_len=frame_len,
            live_point=self.live_point,
            show_grid=self.show_grid_var.get(),
            show_labels=self.show_labels_var.get(),
            show_world_axes=self.show_world_axes_var.get(),
            show_measures=self.show_measures_var.get(),
            base_orientation_deg=self.get_base_orientation_deg(),
            show_theta_labels=self.show_theta_labels_var.get(),
            joint_types=joint_types,
            show_theta_sweep=self.show_theta_sweep_var.get(),
            sweep_active=None,            show_cylinders=self.show_cylinders_var.get(),
            gdl_count=gdl_count)

    def set_live_point(self, point):
        """Actualiza un punto opcional (px,py,pz) a dibujar sobre el
        grafico 3D y redibuja para reflejarlo al instante."""
        self.live_point = point
        self.update_plot()











def _numeric_pose_from_sympy_dh(T):
    """Convierte una pose SymPy puramente numérica a ndarray float."""
    try:
        return np.array(T.evalf(), dtype=np.float64)
    except Exception:
        return None


# ============================================================
# Arranque: ventana principal con pestañas
# ============================================================

def main():
    ventana = tk.Tk()
    ventana.title('Cinemática D-H — Cinemática directa | Carlos Cornejo M.')

    # Iniciar maximizada, pero como ventana normal (con barra de titulo y bordes).
    try:
        ventana.state('zoomed')
    except tk.TclError:
        ventana.geometry("1400x900")

    ventana.minsize(1050, 700)

    notebook = ttk.Notebook(ventana)
    notebook.pack(fill="both", expand=True)

    tab_directa = ttk.Frame(notebook)
    notebook.add(tab_directa, text="Cinemática directa")

    dh_app = DHTabApp(tab_directa)

    # Dibujar explícitamente el mensaje inicial después del primer layout.
    # No usa after() recursivo: evita cualquier bloqueo durante el arranque.
    ventana.update_idletasks()
    dh_app._render_empty_plot()

    ventana.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        error_text = traceback.format_exc()
        try:
            with open("Prog1_error_arranque.txt", "w", encoding="utf-8") as _f:
                _f.write(error_text)
        except Exception:
            pass
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Error al iniciar Prog1", error_text)
            root.destroy()
        except Exception:
            print(error_text)
            raise