# Verificación exhaustiva de la conversión de montos a palabras (M7).
# Compara las dos implementaciones del proyecto (celda 14 del cuaderno y
# prototipo_voz.py) contra la biblioteca num2words como referencia
# independiente, sobre todos los montos que pueden formarse con 1 a 5 billetes
# de las seis denominaciones, más los conteos de 1 a 5 piezas.
#
# Resultado (25 nov 2026): 191 montos alcanzables (de $20 a $5,000) + 5 conteos,
# 0 discrepancias en ambas implementaciones.
#
# Uso:  pip install num2words   y luego   python verificar_montos.py
import ast, itertools
from num2words import num2words


TABLAS = {'_UNI', '_DEC', '_CEN', '_UNIDADES', '_DECENAS', '_CENTENAS'}


def cargar(ruta, nombres):
    """Carga solo las funciones y constantes privadas de un archivo, sin
    ejecutar el resto (evita importar ultralytics o Colab)."""
    arbol = ast.parse(open(ruta, encoding='utf-8').read())
    piezas = [n for n in arbol.body
              if (isinstance(n, ast.FunctionDef) and n.name in nombres)
              or (isinstance(n, ast.Assign)
                  and any(getattr(t, 'id', '') in TABLAS for t in n.targets))]
    ns = {}
    exec(compile(ast.Module(body=piezas, type_ignores=[]), ruta, 'exec'), ns)
    return ns


DENOMINACIONES = [20, 50, 100, 200, 500, 1000]
montos = sorted({sum(c) for k in range(1, 6)
                 for c in itertools.combinations_with_replacement(DENOMINACIONES, k)})
casos = montos + [1, 2, 3, 4, 5]

implementaciones = {
    'celda_14_final.palabras':
        cargar('celda_14_final.py', {'_lt100', '_lt1000', 'palabras'})['palabras'],
    'prototipo_voz.numero_a_palabras':
        cargar('prototipo_voz.py', {'_menor_cien', '_menor_mil',
                                    'numero_a_palabras'})['numero_a_palabras'],
}

print(f'Montos alcanzables con 1 a 5 billetes: {len(montos)} '
      f'(de ${montos[0]:,} a ${montos[-1]:,})')
for nombre, f in implementaciones.items():
    malos = [(m, f(m), num2words(m, lang='es')) for m in casos
             if f(m) != num2words(m, lang='es')]
    print(f'{nombre}: {len(casos)} casos, discrepancias: {len(malos)}')
    for m, propio, ref in malos:
        print(f'   {m}: "{propio}"  vs  "{ref}"')
