#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prototipo de reconocimiento y conteo de billetes mexicanos
con retroalimentación por voz.

Trabajo Terminal II — TT2026-2_IA16
Luis Ervey Guzmán Hernández — UPIIT-IPN

Corresponde al objetivo específico 4 del protocolo aprobado (resultado
esperado 6): "Script en Python que integre el modelo de detección con
text-to-speech, proporcionando salida auditiva del tipo: 'Dos billetes de
500 pesos, un billete de 200 pesos. Total: 1,200 pesos'".

Configuración de operación (la misma que reporta el documento):
    confianza 0.25 · NMS IoU 0.70 · entrada 640 px
    supresión de detecciones contenidas a 0.80
    aviso de baja certeza si alguna detección queda por debajo de 0.50

Uso:
    python prototipo_voz.py --imagen foto.jpg
    python prototipo_voz.py --lote carpeta/ --csv resultados.csv
    python prototipo_voz.py --camara
    python prototipo_voz.py --camara --registro sesion_E4.csv
    python prototipo_voz.py --camara --dispositivo cpu      (medir latencia)
    python prototipo_voz.py --camara --velocidad 130        (voz más lenta)
    python prototipo_voz.py --probar-voz
    python prototipo_voz.py --camara --motor-voz say         (si pyttsx3 se traba)

Modo cámara:
    ESPACIO = analizar la toma   ·   Q = salir
    Tras cada toma el programa pide en la terminal el número de billetes y el
    monto reales (Enter para omitir) y guarda todo en el registro CSV, junto
    con la foto cruda y la foto con cajas.

Requiere:
    pip install ultralytics pyttsx3 opencv-python
"""

import argparse
import csv
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------
PESOS_POR_DEFECTO = 'best.pt'
UMBRAL_CONFIANZA = 0.25
UMBRAL_IOU_NMS = 0.70
UMBRAL_CONTENCION = 0.80
UMBRAL_AVISO = 0.50
TAMANO_ENTRADA = 640
VELOCIDAD_VOZ = 150          # palabras por minuto

TEXTO_AVISO = ('Algunas detecciones tienen poca certeza. '
               'Conviene repetir la toma.')

VALOR = {
    'billete_20': 20, 'billete_50': 50, 'billete_100': 100,
    'billete_200': 200, 'billete_500': 500, 'billete_1000': 1000,
}

# ---------------------------------------------------------------
# Conversión de números a palabras (español)
# Verificada contra num2words sobre los 191 montos alcanzables con
# 1 a 5 billetes y los conteos de 1 a 5 (verificar_montos.py).
# ---------------------------------------------------------------
_UNIDADES = ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis',
             'siete', 'ocho', 'nueve', 'diez', 'once', 'doce', 'trece',
             'catorce', 'quince', 'dieciséis', 'diecisiete', 'dieciocho',
             'diecinueve', 'veinte']
_DECENAS = {30: 'treinta', 40: 'cuarenta', 50: 'cincuenta', 60: 'sesenta',
            70: 'setenta', 80: 'ochenta', 90: 'noventa'}
_CENTENAS = {100: 'cien', 200: 'doscientos', 300: 'trescientos',
             400: 'cuatrocientos', 500: 'quinientos', 600: 'seiscientos',
             700: 'setecientos', 800: 'ochocientos', 900: 'novecientos'}


def _menor_cien(n):
    if n <= 20:
        return _UNIDADES[n]
    if n < 30:
        return 'veinti' + _UNIDADES[n - 20]
    d, u = (n // 10) * 10, n % 10
    return _DECENAS[d] + ('' if u == 0 else ' y ' + _UNIDADES[u])


def _menor_mil(n):
    if n < 100:
        return _menor_cien(n)
    c, r = (n // 100) * 100, n % 100
    if c == 100:
        return 'cien' if r == 0 else 'ciento ' + _menor_cien(r)
    return _CENTENAS[c] + ('' if r == 0 else ' ' + _menor_cien(r))


def numero_a_palabras(n):
    """Convierte un entero no negativo a palabras en español."""
    if n == 0:
        return 'cero'
    if n < 1000:
        return _menor_mil(n)
    miles, resto = n // 1000, n % 1000
    if miles == 1:
        cab = 'mil'
    else:
        # apócope delante de "mil": veintiuno -> veintiún, uno -> un
        m = _menor_mil(miles)
        if m.endswith('uno'):
            m = m[:-3] + ('un' if m in ('uno',) or m.endswith('y uno') else 'ún')
        cab = m + ' mil'
    return cab if resto == 0 else cab + ' ' + _menor_mil(resto)


# ---------------------------------------------------------------
# Construcción del mensaje
# ---------------------------------------------------------------
def construir_mensaje(clases):
    """
    Recibe la lista de clases detectadas y devuelve
    (texto_para_voz, total, desglose).
    """
    if not clases:
        return ('No detecté ningún billete. '
                'Intenta acercar la cámara o mejorar la iluminación.',
                0, {})

    cuenta = Counter(clases)
    # de mayor a menor denominación, que es como se cuenta el dinero
    orden = sorted(cuenta.items(), key=lambda kv: -VALOR[kv[0]])

    partes = []
    for clase, n in orden:
        valor = VALOR[clase]
        if n == 1:
            partes.append(f'un billete de {numero_a_palabras(valor)} pesos')
        else:
            partes.append(f'{numero_a_palabras(n)} billetes '
                          f'de {numero_a_palabras(valor)} pesos')

    if len(partes) == 1:
        enumeracion = partes[0]
    else:
        enumeracion = ', '.join(partes[:-1]) + ' y ' + partes[-1]

    total = sum(VALOR[c] * n for c, n in cuenta.items())
    texto = (f'{enumeracion[0].upper()}{enumeracion[1:]}. '
             f'Total: {numero_a_palabras(total)} pesos.')

    desglose = {c: n for c, n in orden}
    return texto, total, desglose


def hay_aviso(confianzas):
    """Aviso de baja certeza: alguna detección por debajo de UMBRAL_AVISO."""
    return bool(confianzas) and min(confianzas) < UMBRAL_AVISO


# ---------------------------------------------------------------
# Supresión de detecciones contenidas
# ---------------------------------------------------------------
def suprimir_contenidas(xyxy, confianzas, umbral=UMBRAL_CONTENCION):
    """
    Recorre las detecciones de mayor a menor confianza y descarta una caja si
    al menos `umbral` del área de la menor de las dos cajas queda dentro de
    otra ya conservada. Es independiente de la clase. Devuelve los índices
    conservados.

    Limitación declarada en el reporte: un billete pequeño casi alineado
    sobre uno mayor, o uno en diagonal, puede quedar contenido y suprimirse.
    """
    orden = sorted(range(len(confianzas)), key=lambda i: -confianzas[i])
    conservar = []
    for i in orden:
        x1, y1, x2, y2 = xyxy[i]
        ai = max(0., x2 - x1) * max(0., y2 - y1)
        if ai <= 0:
            continue
        contenida = False
        for j in conservar:
            X1, Y1, X2, Y2 = xyxy[j]
            aj = max(0., X2 - X1) * max(0., Y2 - Y1)
            inter = (max(0., min(x2, X2) - max(x1, X1)) *
                     max(0., min(y2, Y2) - max(y1, Y1)))
            if inter / min(ai, aj) >= umbral:
                contenida = True
                break
        if not contenida:
            conservar.append(i)
    return conservar


# ---------------------------------------------------------------
# Detección
# ---------------------------------------------------------------
def detectar(modelo, imagen, args):
    """Inferencia con la configuración reportada y filtro de contención."""
    t0 = time.perf_counter()
    r = modelo.predict(imagen, conf=args.umbral, iou=UMBRAL_IOU_NMS,
                       imgsz=TAMANO_ENTRADA, device=args.dispositivo,
                       verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu().numpy().tolist()
    confs = r.boxes.conf.cpu().numpy().tolist()
    clases_idx = r.boxes.cls.cpu().numpy().tolist()
    keep = suprimir_contenidas(xyxy, confs, args.contencion)
    ms = (time.perf_counter() - t0) * 1000
    r.boxes = r.boxes[keep]                     # para dibujar solo las conservadas
    clases = [modelo.names[int(clases_idx[i])] for i in keep]
    confianzas = [float(confs[i]) for i in keep]
    return clases, confianzas, ms, r, len(confs) - len(keep)


# ---------------------------------------------------------------
# Voz
# ---------------------------------------------------------------
_PATRON_ES = re.compile(r'(^|[^a-z])es([-_]|$)', re.IGNORECASE)
_NOMBRES_ES = ('paulina', 'mónica', 'monica', 'juan', 'jorge', 'diego',
               'marisol', 'angélica', 'angelica', 'francisca', 'soledad')


class Voz:
    """
    Síntesis de voz sin conexión.
    Usa pyttsx3 con una voz en español. Si pyttsx3 no está o no encuentra
    una voz en español y el equipo es macOS, recurre al comando `say` del
    sistema, que también funciona sin conexión. El motor usado queda en el
    registro de cada toma.
    """

    def __init__(self, velocidad=VELOCIDAD_VOZ, silencioso=False, motor='auto'):
        self.velocidad = velocidad
        self.silencioso = silencioso
        self.motor = None
        self.descripcion = 'sin voz'
        if silencioso:
            return
        if motor in ('auto', 'pyttsx3'):
            self._iniciar_pyttsx3()
        if self.motor is None and motor in ('auto', 'say') and platform.system() == 'Darwin':
            self._iniciar_say()
        print(f'Voz: {self.descripcion}')

    @staticmethod
    def _es_espanol(voz):
        idiomas = ' '.join(str(x) for x in (getattr(voz, 'languages', []) or []))
        texto = f'{voz.id} {idiomas}'
        nombre = (voz.name or '').lower()
        return bool(_PATRON_ES.search(texto)) or any(n in nombre for n in _NOMBRES_ES)

    @staticmethod
    def _es_mexicana(voz):
        idiomas = ' '.join(str(x) for x in (getattr(voz, 'languages', []) or []))
        texto = f'{voz.id} {idiomas} {voz.name}'.lower()
        return 'es-mx' in texto or 'es_mx' in texto or 'paulina' in texto

    def _iniciar_pyttsx3(self):
        try:
            import pyttsx3
            motor = pyttsx3.init()
            voces = [v for v in motor.getProperty('voices') if self._es_espanol(v)]
            if not voces:
                print('pyttsx3: no encontré ninguna voz en español instalada.')
                return
            voces.sort(key=lambda v: not self._es_mexicana(v))
            motor.setProperty('voice', voces[0].id)
            motor.setProperty('rate', self.velocidad)
            self.motor = ('pyttsx3', motor)
            self.descripcion = f'pyttsx3 · {voces[0].name}'
        except Exception as e:
            print(f'pyttsx3 no disponible ({e}).')

    def _iniciar_say(self):
        try:
            salida = subprocess.run(['say', '-v', '?'], capture_output=True,
                                    text=True, timeout=10).stdout
        except Exception as e:
            print(f'say no disponible ({e}).')
            return
        voces = []
        for linea in salida.splitlines():
            m = re.match(r'^(.+?)\s+([a-z]{2}[_-][A-Z]{2})\s+#', linea)
            if m and m.group(2).lower().startswith('es'):
                voces.append((m.group(1).strip(), m.group(2)))
        if not voces:
            print('say: no hay voces en español. Descárgalas en Ajustes del '
                  'Sistema > Accesibilidad > Contenido leído > Voz del sistema.')
            return
        voces.sort(key=lambda v: not v[1].lower().replace('-', '_').endswith('mx'))
        self.motor = ('say', voces[0][0])
        self.descripcion = f'say (macOS) · {voces[0][0]} [{voces[0][1]}]'

    def hablar(self, texto):
        if self.silencioso or self.motor is None:
            return
        tipo, motor = self.motor
        try:
            if tipo == 'pyttsx3':
                motor.say(texto)
                motor.runAndWait()
            else:
                subprocess.run(['say', '-v', motor, '-r', str(self.velocidad), texto],
                               timeout=60)
        except Exception as e:
            print(f'   (sin salida de voz: {e})')


def guardar_audio(texto, archivo):
    """Guarda el anuncio en .mp3 (gTTS, requiere conexión). Opcional."""
    try:
        from gtts import gTTS
        gTTS(text=texto, lang='es', slow=False).save(archivo)
        print(f'   audio guardado en: {archivo}')
    except Exception as e:
        print(f'   no se pudo guardar el audio ({e})')


# ---------------------------------------------------------------
# Modo imagen / lote
# ---------------------------------------------------------------
def procesar(modelo, ruta, args, voz):
    clases, confs, ms, r, suprimidas = detectar(modelo, str(ruta), args)
    texto, total, desglose = construir_mensaje(clases)
    aviso = hay_aviso(confs)
    if aviso:
        texto = f'{texto} {TEXTO_AVISO}'

    print(f'\n--- {Path(ruta).name} ---')
    print(f'   detecciones : {len(clases)}  (suprimidas por contención: {suprimidas})'
          f'   {ms:.0f} ms')
    if confs:
        print(f'   confianza   : min {min(confs):.2f}  max {max(confs):.2f}')
    print('   desglose    : ' + (', '.join(f'{n}x{VALOR[c]}' for c, n in desglose.items())
                                  if desglose else '---'))
    print(f'   TOTAL       : ${total:,}')
    print(f'   voz         : "{texto}"')

    if args.guardar_audio:
        archivo = (args.guardar_audio if not args.lote
                   else str(Path(args.guardar_audio).parent / f'{Path(ruta).stem}.mp3'))
        guardar_audio(texto, archivo)
    voz.hablar(texto)

    if args.anotar:
        import cv2
        salida = Path(args.anotar)
        salida.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(salida / f'{Path(ruta).stem}_detectado.jpg'),
                    r.plot(line_width=3))

    return dict(archivo=Path(ruta).name, n_detecciones=len(clases),
                suprimidas=suprimidas,
                desglose=';'.join(f'{c}={n}' for c, n in desglose.items()),
                total=total, aviso=int(aviso),
                conf_min=round(min(confs), 3) if confs else '',
                ms=round(ms), dispositivo=args.dispositivo or 'auto',
                texto=texto)


# ---------------------------------------------------------------
# Modo cámara con registro por toma
# ---------------------------------------------------------------
CAMPOS_REGISTRO = ['toma', 'hora', 'foto_cruda', 'foto_cajas', 'n_detectado',
                   'suprimidas', 'desglose', 'monto_anunciado', 'conf_min',
                   'aviso', 'ms', 'dispositivo', 'motor_voz', 'n_real',
                   'monto_real', 'n_correcto', 'monto_correcto', 'anuncio']


def _pedir_entero(mensaje):
    while True:
        txt = input(mensaje).strip().replace('$', '').replace(',', '')
        if txt == '':
            return None
        if txt.isdigit():
            return int(txt)
        print('   escribe solo números, o Enter para omitir')


def modo_camara(modelo, args, voz):
    import cv2
    sello = datetime.now().strftime('%Y%m%d_%H%M')
    registro = Path(args.registro or f'sesion_{sello}.csv')
    carpeta = Path(args.carpeta_tomas or f'tomas_{sello}')
    carpeta.mkdir(parents=True, exist_ok=True)
    nuevo = not registro.exists()
    f = open(registro, 'a', newline='', encoding='utf-8')
    w = csv.DictWriter(f, fieldnames=CAMPOS_REGISTRO)
    if nuevo:
        w.writeheader()
        f.flush()

    cam = cv2.VideoCapture(args.indice_camara)
    if not cam.isOpened():
        sys.exit('No se pudo abrir la cámara. En macOS revisa Ajustes del '
                 'Sistema > Privacidad > Cámara y da permiso a la Terminal.')

    print(f'\nRegistro: {registro}    Fotos: {carpeta}/')
    print('Cámara activa.  ESPACIO = analizar   ·   Q = salir\n')
    filas = []
    toma = 0
    while True:
        ok, cuadro = cam.read()
        if not ok:
            break
        vista = cuadro.copy()
        cv2.putText(vista, 'ESPACIO = analizar   Q = salir', (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.imshow('Prototipo - billetes mexicanos', vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord('q'), ord('Q')):
            break
        if tecla != 32:  # espacio
            continue

        toma += 1
        clases, confs, ms, r, suprimidas = detectar(modelo, cuadro, args)
        texto, total, desglose = construir_mensaje(clases)
        aviso = hay_aviso(confs)
        if aviso:
            texto = f'{texto} {TEXTO_AVISO}'

        cruda = carpeta / f'toma_{toma:03d}.jpg'
        cajas = carpeta / f'toma_{toma:03d}_cajas.jpg'
        cv2.imwrite(str(cruda), cuadro)
        cv2.imwrite(str(cajas), r.plot(line_width=3))

        print(f'[toma {toma}] {len(clases)} billetes · ${total:,} · {ms:.0f} ms'
              + ('   AVISO' if aviso else ''))
        print(f'   "{texto}"')
        voz.hablar(texto)

        n_real = monto_real = None
        if not args.sin_preguntar:
            n_real = _pedir_entero('   Billetes reales (Enter para omitir): ')
            monto_real = _pedir_entero('   Monto real $ (Enter para omitir): ')

        fila = dict(
            toma=toma, hora=datetime.now().strftime('%H:%M:%S'),
            foto_cruda=cruda.name, foto_cajas=cajas.name,
            n_detectado=len(clases), suprimidas=suprimidas,
            desglose=';'.join(f'{c}={n}' for c, n in desglose.items()),
            monto_anunciado=total,
            conf_min=round(min(confs), 3) if confs else '',
            aviso=int(aviso), ms=round(ms),
            dispositivo=args.dispositivo or 'auto', motor_voz=voz.descripcion,
            n_real='' if n_real is None else n_real,
            monto_real='' if monto_real is None else monto_real,
            n_correcto='' if n_real is None else int(n_real == len(clases)),
            monto_correcto='' if monto_real is None else int(monto_real == total),
            anuncio=texto)
        w.writerow(fila)
        f.flush()                      # se guarda tras cada toma
        filas.append(fila)
        print('   listo, siguiente toma\n')

    cam.release()
    cv2.destroyAllWindows()
    f.close()
    _resumen(filas, registro)


def _resumen(filas, registro):
    if not filas:
        print('Sin tomas.')
        return
    con_real = [x for x in filas if x['monto_correcto'] != '']
    print('\n' + '=' * 60)
    print(f'Tomas: {len(filas)}    Registro: {registro}')
    tiempos = sorted(x['ms'] for x in filas)
    print(f'Tiempo de inferencia: mediana {tiempos[len(tiempos)//2]} ms '
          f'({filas[0]["dispositivo"]})')
    if con_real:
        ok = sum(x['monto_correcto'] for x in con_real)
        mal = [x for x in con_real if not x['monto_correcto']]
        print(f'Monto exacto: {ok}/{len(con_real)} = {100*ok/len(con_real):.1f}%')
        print(f'Aviso en tomas incorrectas: {sum(x["aviso"] for x in mal)}/{len(mal)}')
    print('=' * 60)


# ---------------------------------------------------------------
# Principal
# ---------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description='Reconocimiento y conteo de billetes mexicanos con voz.')
    ap.add_argument('--pesos', default=PESOS_POR_DEFECTO,
                    help='archivo .pt del modelo entrenado')
    ap.add_argument('--imagen', help='una imagen')
    ap.add_argument('--lote', help='carpeta con imágenes')
    ap.add_argument('--camara', action='store_true', help='usar la cámara')
    ap.add_argument('--indice-camara', type=int, default=0,
                    help='0 = cámara integrada; 1 = otra cámara conectada')
    ap.add_argument('--registro', help='CSV de la sesión de cámara '
                    '(por defecto sesion_FECHA_HORA.csv)')
    ap.add_argument('--carpeta-tomas', help='carpeta para las fotos de cada toma')
    ap.add_argument('--sin-preguntar', action='store_true',
                    help='no pedir billetes y monto reales tras cada toma')
    ap.add_argument('--dispositivo', default=None,
                    help='cpu, mps o 0 (GPU). Por defecto lo elige la biblioteca')
    ap.add_argument('--umbral', type=float, default=UMBRAL_CONFIANZA)
    ap.add_argument('--contencion', type=float, default=UMBRAL_CONTENCION)
    ap.add_argument('--velocidad', type=int, default=VELOCIDAD_VOZ,
                    help='velocidad de la voz en palabras por minuto')
    ap.add_argument('--guardar-audio', help='archivo .mp3 de salida (requiere conexión)')
    ap.add_argument('--anotar', help='carpeta donde guardar las imágenes con cajas')
    ap.add_argument('--csv', help='archivo .csv con los resultados (imagen/lote)')
    ap.add_argument('--sin-voz', action='store_true',
                    help='no reproducir audio (solo texto)')
    ap.add_argument('--motor-voz', choices=['auto', 'pyttsx3', 'say'], default='auto',
                    help='say = voz nativa de macOS (útil si pyttsx3 se traba)')
    ap.add_argument('--probar-voz', action='store_true',
                    help='solo decir una frase de prueba y salir')
    args = ap.parse_args()

    voz = Voz(args.velocidad, args.sin_voz, args.motor_voz)
    if args.probar_voz:
        voz.hablar('Dos billetes de quinientos pesos y un billete de doscientos '
                   'pesos. Total: mil doscientos pesos.')
        return

    if not Path(args.pesos).exists():
        sys.exit(f'No encuentro el modelo: {args.pesos}')

    from ultralytics import YOLO
    import numpy as np
    print(f'Cargando modelo: {args.pesos}')
    modelo = YOLO(args.pesos)
    # calentamiento: la primera inferencia es lenta y no debe contar en la latencia
    modelo.predict(np.zeros((TAMANO_ENTRADA, TAMANO_ENTRADA, 3), dtype=np.uint8),
                   imgsz=TAMANO_ENTRADA, device=args.dispositivo, verbose=False)
    print(f'Configuración: conf {args.umbral} · IoU {UMBRAL_IOU_NMS} · '
          f'contención {args.contencion} · aviso < {UMBRAL_AVISO} · '
          f'dispositivo {args.dispositivo or "auto"}')

    if args.camara:
        modo_camara(modelo, args, voz)
        return

    if args.imagen:
        rutas = [Path(args.imagen)]
    elif args.lote:
        rutas = sorted(p for p in Path(args.lote).iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    else:
        sys.exit('Indica --imagen, --lote o --camara')

    filas = [procesar(modelo, r, args, voz) for r in rutas]

    if args.csv:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
            w.writeheader()
            w.writerows(filas)
        print(f'\nResultados en: {args.csv}')

    if len(filas) > 1:
        print(f'\n{len(filas)} imágenes procesadas · '
              f'tiempo medio {sum(x["ms"] for x in filas)/len(filas):.0f} ms')


if __name__ == '__main__':
    main()
