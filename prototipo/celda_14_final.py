# ===================== CELDA 14 (VERSIÓN FINAL) ======================
# Prototipo con retroalimentación por voz (objetivo específico 5).
#
# Corre con la configuración que se reporta: conf=0.25, iou=0.70, imgsz=640 y
# supresión por contención a 0.80. La versión anterior heredó conf=0.15 de una
# calibración que se descartó.
#
# Mide además la COBERTURA DEL AVISO: en qué proporción de las escenas donde el
# monto anunciado es incorrecto el sistema advierte al usuario que la toma tiene
# poca certeza. Para una herramienta de accesibilidad esa cifra importa tanto
# como la exactitud: un error anunciado con seguridad es indetectable para quien
# no puede verificarlo visualmente.
# =====================================================================
get_ipython().system('pip install gTTS -q')
from gtts import gTTS
import csv, numpy as np

CONF_R, IOU_R, UMB_R, AVISO = 0.25, 0.70, 0.80, 0.50

_UNI = ['cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve',
        'diez','once','doce','trece','catorce','quince','dieciséis','diecisiete',
        'dieciocho','diecinueve','veinte']
_DEC = {30:'treinta',40:'cuarenta',50:'cincuenta',60:'sesenta',70:'setenta',
        80:'ochenta',90:'noventa'}
_CEN = {100:'cien',200:'doscientos',300:'trescientos',400:'cuatrocientos',
        500:'quinientos',600:'seiscientos',700:'setecientos',800:'ochocientos',
        900:'novecientos'}

def _lt100(x):
    if x <= 20: return _UNI[x]
    if x < 30:  return 'veinti' + _UNI[x-20]
    d, u = (x//10)*10, x % 10
    return _DEC[d] + ('' if u == 0 else ' y ' + _UNI[u])

def _lt1000(x):
    if x < 100: return _lt100(x)
    c, r = (x//100)*100, x % 100
    if c == 100: return 'cien' if r == 0 else 'ciento ' + _lt100(r)
    return _CEN[c] + ('' if r == 0 else ' ' + _lt100(r))

def palabras(x):
    if x == 0: return 'cero'
    if x < 1000: return _lt1000(x)
    mil, r = x//1000, x % 1000
    cab = 'mil' if mil == 1 else (
        (_lt1000(mil)[:-3] + 'ún' if _lt1000(mil).endswith('uno') else _lt1000(mil)) + ' mil')
    return cab if r == 0 else cab + ' ' + _lt1000(r)

def mensaje(clases):
    if not clases:
        return ('No detecté ningún billete. Intenta acercar la cámara o '
                'mejorar la iluminación.', 0)
    c = Counter(clases); partes = []
    for cl, k in sorted(c.items(), key=lambda kv: -VALOR[kv[0]]):
        v = palabras(VALOR[cl])
        partes.append(f'un billete de {v} pesos' if k == 1
                      else f'{palabras(k)} billetes de {v} pesos')
    enum = partes[0] if len(partes) == 1 else ', '.join(partes[:-1]) + ' y ' + partes[-1]
    tot = sum(VALOR[cl]*k for cl, k in c.items())
    return (f'{enum[0].upper()}{enum[1:]}. Total: {palabras(tot)} pesos.', tot)

def filtrar(xyxy, confs, clases, umbral):
    orden = np.argsort(-confs); keep = []
    for i in orden:
        x1,y1,x2,y2 = xyxy[i]; ai = max(0.,x2-x1)*max(0.,y2-y1)
        if ai <= 0: continue
        if any((max(0., min(x2,xyxy[j][2])-max(x1,xyxy[j][0])) *
                max(0., min(y2,xyxy[j][3])-max(y1,xyxy[j][1]))) /
               min(ai, max(0.,xyxy[j][2]-xyxy[j][0])*max(0.,xyxy[j][3]-xyxy[j][1]))
               >= umbral for j in keep):
            continue
        keep.append(i)
    return keep

print(f'Prototipo evaluado con conf={CONF_R}, iou={IOU_R}, contención={UMB_R}\n')

val, aud = [], None
for img, reales_i, m_real in esc_test:
    reales = [best.names[c] for c in reales_i]
    r = best.predict(str(img), conf=CONF_R, iou=IOU_R, imgsz=640, verbose=False)[0]
    b_ = r.boxes
    xy = b_.xyxy.cpu().numpy(); cf = b_.conf.cpu().numpy(); cl = b_.cls.cpu().numpy()
    keep = filtrar(xy, cf, cl, UMB_R)
    pred  = [best.names[int(cl[i])] for i in keep]
    confs = [float(cf[i]) for i in keep]
    texto, monto_dicho = mensaje(pred)
    avisa = bool(confs) and min(confs) < AVISO
    if avisa:
        texto += ' Algunas detecciones tienen poca certeza. Conviene repetir la toma.'
    val.append(dict(imagen=img.name, n_real=len(reales), n_dicho=len(pred),
                    monto_real=m_real, monto_dicho=monto_dicho,
                    correcto=int(monto_dicho == m_real), aviso=int(avisa),
                    conf_min=round(min(confs), 3) if confs else 0.0, anuncio=texto))
    if aud is None and monto_dicho == m_real and len(pred) >= 4 and not avisa:
        aud = (img.name, texto)

with open('validacion_prototipo.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(val[0].keys())); w.writeheader(); w.writerows(val)

n    = len(val)
ok   = sum(v['correcto'] for v in val)
mal  = [v for v in val if not v['correcto']]
bien = [v for v in val if v['correcto']]
av_mal  = sum(v['aviso'] for v in mal)
av_bien = sum(v['aviso'] for v in bien)

print('='*70)
print('VALIDACIÓN FUNCIONAL DEL PROTOTIPO CON VOZ')
print('='*70)
print(f'  Escenas múltiples evaluadas : {n}')
print(f'  Monto anunciado correcto    : {ok}/{n} = {100*ok/n:.1f}%')
print(f'  Error absoluto medio        : ${sum(abs(v["monto_dicho"]-v["monto_real"]) for v in val)/n:,.0f}')
print()
print('  COBERTURA DEL AVISO DE BAJA CERTEZA (umbral 0.50)')
print(f'    Escenas con monto incorrecto : {len(mal)}')
print(f'      de ellas, el sistema avisa : {av_mal}  ({100*av_mal/max(len(mal),1):.0f}%)')
print(f'      el usuario no es advertido : {len(mal)-av_mal}')
print(f'    Escenas correctas con aviso  : {av_bien}/{len(bien)}  (aviso innecesario)')
print()
print('  Primeros cinco anuncios (texto literal que oiría la persona):\n')
for v in val[:5]:
    print(f'  [{"OK " if v["correcto"] else "ERR"}] real ${v["monto_real"]:,}  '
          f'dicho ${v["monto_dicho"]:,}')
    print(f'         "{v["anuncio"]}"\n')

if aud is None:
    aud = (bien[0]['imagen'], bien[0]['anuncio']) if bien else (val[0]['imagen'], val[0]['anuncio'])
gTTS(text=aud[1], lang='es', slow=False).save('anuncio_ejemplo.mp3')
print(f'  Audio generado desde {aud[0][:46]} -> anuncio_ejemplo.mp3')
print(f'  Texto: "{aud[1]}"')
from IPython.display import Audio, display
display(Audio('anuncio_ejemplo.mp3'))


# ================= CELDA 13-bis: FIGURA DE EJEMPLO ===================
# Regenera la figura de ejemplo del conteo con la configuración reportada.
# Muestra varias candidatas correctas de 4 o 5 billetes para elegir la más
# legible; la actual es una escena oscura con las cajas muy encimadas.
# =====================================================================
import cv2, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

cands = sorted([v for v in val if v['correcto'] and v['n_real'] >= 4],
               key=lambda v: -v['n_real'])[:5]
print('\nCandidatas para la figura (correctas, 4+ billetes):')
for i, v in enumerate(cands, 1):
    print(f'  {i}. {v["imagen"][:50]}  {v["n_real"]} billetes  ${v["monto_real"]:,}')

for i, v in enumerate(cands, 1):
    img = TEST/v['imagen']
    r = best.predict(str(img), conf=CONF_R, iou=IOU_R, imgsz=640, verbose=False)[0]
    b_ = r.boxes
    keep = filtrar(b_.xyxy.cpu().numpy(), b_.conf.cpu().numpy(),
                   b_.cls.cpu().numpy(), UMB_R)
    r.boxes = b_[keep]
    cls = [best.names[int(c)] for c in r.boxes.cls]
    tot = sum(VALOR[c] for c in cls)
    des = ' + '.join(f'${VALOR[c]}' for c in sorted(cls, key=lambda x: -VALOR[x]))
    plt.figure(figsize=(12, 9))
    plt.imshow(cv2.cvtColor(r.plot(line_width=3), cv2.COLOR_BGR2RGB)); plt.axis('off')
    plt.title(f'{len(cls)} billetes detectados   |   {des}   =   ${tot:,}',
              fontsize=15, pad=14)
    plt.savefig(f'candidata_{i}.png', dpi=160, bbox_inches='tight'); plt.close()

from google.colab import files
for i in range(1, len(cands)+1):
    files.download(f'candidata_{i}.png')
files.download('validacion_prototipo.csv')
files.download('anuncio_ejemplo.mp3')
print('\nElige la más legible y renómbrala ejemplo_conteo.png')
