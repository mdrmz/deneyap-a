import time
import cv2
import numpy as np
from ultralytics import YOLO

VIDEO = "data.mp4"
TAHMIN_KARE = 15      # drone kaybolunca kaç kare tahmine devam edilsin
ILERI = 10            # kaç kare sonrası tahmin edilsin
SUREC_GURULTU = 0.03  # sırayla 0.03, 0.3, 1 dene

model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise SystemExit("Video açılamadı, dosya adını kontrol et")

# Kalman filtresi: x, y, vx, vy
kf = cv2.KalmanFilter(4, 2)
kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                [0, 1, 0, 1],
                                [0, 0, 1, 0],
                                [0, 0, 0, 1]], np.float32)
kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
kf.processNoiseCov = np.eye(4, dtype=np.float32) * SUREC_GURULTU
kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
kf_hazir = False


def izgara(resim, n, renk, kalinlik):
    h, w = resim.shape[:2]
    for i in range(1, n):
        y, x = i * h // n, i * w // n
        cv2.line(resim, (0, y), (w, y), renk, kalinlik)
        cv2.line(resim, (x, 0), (x, h), renk, kalinlik)


def sinirlar(cx, cy, w, h, n):
    s, k = min(cy * n // h, n - 1), min(cx * n // w, n - 1)
    return s, k, s * h // n, (s + 1) * h // n, k * w // n, (k + 1) * w // n


hedef_id = None
merkez = None
hiz = (0.0, 0.0)
kayip = 0
fps = 0.0
onceki = time.time()

# tahmin hatası ölçümü
kare_no = 0
bekleyen = {}
hata_tahmin, hata_sabit = [], []

while True:
    ok, kare = cap.read()
    if not ok:
        break
    kare_no += 1
    kare = cv2.resize(kare, (960, int(960 * kare.shape[0] / kare.shape[1])))
    h, w = kare.shape[:2]

    kutular = model.track(kare, persist=True, conf=0.25,
                          tracker="bytetrack.yaml", verbose=False)[0].boxes
    adaylar = []
    for b in kutular:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        adaylar.append({
            "kutu": (x1, y1, x2, y2),
            "merkez": ((x1 + x2) // 2, (y1 + y2) // 2),
            "id": None if b.id is None else int(b.id[0]),
            "guven": float(b.conf[0]),
        })

    # kilitli hedefi bul
    secilen = None
    if hedef_id is not None:
        secilen = next((a for a in adaylar if a["id"] == hedef_id), None)

    if secilen is None and merkez is not None and adaylar:
        tx = merkez[0] + hiz[0] * (kayip + 1)
        ty = merkez[1] + hiz[1] * (kayip + 1)

        def uzaklik(a):
            return ((a["merkez"][0] - tx) ** 2 + (a["merkez"][1] - ty) ** 2) ** 0.5

        yakin = min(adaylar, key=uzaklik)
        if uzaklik(yakin) < 150:
            secilen = yakin

    if secilen is None and merkez is None and adaylar:
        secilen = max(adaylar, key=lambda a: a["guven"])

    # takip / tahmin / arama
    nokta = None
    if secilen:
        cx, cy = secilen["merkez"]
        if merkez is not None:
            adim = kayip + 1
            hiz = (0.7 * hiz[0] + 0.3 * (cx - merkez[0]) / adim,
                   0.7 * hiz[1] + 0.3 * (cy - merkez[1]) / adim)
        merkez, hedef_id, kayip = (cx, cy), secilen["id"], 0

        if not kf_hazir:
            kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
            kf.errorCovPost = np.eye(4, dtype=np.float32)
            kf_hazir = True
        else:
            kf.predict()
            kf.correct(np.array([[cx], [cy]], np.float32))

        nokta = merkez
        durum, renk = f"TAKIP  id:{hedef_id}  guven:{secilen['guven']:.2f}", (0, 255, 0)
    elif merkez is not None and kayip < TAHMIN_KARE:
        kayip += 1
        kf.predict()
        px, py = kf.statePost.ravel()[:2]
        nokta = (int(min(max(px, 0), w - 1)), int(min(max(py, 0), h - 1)))
        durum, renk = f"TAHMIN {kayip}/{TAHMIN_KARE}", (0, 165, 255)
    else:
        merkez, hedef_id, hiz, kayip = None, None, (0.0, 0.0), 0
        kf_hazir = False
        bekleyen.clear()
        durum, renk = "ARANIYOR", (0, 0, 255)

    # 10 kare önceki tahmini gerçek konumla karşılaştır
    eski = bekleyen.pop(kare_no, None)
    if eski and secilen:
        gercek = np.array(secilen["merkez"])
        hata_tahmin.append(np.linalg.norm(gercek - eski[0]))
        hata_sabit.append(np.linalg.norm(gercek - eski[1]))

    # çizim
    cizim = kare.copy()
    yazilar = [durum]
    ex = ey = 0

    if nokta:
        cx, cy = nokta
        s1, k1, ya, yb, xa, xb = sinirlar(cx, cy, w, h, 3)
        gri = cv2.cvtColor(kare[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
        cizim[ya:yb, xa:xb] = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)

        s2, k2, ya, yb, xa, xb = sinirlar(cx, cy, w, h, 24)
        parca = cizim[ya:yb, xa:xb].copy()
        sari = parca.copy()
        sari[:] = (0, 255, 255)
        cizim[ya:yb, xa:xb] = cv2.addWeighted(sari, 0.4, parca, 0.6, 0)

        ex = int((cx - w / 2) / (w / 2) * 1000)
        ey = int((cy - h / 2) / (h / 2) * 1000)
        yazilar += [f"3x3: matris[{s1}][{k1}]", f"24x24: matris[{s2}][{k2}]"]

    katman = cizim.copy()
    izgara(katman, 24, (0, 0, 255), 1)
    izgara(katman, 3, (255, 0, 0), 2)
    cizim = cv2.addWeighted(katman, 0.5, cizim, 0.5, 0)
    cv2.drawMarker(cizim, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

    if secilen:
        x1, y1, x2, y2 = secilen["kutu"]
        cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, 2)
    if nokta:
        cv2.circle(cizim, nokta, 6, renk, 2)
        cv2.line(cizim, (w // 2, h // 2), nokta, (0, 255, 255), 2)

    # mor ok: gelecekteki konum
    if kf_hazir:
        x, y, vx, vy = kf.statePost.ravel()
        simdiki = (int(x), int(y))
        gelecek = (int(x + vx * ILERI), int(y + vy * ILERI))
        cv2.arrowedLine(cizim, simdiki, gelecek, (255, 0, 255), 2)
        cv2.circle(cizim, gelecek, 8, (255, 0, 255), 2)
        if secilen:
            bekleyen[kare_no + ILERI] = (np.array(gelecek), np.array(secilen["merkez"]))

    simdi = time.time()
    anlik = 1 / max(simdi - onceki, 1e-6)
    fps = anlik if fps == 0 else 0.9 * fps + 0.1 * anlik
    onceki = simdi
    yazilar += [f"komut: {ex},{ey}", f"FPS: {fps:.1f}"]
    if hata_tahmin:
        yazilar.append(f"hata: {np.mean(hata_tahmin):.1f}  tahminsiz: {np.mean(hata_sabit):.1f}")

    for i, yazi in enumerate(yazilar):
        cv2.putText(cizim, yazi, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, renk if i == 0 else (255, 255, 255), 2)

    cv2.imshow("Test", cizim)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

if hata_tahmin:
    print(f"Süreç gürültüsü: {SUREC_GURULTU}")
    print(f"Tahmin hatası:   {np.mean(hata_tahmin):.1f} piksel")
    print(f"Tahminsiz hata:  {np.mean(hata_sabit):.1f} piksel")
    print(f"Karşılaştırma:   {len(hata_tahmin)} kare")
else:
    print("Ölçüm yapılamadı: drone en az 10 kare arayla iki kez görülmeli")

cap.release()
cv2.destroyAllWindows()