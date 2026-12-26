import csv
import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

KLASOR = Path("TEST")
GOSTER = True          # False: ekran açmadan hızlı test
GUVEN = 0.25
IMGSZ = 640            # küçük hedef için 1280 dene (daha yavaş)
TAHMIN_KARE = 15
ILERI = 10
SUREC_GURULTU = 0.03
HAREKET_SINIR = 45     # YOLO'suz en fazla kaç kare hareketle takip edilsin

model = YOLO("best.pt")
print("Model sınıfları:", model.names)
drone_id = [i for i, ad in model.names.items()
            if "drone" in ad.lower() or "uav" in ad.lower()] or None


def izgara(resim, n, renk, kalinlik):
    h, w = resim.shape[:2]
    for i in range(1, n):
        y, x = i * h // n, i * w // n
        cv2.line(resim, (0, y), (w, y), renk, kalinlik)
        cv2.line(resim, (x, 0), (x, h), renk, kalinlik)


def sinirlar(cx, cy, w, h, n):
    s, k = min(cy * n // h, n - 1), min(cx * n // w, n - 1)
    return s * h // n, (s + 1) * h // n, k * w // n, (k + 1) * w // n


def yeni_kalman():
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                    [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * SUREC_GURULTU
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32)
    return kf


def hareket_bul(onceki, simdiki, tahmin, yaricap=80):
    h, w = simdiki.shape
    # kamera kaymasını telafi et
    n1 = cv2.goodFeaturesToTrack(onceki, 200, 0.01, 8)
    if n1 is not None:
        n2, durum, _ = cv2.calcOpticalFlowPyrLK(onceki, simdiki, n1, None)
        iyi = durum.ravel() == 1
        if iyi.sum() >= 6:
            M, _ = cv2.estimateAffinePartial2D(n1[iyi], n2[iyi])
            if M is not None:
                onceki = cv2.warpAffine(onceki, M, (w, h),
                                        borderMode=cv2.BORDER_REPLICATE)

    fark = cv2.GaussianBlur(cv2.absdiff(simdiki, onceki), (5, 5), 0)
    _, maske = cv2.threshold(fark, 20, 255, cv2.THRESH_BINARY)
    maske = cv2.dilate(maske, None, iterations=2)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    en_iyi, en_yakin = None, yaricap
    for k in konturlar:
        x, y, bw, bh = cv2.boundingRect(k)
        if not 9 <= bw * bh <= 5000:
            continue
        uzak = np.hypot(x + bw / 2 - tahmin[0], y + bh / 2 - tahmin[1])
        if uzak < en_yakin:
            en_iyi, en_yakin = (x, y, x + bw, y + bh), uzak
    return en_iyi


def video_test(yol, sira, toplam):
    model.predictor = None          # takip numaraları her videoda sıfırlansın
    cap = cv2.VideoCapture(str(yol))
    kf, kf_hazir = yeni_kalman(), False
    hedef_id, merkez, kayip = None, None, 0
    kare_no = tespit = hareket_toplam = 0
    bekleyen, hata_t, hata_s = {}, [], []
    onceki_gri, hareket_say = None, 0
    cik = False
    basla = time.time()

    while True:
        ok, kare = cap.read()
        if not ok:
            break
        kare_no += 1
        kare = cv2.resize(kare, (960, int(960 * kare.shape[0] / kare.shape[1])))
        h, w = kare.shape[:2]

        kutular = model.track(kare, persist=True, conf=GUVEN, imgsz=IMGSZ,
                              classes=drone_id, tracker="bytetrack.yaml",
                              verbose=False)[0].boxes
        if len(kutular):
            tespit += 1

        adaylar = []
        for b in kutular:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            adaylar.append({"kutu": (x1, y1, x2, y2),
                            "merkez": ((x1 + x2) // 2, (y1 + y2) // 2),
                            "id": None if b.id is None else int(b.id[0]),
                            "guven": float(b.conf[0])})

        # hedefi seç
        secilen = None
        if hedef_id is not None:
            secilen = next((a for a in adaylar if a["id"] == hedef_id), None)
        if secilen is None and merkez is not None and adaylar:
            px, py = (kf.transitionMatrix @ kf.statePost).ravel()[:2]

            def uzaklik(a):
                return np.hypot(a["merkez"][0] - px, a["merkez"][1] - py)

            yakin = min(adaylar, key=uzaklik)
            if uzaklik(yakin) < 150:
                secilen = yakin
        if secilen is None and merkez is None and adaylar:
            secilen = max(adaylar, key=lambda a: a["guven"])

        # YOLO kaçırdıysa hareketten bul
        gri_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        hareketten = False
        if secilen:
            hareket_say = 0
        elif (merkez is not None and onceki_gri is not None
              and hareket_say < HAREKET_SINIR):
            tahmin = (kf.transitionMatrix @ kf.statePost).ravel()[:2]
            k = hareket_bul(onceki_gri, gri_kare, tahmin)
            if k:
                secilen = {"kutu": k, "id": hedef_id, "guven": 0.0,
                           "merkez": ((k[0] + k[2]) // 2, (k[1] + k[3]) // 2)}
                hareket_say += 1
                hareket_toplam += 1
                hareketten = True
        onceki_gri = gri_kare

        # takip / tahmin / arama
        nokta = None
        if secilen:
            cx, cy = secilen["merkez"]
            merkez, hedef_id, kayip = (cx, cy), secilen["id"], 0
            if not kf_hazir:
                kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
                kf.errorCovPost = np.eye(4, dtype=np.float32)
                kf_hazir = True
            else:
                kf.predict()
                kf.correct(np.array([[cx], [cy]], np.float32))
            nokta, durum, renk = merkez, "TAKIP", (0, 255, 0)
            if hareketten:
                durum, renk = "HAREKET", (255, 255, 0)
        elif merkez is not None and kayip < TAHMIN_KARE:
            kayip += 1
            kf.predict()
            px, py = kf.statePost.ravel()[:2]
            nokta = (int(min(max(px, 0), w - 1)), int(min(max(py, 0), h - 1)))
            durum, renk = f"TAHMIN {kayip}/{TAHMIN_KARE}", (0, 165, 255)
        else:
            hedef_id, merkez, kayip, kf_hazir = None, None, 0, False
            bekleyen.clear()
            durum, renk = "ARANIYOR", (0, 0, 255)

        # tahmin hatası (yalnızca YOLO ölçümleriyle)
        eski = bekleyen.pop(kare_no, None)
        if eski and secilen and not hareketten:
            gercek = np.array(secilen["merkez"])
            hata_t.append(np.linalg.norm(gercek - eski[0]))
            hata_s.append(np.linalg.norm(gercek - eski[1]))

        gelecek = None
        if kf_hazir:
            x, y, vx, vy = kf.statePost.ravel()
            simdiki = (int(x), int(y))
            gelecek = (int(x + vx * ILERI), int(y + vy * ILERI))
            if secilen:
                bekleyen[kare_no + ILERI] = (np.array(gelecek), np.array(merkez))

        if not GOSTER:
            continue

        # çizim
        cizim = kare.copy()
        if nokta:
            cx, cy = nokta
            ya, yb, xa, xb = sinirlar(cx, cy, w, h, 3)
            gri = cv2.cvtColor(kare[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
            cizim[ya:yb, xa:xb] = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
            ya, yb, xa, xb = sinirlar(cx, cy, w, h, 24)
            parca = cizim[ya:yb, xa:xb].copy()
            sari = np.full_like(parca, (0, 255, 255))
            cizim[ya:yb, xa:xb] = cv2.addWeighted(sari, 0.4, parca, 0.6, 0)

        katman = cizim.copy()
        izgara(katman, 24, (0, 0, 255), 1)
        izgara(katman, 3, (255, 0, 0), 2)
        cizim = cv2.addWeighted(katman, 0.5, cizim, 0.5, 0)
        cv2.drawMarker(cizim, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        if secilen:
            x1, y1, x2, y2 = secilen["kutu"]
            cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, 2)
        if nokta:
            cv2.line(cizim, (w // 2, h // 2), nokta, (0, 255, 255), 2)
        if gelecek:
            cv2.arrowedLine(cizim, simdiki, gelecek, (255, 0, 255), 2)

        cv2.putText(cizim, f"[{sira}/{toplam}] {yol.name}  {durum}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, renk, 2)
        cv2.imshow("Test", cizim)
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("n"):         # sonraki video
            break
        if tus == ord("q"):         # tamamen çık
            cik = True
            break

    cap.release()
    return {"video": yol.name, "tur": yol.stem.split("_")[1],
            "kare": kare_no, "tespit": tespit, "hareket": hareket_toplam,
            "sure": time.time() - basla, "hata_t": hata_t, "hata_s": hata_s}, cik


videolar = sorted(KLASOR.glob("*.mp4"))
if not videolar:
    raise SystemExit("Video bulunamadı, KLASOR yolunu kontrol et")

sonuclar = []
for i, yol in enumerate(videolar, 1):
    s, cik = video_test(yol, i, len(videolar))
    sonuclar.append(s)
    print(f"[{i}/{len(videolar)}] {s['video']}: "
          f"%{100 * s['tespit'] / max(s['kare'], 1):.1f} tespit, "
          f"hareketle {s['hareket']} kare")
    if cik:
        break
cv2.destroyAllWindows()

with open("sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
    yaz = csv.writer(f, delimiter=";")
    yaz.writerow(["video", "tur", "kare", "tespit_kare", "oran_%",
                  "hareket_kare", "tahmin_hatasi"])
    for s in sonuclar:
        yaz.writerow([s["video"], s["tur"], s["kare"], s["tespit"],
                      round(100 * s["tespit"] / max(s["kare"], 1), 1), s["hareket"],
                      round(float(np.mean(s["hata_t"])), 1) if s["hata_t"] else ""])

print("\n========== TOPLAM SONUÇ ==========")
for tur in sorted({s["tur"] for s in sonuclar}):
    secili = [s for s in sonuclar if s["tur"] == tur]
    kare = sum(s["kare"] for s in secili)
    tespit = sum(s["tespit"] for s in secili)
    hareket = sum(s["hareket"] for s in secili)
    anlam = "drone tespit oranı" if tur == "DRONE" else "yanlış alarm oranı"
    print(f"{tur:12s} {len(secili):3d} video  {kare:7d} kare  "
          f"%{100 * tespit / max(kare, 1):.1f} ({anlam})  hareketle: {hareket} kare")

hata_t = [e for s in sonuclar if s["tur"] == "DRONE" for e in s["hata_t"]]
hata_s = [e for s in sonuclar if s["tur"] == "DRONE" for e in s["hata_s"]]
if hata_t:
    print(f"\nDrone tahmin hatası: {np.mean(hata_t):.1f} piksel")
    print(f"Tahminsiz hata:      {np.mean(hata_s):.1f} piksel")

toplam_kare = sum(s["kare"] for s in sonuclar)
toplam_sure = sum(s["sure"] for s in sonuclar)
print(f"Ortalama FPS: {toplam_kare / max(toplam_sure, 1e-6):.1f}")