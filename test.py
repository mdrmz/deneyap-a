import cv2
from ultralytics import YOLO

VIDEO = "data.mp4"
model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise SystemExit("Video açılamadı, dosya adını kontrol et")


def izgara(resim, n, renk, kalinlik):
    h, w = resim.shape[:2]
    for i in range(1, n):
        y, x = i * h // n, i * w // n
        cv2.line(resim, (0, y), (w, y), renk, kalinlik)
        cv2.line(resim, (x, 0), (x, h), renk, kalinlik)


def sinirlar(cx, cy, w, h, n):
    s, k = min(cy * n // h, n - 1), min(cx * n // w, n - 1)
    return s, k, s * h // n, (s + 1) * h // n, k * w // n, (k + 1) * w // n


while True:
    ok, kare = cap.read()
    if not ok:
        break
    kare = cv2.resize(kare, (960, int(960 * kare.shape[0] / kare.shape[1])))
    h, w = kare.shape[:2]
    kutular = model.predict(kare, conf=0.25, verbose=False)[0].boxes
    cizim = kare.copy()
    hedef = None

    if len(kutular):
        kutu = max(kutular, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = map(int, kutu.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        hedef = (x1, y1, x2, y2, cx, cy, float(kutu.conf[0]))

        # büyük hücre siyah beyaz
        s1, k1, ya, yb, xa, xb = sinirlar(cx, cy, w, h, 3)
        gri = cv2.cvtColor(kare[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
        cizim[ya:yb, xa:xb] = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)

        # küçük hücre sarı
        s2, k2, ya, yb, xa, xb = sinirlar(cx, cy, w, h, 24)
        parca = cizim[ya:yb, xa:xb].copy()
        sari = parca.copy()
        sari[:] = (0, 255, 255)
        cizim[ya:yb, xa:xb] = cv2.addWeighted(sari, 0.4, parca, 0.6, 0)

    # yarı saydam ızgaralar
    katman = cizim.copy()
    izgara(katman, 24, (0, 0, 255), 1)   # kırmızı
    izgara(katman, 3, (255, 0, 0), 2)    # mavi
    cizim = cv2.addWeighted(katman, 0.5, cizim, 0.5, 0)

    cv2.drawMarker(cizim, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

    if hedef:
        x1, y1, x2, y2, cx, cy, guven = hedef
        ex = int((cx - w / 2) / (w / 2) * 1000)
        ey = int((cy - h / 2) / (h / 2) * 1000)
        cv2.rectangle(cizim, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.line(cizim, (w // 2, h // 2), (cx, cy), (0, 255, 255), 2)
        yazilar = [f"komut: {ex},{ey}  guven: {guven:.2f}",
                   f"3x3: matris[{s1}][{k1}]",
                   f"24x24: matris[{s2}][{k2}]"]
    else:
        yazilar = ["drone yok"]

    for i, yazi in enumerate(yazilar):
        cv2.putText(cizim, yazi, (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Test", cizim)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()