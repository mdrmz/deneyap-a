import cv2
import numpy as np

VIDEO = 'data3.mp4'          # canlı kamera (video denemesi için "data4.mp4")
ESIK = 15          # küçük değer: daha hassas ama daha çok gürültü

cap = cv2.VideoCapture(VIDEO)
ok, kare = cap.read()
if not ok:
    raise SystemExit("Kamera/video açılamadı")

hedef, hiz, kayip, iz = None, np.zeros(2), 0, []
izler = []         # otomatik kilitlenme için aday hareketler


def tikla(olay, x, y, *_):
    global hedef, hiz, kayip, iz
    if olay == cv2.EVENT_LBUTTONDOWN:
        hedef, hiz, kayip, iz = np.array([x, y], float), np.zeros(2), 0, []


def hareketliler(eski, yeni):
    # kamera kaymasını telafi et
    n1 = cv2.goodFeaturesToTrack(eski, 300, 0.01, 8)
    if n1 is not None:
        n2, durum, _ = cv2.calcOpticalFlowPyrLK(eski, yeni, n1, None)
        iyi = durum.ravel() == 1
        if iyi.sum() >= 6:
            M, _ = cv2.estimateAffinePartial2D(n1[iyi], n2[iyi])
            if M is not None:
                eski = cv2.warpAffine(eski, M, (yeni.shape[1], yeni.shape[0]),
                                      borderMode=cv2.BORDER_REPLICATE)
    fark = cv2.absdiff(yeni, eski)
    _, maske = cv2.threshold(fark, ESIK, 255, cv2.THRESH_BINARY)
    maske = cv2.dilate(maske, None, iterations=2)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    noktalar = []
    for k in konturlar:
        x, y, w, h = cv2.boundingRect(k)
        if 4 <= w * h <= 2000:
            noktalar.append(np.array([x + w / 2, y + h / 2]))
    return noktalar


cv2.namedWindow("Takip", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Takip", tikla)
onceki = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)

while True:
    ok, kare = cap.read()
    if not ok:
        break
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)

    if hedef is not None:
        # kilitli hedefi takip et
        tahmin = hedef + hiz
        yaricap = min(30 + 8 * kayip, 120)
        adaylar = [p for p in hareketliler(onceki, gri)
                   if np.linalg.norm(p - tahmin) < yaricap]
        if adaylar:
            yeni = min(adaylar, key=lambda p: np.linalg.norm(p - tahmin))
            hiz = 0.7 * hiz + 0.3 * (yeni - hedef) / (kayip + 1)
            hedef, kayip = yeni, 0
            iz = (iz + [hedef.astype(int)])[-40:]
        else:
            kayip += 1
            if kayip > 30:
                hedef = None
    else:
        # düzenli hareket eden noktayı ara
        noktalar = hareketliler(onceki, gri)
        kalan = []
        for a in izler:
            tahmin = a["p"] + a["v"]
            yakin = min(noktalar, default=None,
                        key=lambda p: np.linalg.norm(p - tahmin))
            if yakin is not None and np.linalg.norm(yakin - tahmin) < 25:
                a["v"], a["p"] = yakin - a["p"], yakin
                a["say"], a["bos"] = a["say"] + 1, 0
                noktalar = [p for p in noktalar if p is not yakin]
            else:
                a["bos"] += 1
            if a["bos"] < 3:
                kalan.append(a)
        izler = kalan + [{"p": p, "v": np.zeros(2), "ilk": p, "say": 1, "bos": 0}
                         for p in noktalar[:50]]
        iyi = [a for a in izler
               if a["say"] >= 8 and np.linalg.norm(a["p"] - a["ilk"]) > 20]
        if iyi:
            a = max(iyi, key=lambda a: a["say"])
            hedef, hiz, kayip, iz = a["p"], a["v"], 0, []
            izler = []

    onceki = gri

    # çizim
    cizim = kare.copy()
    h, w = cizim.shape[:2]
    if hedef is not None:
        merkez = hedef + hiz * kayip
        x = int(np.clip(merkez[0], 0, w - 1))
        y = int(np.clip(merkez[1], 0, h - 1))

        # köşede büyütülmüş görüntü
        parca = kare[max(y - 30, 0):y + 30, max(x - 30, 0):x + 30]
        if parca.size and h >= 240 and w >= 240:
            cizim[0:240, w - 240:w] = cv2.resize(parca, (240, 240),
                                                 interpolation=cv2.INTER_NEAREST)

        renk = (0, 255, 0) if kayip == 0 else (0, 165, 255)
        cv2.rectangle(cizim, (x - 15, y - 15), (x + 15, y + 15), renk, 2)
        for p1, p2 in zip(iz, iz[1:]):
            cv2.line(cizim, tuple(map(int, p1)), tuple(map(int, p2)), (255, 0, 255), 1)
        cv2.putText(cizim, "KILITLI", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)
    else:
        cv2.putText(cizim, "ARANIYOR", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Takip", cizim)
    tus = cv2.waitKey(1 if VIDEO == 0 else 30) & 0xFF
    if tus == ord("q"):
        break
    if tus == ord("r"):          # kilidi bırak, yeniden ara
        hedef, izler = None, []

cap.release()
cv2.destroyAllWindows()