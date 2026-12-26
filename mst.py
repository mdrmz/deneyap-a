import cv2

cap = cv2.VideoCapture("data2.mp4")
if not cap.isOpened():
    raise SystemExit("Video açılamadı, dosya adını kontrol et")


def izgara(resim, n, renk, kalinlik):
    h, w = resim.shape[:2]
    for i in range(1, n):
        y, x = i * h // n, i * w // n
        cv2.line(resim, (0, y), (w, y), renk, kalinlik)
        cv2.line(resim, (x, 0), (x, h), renk, kalinlik)


while True:
    ret, kare = cap.read()
    if not ret:
        break

    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    _, siyah_beyaz = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cizim = cv2.cvtColor(siyah_beyaz, cv2.COLOR_GRAY2BGR)
    izgara(cizim, 25, (255, 0, 0), 1)   # mavi, sık
    izgara(cizim, 5, (0, 255, 0), 2)    # yeşil, seyrek

    cv2.imshow("Video", cizim)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()