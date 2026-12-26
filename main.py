import cv2
from ultralytics import YOLO

VIDEO = "data.mp4"   # kendi video adını yaz
model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise SystemExit("Video açılamadı, dosya adını kontrol et")

while True:
    ok, kare = cap.read()
    if not ok:
        break
    h, w = kare.shape[:2]
    kutular = model.predict(kare, conf=0.25, verbose=False)[0].boxes

    if len(kutular):
        kutu = max(kutular, key=lambda b: float(b.conf[0]))
        x1, y1, x2, y2 = map(int, kutu.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        ex = int((cx - w / 2) / (w / 2) * 1000)
        ey = int((cy - h / 2) / (h / 2) * 1000)
        cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.line(kare, (w // 2, h // 2), (cx, cy), (0, 255, 255), 2)
        cv2.putText(kare, f"{ex},{ey}  {float(kutu.conf[0]):.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    for i in (1, 2):
        cv2.line(kare, (0, i * h // 3), (w, i * h // 3), (255, 0, 0), 1)
        cv2.line(kare, (i * w // 3, 0), (i * w // 3, h), (255, 0, 0), 1)

    goster = cv2.resize(kare, (960, int(960 * h / w)))
    cv2.imshow("Test", goster)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()