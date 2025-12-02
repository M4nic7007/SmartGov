import cv2

print("A testar câmaras... (pressiona ESC para sair de cada janela)")

for i in range(5):   # testa índices 0 a 4
    cap = cv2.VideoCapture(i)
    
    if cap.isOpened():
        print(f"➡️  Câmara {i} encontrada! Abrindo janela...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow(f"Câmara {i}", frame)

            # ESC fecha a janela
            if cv2.waitKey(1) & 0xFF == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
    else:
        print(f"❌ Câmara {i} NÃO encontrada.")
