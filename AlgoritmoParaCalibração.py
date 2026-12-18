import cv2 as cv
import numpy as np

# ================= CONFIGURAÇÕES =================

CAMERA_ID = 0

LARGURA_FRAME = 1280
ALTURA_FRAME = 720

# Número de cantos internos do tabuleiro
# 10 colunas x 7 linhas de casas = 9 x 6 cantos internos
PADRAO = (9, 6)

TAMANHO_CASA_CM = 2.0

# =================================================


def calcular_escala(cantos):

    cantos = cantos.reshape(PADRAO[1], PADRAO[0], 2)

    # Distâncias horizontais
    dist_x = np.linalg.norm(
        cantos[:, 1:] - cantos[:, :-1],
        axis=2
    )

    # Distâncias verticais
    dist_y = np.linalg.norm(
        cantos[1:, :] - cantos[:-1, :],
        axis=2
    )

    px_casa_x = np.mean(dist_x)
    px_casa_y = np.mean(dist_y)

    # Desvio padrão
    desvio_x = np.std(dist_x)
    desvio_y = np.std(dist_y)

    # Pixels por centímetro
    escala_x = px_casa_x / TAMANHO_CASA_CM
    escala_y = px_casa_y / TAMANHO_CASA_CM

    return escala_x, escala_y, desvio_x, desvio_y


# ================= INICIALIZAÇÃO =================

camera = cv.VideoCapture(CAMERA_ID)

if not camera.isOpened():
    raise RuntimeError("Não foi possível abrir a câmera.")

camera.set(cv.CAP_PROP_FRAME_WIDTH, LARGURA_FRAME)
camera.set(cv.CAP_PROP_FRAME_HEIGHT, ALTURA_FRAME)
camera.set(cv.CAP_PROP_BUFFERSIZE, 1)

print("Câmera inicializada.")
print("Q: sair")

# =================================================

while True:

    ret, frame = camera.read()

    if not ret:
        print("Falha na captura.")
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    encontrado, cantos = cv.findChessboardCornersSB(
        gray,
        PADRAO,
        flags=cv.CALIB_CB_NORMALIZE_IMAGE
    )

    imagem = frame.copy()

    if encontrado:

        escala_x, escala_y, desvio_x, desvio_y = calcular_escala(cantos)

        # Desenhar cantos detectados
        cv.drawChessboardCorners(
            imagem,
            PADRAO,
            cantos,
            encontrado
        )

        # Informações
        px_x = escala_x * TAMANHO_CASA_CM
        px_y = escala_y * TAMANHO_CASA_CM

        cv.putText(
            imagem,
            f"Pixels/casa X: {px_x:.2f}",
            (20, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv.putText(
            imagem,
            f"Pixels/casa Y: {px_y:.2f}",
            (20, 65),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv.putText(
            imagem,
            f"Escala X: {escala_x:.4f} px/cm",
            (20, 100),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv.putText(
            imagem,
            f"Escala Y: {escala_y:.4f} px/cm",
            (20, 130),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv.putText(
            imagem,
            f"Desvio X: {desvio_x:.3f} px",
            (20, 165),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv.putText(
            imagem,
            f"Desvio Y: {desvio_y:.3f} px",
            (20, 195),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    else:

        cv.putText(
            imagem,
            "Tabuleiro nao detectado",
            (20, 40),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv.imshow("Calibracao da camera", imagem)

    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        break


camera.release()
cv.destroyAllWindows()