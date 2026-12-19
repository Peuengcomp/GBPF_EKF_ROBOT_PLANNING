import cv2 as cv
import numpy as np
import math as mt
from matplotlib.path import Path as MplPath
import time
import serial
import serial.tools.list_ports

CAMERA_ID = 0
PORTA_SERIAL = "/dev/ttyUSB0"
BAUD_SERIAL = 57600

# Dimensões físicas da mesa em centímetros
LARGURA_MESA = 120.0
COMPRIMENTO_MESA = 250.0

MIN_AREA = 400
EPSILON_FACTOR = 0.02

# Parâmetros do algoritmo GBPF
R_MIN = 12
BIAS = 0.25
MAX_ITER = 6000
PASSO_VALIDACAO = 0.5

# Raio de exclusão ao redor do robô para ignorar obstáculos falsos
RAIO_EXCLUSAO_ROBO = 16.0

TIMEOUT_S = 1.0
RESPONSE_TIMEOUT_S = 2.0
START_GRACE_S = 2.5

STATE_NAMES = {0: "GIRAR", 1: "ANDAR", 2: "DONE"}

amarelo = (0, 255, 255)
azul = (255, 0, 0)
verde = (0, 255, 0)
laranja = (0, 165, 255)
magenta = (255, 0, 255)
vermelho = (0, 0, 255)
roxo = (128, 0, 128)
ciano = (255, 255, 0)
cinza = (128, 128, 128)
branco = (255, 255, 255)

# Faixas HSV para isolar o marcador vermelho vivo do robô
LOWER_RED1 = np.array([0, 120, 70])
UPPER_RED1 = np.array([10, 255, 255])
LOWER_RED2 = np.array([170, 120, 70])
UPPER_RED2 = np.array([180, 255, 255])
AREA_MIN_MARCADOR = 200

def list_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("Nenhuma porta serial encontrada.")
        return
    print("Portas disponíveis:")
    for p in ports:
        print(f"  {p.device:20s}  {p.description}")

def connect(port=PORTA_SERIAL, baud=BAUD_SERIAL):
    ser = serial.Serial(port, baud, timeout=TIMEOUT_S)
    time.sleep(1.5)
    ser.reset_input_buffer()
    return ser

def send(ser, cmd):
    ser.write(f"<{cmd}>\n".encode("ascii"))
    ser.flush()

def read_response(ser, timeout=RESPONSE_TIMEOUT_S):
    t0 = time.time()
    buf = bytearray()
    while time.time() - t0 < timeout:
        b = ser.read(1)
        if not b:
            continue
        buf += b
        if b == b"\n":
            line = buf.decode("ascii", errors="replace").strip()
            if line.startswith("<") and line.endswith(">"):
                return line
            buf = bytearray()
    return None

def cmd_and_wait(ser, cmd, timeout=RESPONSE_TIMEOUT_S):
    send(ser, cmd)
    return read_response(ser, timeout)

def set_pose(ser, x, y, th):
    return cmd_and_wait(ser, f"O,{x:.3f},{y:.3f},{th:.1f}")

def goto(ser, x, y, th):
    return cmd_and_wait(ser, f"G,{x:.3f},{y:.3f},{th:.1f}")

def get_telemetry(ser, timeout=RESPONSE_TIMEOUT_S):
    resp = cmd_and_wait(ser, "T", timeout)
    if resp is None or not resp.startswith("<T,"):
        return None
    body = resp[3:-1]
    parts = body.split(",")
    if len(parts) != 7:
        return None
    try:
        return {
            "x":      float(parts[0]),
            "y":      float(parts[1]),
            "th_deg": float(parts[2]),
            "wp":     int(parts[3]),
            "state":  int(parts[4]),
            "v":      float(parts[5]),
            "w_deg":  float(parts[6]),
        }
    except ValueError:
        return None

def set_waypoints(ser, pts):
    if len(pts) == 0:
        return cmd_and_wait(ser, "C")
    
    # Limpa a lista anterior de waypoints no firmware
    resp = cmd_and_wait(ser, "C")
    if resp != "<OK>":
        print(f"Falha ao limpar waypoints: {resp}")
        return resp

    # Converte centímetros para metros e radianos para graus
    vetor = np.asarray(pts, dtype=float).copy()
    vetor[:, 0:2] /= 100.0
    vetor[:, 2] = np.degrees(vetor[:, 2])

    # Adiciona cada waypoint individualmente via comando A
    for i, (x, y, th) in enumerate(vetor):
        comando = f"A,{x:.3f},{y:.3f},{th:.1f}"
        resp = cmd_and_wait(ser, comando)
        print(f"Waypoint {i + 1}/{len(vetor)}: {resp}")
        if resp != "<OK>":
            print(f"Falha ao adicionar waypoint {i + 1}.")
            return resp

    return "<OK>"

def start_mission(ser, pts, poll_s=0.5, timeout_s=120.0):
    resp = set_waypoints(ser, pts)
    if resp is None or not resp.startswith("<OK"):
        return False, f"falha ao enviar waypoints: {resp}"
    resp = cmd_and_wait(ser, "R")
    if resp is None or resp != "<OK>":
        return False, f"falha ao iniciar: {resp}"
    time.sleep(START_GRACE_S)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        t = get_telemetry(ser)
        if t is not None and t["state"] == 2:
            return True, "missão concluída"
        time.sleep(poll_s)
    return False, "timeout de monitoramento"

class Bolha:
    def __init__(self, center, radius, parent=None):
        self.c = np.asarray(center, dtype=float)
        self.r = float(radius)
        self.parent = parent

def classificarForma(contorno, approx):
    vertices = len(approx)
    area = cv.contourArea(contorno)
    perimetro = cv.arcLength(contorno, True)
    circularidade = 4 * mt.pi * area / (perimetro ** 2) if perimetro > 0 else 0
    if vertices > 8 and circularidade > 0.85:
        return "circulo", amarelo
    if vertices == 3:
        return "triangulo", azul
    if vertices == 4:
        x, y, w, h = cv.boundingRect(approx)
        prop = w / h if h > 0 else 0
        if 0.90 <= prop <= 1.10:
            return "quadrado", verde
        return "retangulo", laranja
    if vertices == 5:
        return "pentagono", magenta
    if vertices == 6:
        return "hexagono", vermelho
    if vertices == 7:
        return "heptagono", roxo
    if vertices == 8:
        return "octogono", ciano
    return f"poligono({vertices})", cinza

def detectar_marcador_vermelho(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER_RED1, UPPER_RED1) | cv.inRange(hsv, LOWER_RED2, UPPER_RED2)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contornos, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    melhor = None
    melhor_area = AREA_MIN_MARCADOR
    for cnt in contornos:
        area = cv.contourArea(cnt)
        if area < melhor_area:
            continue
        melhor = cnt
        melhor_area = area
    if melhor is None:
        return None, None
    M = cv.moments(melhor)
    if M["m00"] == 0:
        return None, None
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    return np.array([cx, cy], dtype=float), melhor

def detectar_obstaculos(frame, robo_px, escala_x, escala_y):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
    # Isola apenas regiões muito escuras para evitar falsos positivos
    _, mask_escura = cv.threshold(gray, 70, 255, cv.THRESH_BINARY_INV)
    
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges_canny = cv.Canny(blur, 40, 120)
    
    # Aplica as bordas apenas dentro das regiões escuras
    edges_obstaculos = edges_canny
    
    kernel_dilate = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    edges_dilatadas = cv.dilate(edges_obstaculos, kernel_dilate, iterations=1)
    kernel_fechamento = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    edges_fechadas = cv.morphologyEx(edges_dilatadas, cv.MORPH_CLOSE, kernel_fechamento, iterations=2)
    
    contornos, _ = cv.findContours(edges_fechadas.copy(), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    contornos_validos = [cnt for cnt in contornos if cv.contourArea(cnt) >= MIN_AREA and len(cnt) >= 3]
    
    contorno_arena = None
    mascara_arena = np.zeros(gray.shape, dtype=np.uint8)
    if contornos_validos:
        contorno_arena = max(contornos_validos, key=cv.contourArea)
        cv.drawContours(mascara_arena, [contorno_arena], -1, 255, thickness=cv.FILLED)
        
    deteccoes = []
    area_arena = cv.contourArea(contorno_arena) if contorno_arena is not None else float("inf")
    
    for cnt in contornos_validos:
        area = cv.contourArea(cnt)
        if contorno_arena is not None and cnt is contorno_arena:
            continue
        if area >= 0.85 * area_arena:
            continue
            
        peri = cv.arcLength(cnt, True)
        if peri <= 0:
            continue
            
        approx = cv.approxPolyDP(cnt, EPSILON_FACTOR * peri, True)
        if len(approx) < 3 or len(approx) > 12:
            continue
            
        M = cv.moments(cnt)
        if M["m00"] == 0:
            continue
            
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        
        # Remove obstáculos que estão dentro do raio de exclusão do robô
        if robo_px is not None:
            dist_robo = np.linalg.norm(np.array([cx, cy]) - robo_px)
            raio_exclusao_px = RAIO_EXCLUSAO_ROBO / min(escala_x, escala_y)
            if dist_robo < raio_exclusao_px:
                # Preenche a área do robô na máscara para não gerar buraco na arena
                cv.drawContours(mascara_arena, [cnt], -1, 255, thickness=cv.FILLED)
                continue
                
        nome, cor = classificarForma(cnt, approx)
        hull = cv.convexHull(approx).reshape(-1, 2)
        deteccoes.append({
            "approx": hull.astype(float),
            "centroide": np.array([cx, cy], dtype=float),
            "nome": nome,
            "cor": cor,
            "contorno": cnt,
            "area": area
        })
        
    for d in deteccoes:
        cv.drawContours(mascara_arena, [d["contorno"]], -1, 0, thickness=cv.FILLED)
        
    return deteccoes, edges_fechadas, mascara_arena, contorno_arena, edges_canny

def pixel_para_mapa(ponto_px, robo_px, escala_x, escala_y):
    u, v = ponto_px
    ur, vr = robo_px
    # Eixo X positivo para frente do robô e Y positivo para a esquerda
    x = (u - ur) * escala_x
    y = (vr - v) * escala_y
    return np.array([x, y], dtype=float)

def poligono_para_mapa(poly_px, robo_px, escala_x, escala_y):
    return np.array([pixel_para_mapa(p, robo_px, escala_x, escala_y) for p in poly_px])

def ponto_na_arena(pt, mascara_arena, robo_px, escala_x, escala_y):
    x, y = pt
    ur, vr = robo_px
    u = int(round(ur + x / escala_x))
    v = int(round(vr - y / escala_y))
    altura, largura = mascara_arena.shape[:2]
    if u < 0 or u >= largura or v < 0 or v >= altura:
        return False
    return mascara_arena[v, u] > 0

def ponto_no_poligono(pt, poly):
    return MplPath(poly).contains_point(pt)

def dist_ponto_a_segmento(p, a, b):
    ab = b - a
    den = np.dot(ab, ab)
    if den < 1e-12:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / den, 0.0, 1.0)
    proj = a + t * ab
    return np.linalg.norm(p - proj)

def dist_ponto_a_poli(pt, poly):
    if ponto_no_poligono(pt, poly):
        return 0.0
    return min(dist_ponto_a_segmento(pt, poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))

def ponto_livre(pt, obstaculos):
    for poly in obstaculos:
        if ponto_no_poligono(pt, poly):
            return False
        if dist_ponto_a_poli(pt, poly) < 1e-8:
            return False
    return True

def nos_limites(pt, limites):
    xmin, xmax, ymin, ymax = limites
    return xmin <= pt[0] <= xmax and ymin <= pt[1] <= ymax

def autorizacao(pt, obstaculos, limites):
    xmin, xmax, ymin, ymax = limites
    d_limite = min(pt[0] - xmin, xmax - pt[0], pt[1] - ymin, ymax - pt[1])
    d_obstaculos = min([dist_ponto_a_poli(pt, poly) for poly in obstaculos], default=np.inf)
    return min(d_limite, d_obstaculos)

def segmento_livre(a, b, obstaculos, limites, mascara_arena=None, robo_px=None, escala_x=None, escala_y=None):
    comprimento = np.linalg.norm(b - a)
    n = max(2, int(np.ceil(comprimento / PASSO_VALIDACAO)) + 1)
    for t in np.linspace(0, 1, n):
        p = a + t * (b - a)
        if not nos_limites(p, limites):
            return False
        if not ponto_livre(p, obstaculos):
            return False
        if mascara_arena is not None:
            if not ponto_na_arena(p, mascara_arena, robo_px, escala_x, escala_y):
                return False
    return True

def bolha_mais_proxima(qaux, espuma):
    distancias = [np.linalg.norm(b.c - qaux) for b in espuma]
    return int(np.argmin(distancias))

def ponto_mais_proximo_na_superficie(qaux, bolha):
    direcao = qaux - bolha.c
    norma = np.linalg.norm(direcao)
    if norma < 1e-9:
        direcao = np.random.normal(size=2)
        norma = np.linalg.norm(direcao)
    direcao = direcao / norma
    return bolha.c + bolha.r * direcao

def extrair_rosario(espuma, indice_destino, destino):
    corrente = []
    indice = indice_destino
    while indice is not None:
        corrente.append(espuma[indice].c.copy())
        indice = espuma[indice].parent
    corrente.reverse()
    corrente.append(np.asarray(destino, dtype=float))
    return np.asarray(corrente)

def gbpf(inicio, destino, obstaculos, limites, mascara_arena=None, robo_px=None, escala_x=None, escala_y=None):
    inicio = np.asarray(inicio, dtype=float)
    destino = np.asarray(destino, dtype=float)
    if not nos_limites(inicio, limites) or not ponto_livre(inicio, obstaculos):
        return None, "Posição inicial inválida", []
    if not nos_limites(destino, limites) or not ponto_livre(destino, obstaculos):
        return None, "Posição de destino inválida", []
    if mascara_arena is not None:
        if not ponto_na_arena(inicio, mascara_arena, robo_px, escala_x, escala_y):
            return None, "Posição inicial fora da arena", []
        if not ponto_na_arena(destino, mascara_arena, robo_px, escala_x, escala_y):
            return None, "Posição de destino fora da arena", []
    r0 = autorizacao(inicio, obstaculos, limites)
    if r0 < R_MIN:
        return None, "Raio mínimo inicial inválido", []
    espuma = [Bolha(inicio, r0, None)]
    for _ in range(MAX_ITER):
        if np.random.random() < BIAS:
            qaux = destino.copy()
        else:
            xmin, xmax, ymin, ymax = limites
            qaux = np.array([np.random.uniform(xmin, xmax), np.random.uniform(ymin, ymax)])
        id_pai = bolha_mais_proxima(qaux, espuma)
        pai = espuma[id_pai]
        qc = ponto_mais_proximo_na_superficie(qaux, pai)
        if not nos_limites(qc, limites) or not ponto_livre(qc, obstaculos):
            continue
        if mascara_arena is not None:
            if not ponto_na_arena(qc, mascara_arena, robo_px, escala_x, escala_y):
                continue
        ri = autorizacao(qc, obstaculos, limites)
        if ri < R_MIN:
            continue
        if not segmento_livre(pai.c, qc, obstaculos, limites, mascara_arena, robo_px, escala_x, escala_y):
            continue
        id_filho = len(espuma)
        espuma.append(Bolha(qc, ri, id_pai))
        if np.linalg.norm(qc - destino) <= ri:
            if segmento_livre(qc, destino, obstaculos, limites, mascara_arena, robo_px, escala_x, escala_y):
                caminho = extrair_rosario(espuma, id_filho, destino)
                return caminho, "Sucesso", espuma
    return None, "Limite de iterações atingido", espuma

def caminho_para_poses(caminho):
    if caminho is None or len(caminho) < 2:
        return np.empty((0, 3))
    poses = []
    for i in range(len(caminho)):
        x, y = caminho[i]
        if i < len(caminho) - 1:
            delta = caminho[i + 1] - caminho[i]
        else:
            delta = caminho[i] - caminho[i - 1]
        theta = np.arctan2(delta[1], delta[0])
        poses.append([x, y, theta])
    poses[0][2] = 0.0
    return np.asarray(poses)

def desenhar_plano_overlay(imagem, caminho, bolhas, obstaculos, inicio, destino, robo_px, escala_x, escala_y):
    if caminho is None:
        return
    altura, largura = imagem.shape[:2]
    # Utiliza a menor escala para evitar distorção geométrica
    escala = min(escala_x, escala_y)
    ur, vr = robo_px

    def para_px(p):
        u = int(round(ur + p[0] / escala))
        v = int(round(vr - p[1] / escala))
        return u, v

    overlay = np.zeros_like(imagem)
    for b in bolhas:
        centro = para_px(b.c)
        raio_px = max(1, int(round(b.r / escala)))
        cv.circle(overlay, centro, raio_px, ciano, 1)
    for poly in obstaculos:
        pts = np.array([para_px(p) for p in poly], dtype=np.int32)
        if len(pts) >= 3:
            cv.fillPoly(overlay, [pts], vermelho)
    pts_caminho = np.array([para_px(p) for p in caminho], dtype=np.int32)
    if len(pts_caminho) >= 2:
        cv.polylines(overlay, [pts_caminho], False, verde, 2)
    cv.circle(overlay, para_px(inicio), 6, azul, -1)
    cv.circle(overlay, para_px(destino), 6, amarelo, -1)
    alpha = 0.5
    mask = np.any(overlay > 0, axis=2).astype(np.uint8) * 255
    mask = cv.dilate(mask, np.ones((3, 3), np.uint8))
    mask_3 = cv.merge([mask, mask, mask]).astype(np.float32) / 255.0
    imagem[:] = (overlay.astype(np.float32) * mask_3 +
                 imagem.astype(np.float32) * (1 - mask_3) * alpha +
                 imagem.astype(np.float32) * (1 - alpha)).astype(np.uint8)

ser = None
primeira_execucao = True
pose_atual = (0.0, 0.0, 0.0)

robo_px = None
objetivo_px = None
marcador_px = None
marcador_contorno = None

ultimo_caminho = None
ultimas_bolhas = None
ultimos_obstaculos = None
ultimo_inicio = None
ultimo_destino = None

def mouse_callback(evento, x, y, flags, parametros):
    global robo_px, objetivo_px
    if evento != cv.EVENT_LBUTTONDOWN:
        return
    
    # Se o marcador está sendo detectado, o clique define apenas o destino
    if marcador_px is not None:
        objetivo_px = np.array([x, y], dtype=float)
        print(f"Destino selecionado: ({x}, {y})")
        return
        
    # Fallback manual se o marcador não for detectado
    if robo_px is None:
        robo_px = np.array([x, y], dtype=float)
        print(f"Posição inicial do robô definida manualmente: ({x}, {y})")
    else:
        objetivo_px = np.array([x, y], dtype=float)
        print(f"Destino selecionado: ({x}, {y})")

def inicializar_robo():
    global ser, primeira_execucao, pose_atual
    try:
        ser = connect(PORTA_SERIAL, BAUD_SERIAL)
        print(f"Conectado em {PORTA_SERIAL} @ {BAUD_SERIAL}.")
    except (serial.SerialException, OSError) as e:
        print(f"Falha ao abrir serial: {e}")
        return False
    resp = set_pose(ser, 0.0, 0.0, 0.0)
    print("Resposta ao <O,0,0,0>:", resp)
    if resp is None or not resp.startswith("<OK"):
        print("Firmware não confirmou a pose. Abortando.")
        return False
    resp = goto(ser, 0.0, 0.0, 0.0)
    print("Resposta ao <G,0,0,0>:", resp)
    if resp is None:
        print("Sem resposta ao <G,0,0,0>. Abortando.")
        return False
    primeira_execucao = False
    pose_atual = (0.0, 0.0, 0.0)
    return True

def ler_pose_atual():
    global pose_atual
    if ser is None:
        return pose_atual
    t = get_telemetry(ser)
    if t is None:
        return pose_atual
    pose_atual = (t["x"], t["y"], t["th_deg"])
    return pose_atual

def EKF(M_anterior, Covariancia_anterior, u_atual, z_atual, c_atual, mapa, dt):

    # Rúidos associados a velocidade linear e angular
    alpha1 = 0.1
    alpha2 = 0.1
    alpha3 = 0.1
    alpha4 = 0.1

    # Ruidos associados aos sensores
    sigma_r = 0.1
    sigma_phi = 0.05
    sigma_s = 0.05


    # Estado anterior: [x, y, theta]
    x = M_anterior[0]
    y = M_anterior[1]
    theta = M_anterior[2]

    # Comandos de controle
    v = u_atual[0]       # Velocidade linear
    omega = u_atual[1]   # Velocidade angular

    # Matriz Jacobiana Gt
    G = np.array([
        [1, 0, -(v/omega)*np.cos(theta) + (v/omega)*np.cos(theta + omega*dt)],
        [0, 1, -(v/omega)*np.sin(theta) + (v/omega)*np.sin(theta + omega*dt)],
        [0, 0, 1]
    ])

    V = np.array([
    [
        (-np.sin(theta) + np.sin(theta + omega*dt)) / omega,
        v*(np.sin(theta) - np.sin(theta + omega*dt)) / omega**2
        + v*np.cos(theta + omega*dt)*dt / omega
    ],
    [
        (np.cos(theta) - np.cos(theta + omega*dt)) / omega,
        -v*(np.cos(theta) - np.cos(theta + omega*dt)) / omega**2
        + v*np.sin(theta + omega*dt)*dt / omega
    ],
    [
        0,
        dt
    ]])

    M = np.array([
    [(alpha1)*v**2 + alpha2*omega**2, 0],
    [0, alpha3*v**2 + alpha4*omega**2]
    ])

    M_previsto = M_anterior + np.array([
        -v/omega * np.sin(theta) + v/omega * np.sin(theta + omega*dt),
        v/omega * np.cos(theta) - v/omega * np.cos(theta + omega*dt),
        omega*dt
    ])

    Covariancia_prevista = (G @ Covariancia_anterior @ G.T + V @ M @ V.T)

    Q = np.array([
    [sigma_r**2, 0, 0],
    [0, sigma_phi**2, 0],
    [0, 0, sigma_s**2]])

    Covariancia_atual = Covariancia_prevista.copy()

    pzt = 1.0

    for i, zi in enumerate(z_atual):

        j = c_atual[i]

        dx = mapa[j][0] - M_previsto[0]
        dy = mapa[j][1] - M_previsto[1]

        q = dx**2 + dy**2

        z_previsto = np.array([
            np.sqrt(q),
            np.arctan2(dy,dx) - M_previsto[2],
            mapa[j][2]
        ])

        H = np.array([
            [-dx/np.sqrt(q), -dy/np.sqrt(q), 0],
            [dy/q, -dx/q, -1],
            [0, 0, 0]
        ])

        S = H @ Covariancia_atual @ H.T + Q

        K = Covariancia_atual @ H.T @ np.linalg.inv(S)

        erro = zi - z_previsto

        erro[1] = (erro[1] + np.pi) % (2*np.pi) - np.pi

        pzt *= (1 / np.sqrt((2*np.pi)**3 * np.linalg.det(S))) * np.exp(-0.5 * erro.T @ np.linalg.inv(S) @ erro)

        M_previsto = M_previsto + K @ erro

        Covariancia_atual = (np.eye(3) - K @ H) @ Covariancia_atual

    M_final = M_previsto.copy()
    Covariancia_final = Covariancia_atual.copy()

    return M_final, Covariancia_final, pzt


if not inicializar_robo():
    raise SystemExit("Inicialização do robô falhou; câmera não será aberta.")

camera = cv.VideoCapture(CAMERA_ID)
if not camera.isOpened():
    raise RuntimeError("Não foi possível abrir a câmera. Verifique CAMERA_ID.")

camera.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv.CAP_PROP_BUFFERSIZE, 1)

cv.namedWindow("Camera", cv.WINDOW_NORMAL)
cv.namedWindow("Bordas Canny", cv.WINDOW_NORMAL)
cv.namedWindow("Bordas fechadas", cv.WINDOW_NORMAL)
cv.namedWindow("Regiao navegavel", cv.WINDOW_NORMAL)
cv.setMouseCallback("Camera", mouse_callback)

print("Clique para definir o destino, ou clique duas vezes se o robô não for detectado.")
print("P: executar GBPF | C: limpar | Q: sair")

while True:
    ret, frame = camera.read()
    if not ret:
        print("Falha na captura.")
        break

    altura, largura = frame.shape[:2]
    # Calcula a escala real convertendo a resolução da imagem para a mesa física
    escala_x = 1.0 / 5.99  # cm/pixel
    escala_y = 1.0 / 5.83  # cm/pixel

    marcador_px, marcador_contorno = detectar_marcador_vermelho(frame)
    if marcador_px is not None:
        robo_px = marcador_px.copy()

    # A detecção de obstáculos agora ignora o interior do raio do robô
    if robo_px is not None:
        deteccoes, bordas_fechadas, mascara_arena, contorno_arena, bordas_canny = detectar_obstaculos(frame, robo_px, escala_x, escala_y)
    else:
        deteccoes, bordas_fechadas, mascara_arena, contorno_arena, bordas_canny = [], None, np.zeros((altura, largura), dtype=np.uint8), None, None

    imagem = frame.copy()

    if contorno_arena is not None:
        cv.drawContours(imagem, [contorno_arena], -1, amarelo, 3)

    for d in deteccoes:
        pts = np.round(d["approx"]).astype(np.int32)
        cv.polylines(imagem, [pts], True, d["cor"], 2)
        cx, cy = np.round(d["centroide"]).astype(int)
        cv.putText(imagem, d["nome"], (cx, cy), cv.FONT_HERSHEY_SIMPLEX, 0.5, d["cor"], 2)

    if marcador_px is not None:
        cv.circle(imagem, tuple(np.round(marcador_px).astype(int)), 8, verde, -1)
        cv.putText(imagem, "ROBO", (int(marcador_px[0]) + 10, int(marcador_px[1])), cv.FONT_HERSHEY_SIMPLEX, 0.5, verde, 2)
    elif robo_px is not None:
        cv.circle(imagem, tuple(np.round(robo_px).astype(int)), 7, verde, -1)
        cv.putText(imagem, "ROBO (manual)", (int(robo_px[0]) + 10, int(robo_px[1])), cv.FONT_HERSHEY_SIMPLEX, 0.5, verde, 2)

    if objetivo_px is not None:
        cv.circle(imagem, tuple(np.round(objetivo_px).astype(int)), 7, vermelho, -1)

    cv.putText(imagem, "Clique: destino | P: GBPF | C: limpar | Q: sair", (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, branco, 2)

    cv.imshow("Camera", imagem)
    if bordas_canny is not None:
        cv.imshow("Bordas Canny", bordas_canny)
    if bordas_fechadas is not None:
        cv.imshow("Bordas fechadas", bordas_fechadas)
    cv.imshow("Regiao navegavel", mascara_arena)

    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("c"):
        robo_px = None
        objetivo_px = None
        ultimo_caminho = None
        ultimas_bolhas = None
        ultimos_obstaculos = None

        cv.destroyWindow("Plano GBPF")
    elif key == ord("p"):
        if robo_px is None or objetivo_px is None:
            print("Selecione o robô (ou aguarde a detecção) e o objetivo.")
            continue

        frame_capturado = frame.copy()
        marc_capt, marc_cont_capt = detectar_marcador_vermelho(frame_capturado)
        if marc_capt is not None:
            robo_px_uso = marc_capt
        else:
            robo_px_uso = robo_px

        # A exclusão do robô da lista de obstáculos já ocorre dentro da função
        deteccoes_capturadas, _, mascara_arena_capturada, _, _ = detectar_obstaculos(frame_capturado, robo_px_uso, escala_x, escala_y)

        if not primeira_execucao:
            ler_pose_atual()

        inicio = np.array([0.0, 0.0])
        destino = pixel_para_mapa(objetivo_px, robo_px_uso, escala_x, escala_y)

        obstaculos = [poligono_para_mapa(d["approx"], robo_px_uso, escala_x, escala_y) for d in deteccoes_capturadas]

        xmin = -robo_px_uso[0] * escala_x
        xmax = (largura - robo_px_uso[0]) * escala_x
        ymin = -(altura - robo_px_uso[1]) * escala_y
        ymax = robo_px_uso[1] * escala_y
        limites = (xmin, xmax, ymin, ymax)

        caminho, status_gbpf, bolhas = gbpf(inicio, destino, obstaculos, limites, mascara_arena_capturada, robo_px_uso, escala_x, escala_y)
        print("Resultado do algoritmo:", status_gbpf)

        if caminho is not None:
            poses = caminho_para_poses(caminho)

            # Cria uma cópia estática da imagem capturada
            imagem_plano = frame_capturado.copy()

            # Desenha bolhas, obstáculos, caminho, início e destino
            desenhar_plano_overlay(
                imagem_plano,
                caminho,
                bolhas,
                obstaculos,
                inicio,
                destino,
                robo_px_uso,
                escala_x,
                escala_y
            )

            # Cria uma janela independente para o planejamento
            cv.namedWindow("Plano GBPF", cv.WINDOW_NORMAL)
            cv.imshow("Plano GBPF", imagem_plano)

            poses_exibicao = poses.copy()
            poses_exibicao[:, 0:2] /= 100.0
            poses_exibicao[:, 2] = np.degrees(poses_exibicao[:, 2])

            print("Poses [x_m, y_m, theta_deg]:")
            print(poses_exibicao)

            np.savetxt(
                "trajetoria_gbpf.csv",
                poses,
                delimiter=",",
                header="x_cm,y_cm,theta_rad",
                comments=""
            )

            ultimo_caminho = caminho
            ultimas_bolhas = bolhas
            ultimos_obstaculos = obstaculos
            ultimo_inicio = inicio
            ultimo_destino = destino

            confirmacao = input("Enviar waypoints e iniciar missão? (s/N): ").strip().lower()

            if confirmacao == "s":
                try:
                    if not primeira_execucao:
                        resp = set_pose(ser, 0.0, 0.0, 0.0)
                        print("Resposta ao <O,0,0,0>:", resp)

                    ok, msg = start_mission(ser, poses.tolist())
                    print(msg)

                except (serial.SerialException, OSError) as e:
                    print(f"Erro serial: {e}")

camera.release()
if ser is not None and ser.is_open:
    ser.close()
cv.destroyAllWindows()
