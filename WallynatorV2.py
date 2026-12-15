import os
import sys
import re
import argparse
import threading
import queue
from collections import deque
from dataclasses import dataclass
from typing import Optional
import cv2 as cv
import numpy as np
import math as mt
from matplotlib.path import Path as MplPath
from matplotlib.figure import Figure 
import time
import serial
import serial.tools.list_ports

CAMERA_ID = 0
PORTA_SERIAL = "/dev/ttyUSB0"
BAUD_SERIAL = 115200   # firmware do professor (main.c)
DEFAULT_TMO  = float(os.environ.get("RF_TIMEOUT", "3.0"))

# Dimensões físicas da mesa em centímetros
LARGURA_MESA = 120.0
COMPRIMENTO_MESA = 250.0

MIN_AREA = 400
EPSILON_FACTOR = 0.02

# Parâmetros do algoritmo GBPF
R_MIN = 16
BIAS = 0.35
MAX_ITER = 6000
PASSO_VALIDACAO = 0.5

# Raio de exclusão ao redor do robô para ignorar obstáculos falsos
RAIO_EXCLUSAO_ROBO = 16.0

TIMEOUT_S = 1.0
RESPONSE_TIMEOUT_S = 3.0
START_GRACE_S = 2.5

STATE_NAMES = {0: "GIRAR", 1: "ANDAR", 2: "DONE"}

# Convenção de eixos (a mesma do plano de imagem do computador):
#   x  -> cresce para a DIREITA da imagem
#   y  -> cresce para BAIXO na imagem
#   th -> ângulo atan2(dy, dx) nesse sistema (positivo = sentido horário na tela)
# A origem é o pixel do robô no instante do planejamento.
# A orientação do robô é medida pela câmera (marcadores vermelho e amarelo).
# Orientação física do robô no instante em que a missão começa, nesse sistema:
#   -90 = robô apontando para o TOPO da imagem   (padrão; era o "theta=0" antigo)
#     0 = apontando para a direita | 90 = para baixo | 180 = para a esquerda
HEADING_INICIAL_DEG = 0.0

# Ângulo somado ao vetor vermelho -> amarelo para obter o eixo x (frente) do robô.
# Na foto do robô: vetor apontando para BAIXO (+90°) e eixo x para a ESQUERDA
# (180°), logo o deslocamento é +90°. Se a seta azul na tela apontar para a
# traseira do robô, troque para -90.0.
OFFSET_VETOR_DEG = 90.0

# Sentido de giro. O firmware usa a convenção padrão da robótica: w > 0 gira
# no sentido ANTI-HORÁRIO visto de cima. Mas no sistema de imagem (y para
# baixo) o ângulo cresce no sentido HORÁRIO na tela, então o w do firmware
# precisa ser invertido nos dois sentidos (comando enviado e odometria lida).
#   -1.0 -> inverte (padrão, y para baixo)
#   +1.0 -> sem inversão (use se o robô girar ao contrário do esperado)
SINAL_W = -1.0

# Modo de controle (RF do professor): "posicao" ou "postura"
# Pode ser escolhido na linha de comando (--modo postura) ou na tecla M.
# O filtro de Kalman pode ser desligado com --sem-kalman ou na tecla K.
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--modo", choices=["posicao", "postura"], default="posicao")
_parser.add_argument("--sem-kalman", action="store_true")
_args, _ = _parser.parse_known_args()
MODO_PADRAO = _args.modo
KALMAN_PADRAO = not _args.sem_kalman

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

# Marcador amarelo (ponta do vetor de orientação). Ajuste conforme a iluminação.
LOWER_YELLOW = np.array([20, 90, 100])
UPPER_YELLOW = np.array([35, 255, 255])
AREA_MIN_AMARELO = 80
MAX_DIST_MARCADORES_CM = 20.0


# Parser de odometria: <O,x,y,th,v,w>  (firmware do professor, 5 campos)
# ou <O,x,y,th,v,w,t_ms> (firmware antigo). O t_ms é opcional; quando não
# vem, usamos o relógio do PC (ms) — o EKF só precisa da diferença entre quadros.

# Número bem formado: sinal opcional, dígitos, parte decimal opcional.
# (Evita aceitar lixo da serial como '-0.0-0.0062'.)
_NUM = r"[-+]?\d+(?:\.\d+)?"

RX_ODOM_RE = re.compile(
    r"<O,"
    rf"({_NUM}),({_NUM}),({_NUM}),"   # x, y, th_deg
    rf"({_NUM}),({_NUM})"             # v, w
    r"(?:,(\d+))?>"                   # t_ms (opcional)
)

@dataclass
class Odom:
    x: float
    y: float
    th_deg: float
    v: float
    w: float
    t_ms: int

def parse_odom(line):
    """Converte uma linha <O,...> em Odom (ou None).
    Tolera lixo antes do '<' e descarta linhas corrompidas pela serial."""
    m = RX_ODOM_RE.search(line)
    if not m:
        return None
    x, y, th, v, w, t = m.groups()
    try:
        t_ms = int(t) if t is not None else int(time.monotonic() * 1000) & 0xFFFFFFFF
        return Odom(float(x), float(y), float(th), float(v), float(w), t_ms)
    except ValueError:
        return None


def list_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("Nenhuma porta serial encontrada.")
        return
    print("Portas disponíveis:")
    for p in ports:
        print(f"  {p.device:20s}  {p.description}")


def connect(port=PORTA_SERIAL, baud=BAUD_SERIAL, timeout=DEFAULT_TMO):
    ser = serial.Serial()
    ser.port      = port
    ser.baudrate  = baud
    ser.bytesize  = serial.EIGHTBITS
    ser.parity    = serial.PARITY_NONE
    ser.stopbits  = serial.STOPBITS_ONE
    ser.timeout   = 0.05
    ser.write_timeout = 2.0
    ser.dtr       = False
    ser.rts       = False
    ser.open()

    rx_q = queue.Queue()
    running = {"v": True}

    def rx_loop():
        while running["v"]:
            try:
                line = ser.readline()
            except serial.SerialException:
                running["v"] = False
                break
            if not line:
                continue
            s = line.decode("ascii", errors="replace").strip()
            if s:
                rx_q.put(s)

    t = threading.Thread(target=rx_loop, name="rf-rx", daemon=True)
    t.start()

    time.sleep(0.3)
    while not rx_q.empty():
        try: rx_q.get_nowait()
        except queue.Empty: break

    return ser, rx_q, running, t

def close(ser, running, t):
    running["v"] = False
    if t.is_alive():
        t.join(timeout=1.0)
    try:
        ser.close()
    except Exception:
        pass


def send(ser, cmd):
    ser.write(f"<{cmd}>\n".encode("ascii"))
    ser.flush()

def recv_body(rx_q, timeout=DEFAULT_TMO):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            line = rx_q.get(timeout=remaining)
        except queue.Empty:
            return None
        m = re.search(r"<([^>]*)>", line)
        if not m:
            continue
        body = m.group(1)
        if body == "ERR":
            return "<ERR>"
        return body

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


def cmd_and_wait(ser, rx_q, cmd, timeout=DEFAULT_TMO):
    send(ser, cmd)
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        body = recv_body(rx_q, max(0.01, deadline - time.monotonic()))
        if body is None:
            return None

        # A telemetria pode continuar chegando enquanto aguardamos um ACK.
        if body.startswith("O,") or body == "BOOT":
            continue

        return f"<{body}>"

    return None



# Comandos de baixo nível

def send_v(ser, v_lin, v_ang):
    """<V,v,w> — referência de velocidade (m/s, rad/s). Não espera ack."""
    try:
        ser.write(f"<V,{v_lin:.4f},{v_ang:.4f}>\r\n".encode("ascii"))
        ser.flush()
    except serial.SerialException:
        pass

def stop(ser, rx_q):
    return cmd_and_wait(ser, rx_q, "P")


def set_pose(ser, rx_q, x, y, th, timeout=1.0):
    """Envia <Z,x,y,th>. O firmware do professor pode NÃO responder <OK>
    (e fica transmitindo <O,...> o tempo todo), então:
      1) aceita <OK> se vier;
      2) senão confere se a odometria recebida já está na pose pedida.
    Retorna "<OK>" em sucesso, "<ERR>" se o firmware recusou, None se não deu
    para confirmar."""
    send(ser, f"Z,{x:.4f},{y:.4f},{th:.2f}")
    deadline = time.monotonic() + timeout
    ultima = None
    while time.monotonic() < deadline:
        try:
            line = rx_q.get(timeout=max(0.01, deadline - time.monotonic()))
        except queue.Empty:
            break
        if "<ERR>" in line:
            return "<ERR>"
        if "<OK" in line:
            return "<OK>"
        o = parse_odom(line)
        if o is not None:
            ultima = o
            # só vale se a pose já bateu com a pedida (descarta quadros antigos)
            if (abs(o.x - x) < 0.02 and abs(o.y - y) < 0.02
                    and abs(wrap_pi(mt.radians(o.th_deg - th))) < mt.radians(2.0)):
                return "<OK>"
    if ultima is not None:
        print(f"[SERIAL] Z sem <OK>; última odometria: x={ultima.x:+.3f} "
              f"y={ultima.y:+.3f} th={ultima.th_deg:+.1f}°")
    return None

def drain_odom(rx_q):
    while True:
        try:
            rx_q.get_nowait()
        except queue.Empty:
            return


# Handshake

def handshake(ser, rx_q, retries=10, per_try=0.3):
    for _ in range(retries):
        send(ser, "E")
        if recv_body(rx_q, per_try) is not None:
            while not rx_q.empty():
                try: rx_q.get_nowait()
                except queue.Empty: break
            return True
    return False




# Telemetria / estatísticas

def get_telemetry(ser, rx_q, timeout=DEFAULT_TMO):
    send(ser, "T")
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            line = rx_q.get(timeout=remaining)
        except queue.Empty:
            return None
        o = parse_odom(line)
        if o is None:
            continue
        return {
            "x":      o.x,
            "y":      o.y,
            "th_deg": o.th_deg,
            "v":      o.v,
            "w":      o.w,
            "w_deg":  o.w * 180.0 / mt.pi,
            "t_ms":   o.t_ms,
            "wp":     -1,
            "state":  0,
        }


def get_stats(ser, rx_q, timeout=DEFAULT_TMO):
    resp = cmd_and_wait(ser, rx_q, "E", timeout)
    if not resp or not resp.startswith("<E,"):
        return None
    parts = resp[3:-1].split(",")
    if len(parts) not in (3, 4):
        return None
    try:
        d = {"errors": int(parts[0]), "dropped": int(parts[1])}
        if len(parts) == 4:
            d["isr"]    = int(parts[2])
            d["rx_idx"] = int(parts[3])
        else:
            d["rx_idx"] = int(parts[2])
        return d
    except ValueError:
        return None


def format_telemetry(t):
    if t is None:
        return "(sem telemetria)"
    return (f"x={t['x']:+.3f}  y={t['y']:+.3f}  "
            f"th={t['th_deg']:+7.2f}°  "
            f"v={t['v']:+.3f} m/s  w={t['w_deg']:+6.2f} °/s")


def print_telemetry(t):
    print(format_telemetry(t))



#  Controle de posição em alto nivel

def wrap_pi(a):
    while a >  mt.pi:
        a -= 2 * mt.pi
    while a < -mt.pi:
        a += 2 * mt.pi
    return a

def limitar_variacao(valor_desejado, valor_atual, taxa_maxima, dt):
    variacao_maxima = taxa_maxima * dt

    erro = valor_desejado - valor_atual

    erro = sat(
        erro,
        -variacao_maxima,
        variacao_maxima
    )

    return valor_atual + erro

@dataclass
class HLCConfig:
    # --- Tolerâncias (roteiro Sec. 3) ---
    eps_pos: float = 0.02               # [m]
    eps_th: float = mt.pi / 90.0        # [rad] ~ 2 graus

    # --- Ganhos (roteiro Sec. 4.5 / 5.5) ---
    k_l: float = 0.1
    k_th: float = 0.2

    # --- Limitação de aceleração
    a_max: float = 0.15       # m/s²
    alpha_max: float = 1.0    # rad/s²

    # --- Histerese GIRAR <-> ANDAR ---
    delta_girar: float = 0.15           # rad ~ 8.6 graus  (GIRAR -> ANDAR)
    delta_regiar: float = 0.45          # rad ~ 25.8 graus (ANDAR -> GIRAR)

    # --- Saturações: controlador de POSIÇÃO (RF_posicao_rv) ---
    v_max_pos: float = 0.06             # antes 0.15 (arrancada mais suave)
    w_max_pos: float = 0.4              # antes 1.0

    # --- Saturações: controlador de POSTURA (RF_postura_rv) ---
    v_max_post: float = 0.06            # antes 0.2
    w_max_post: float = 0.4             # antes 0.7
    alpha_max_post: float = mt.pi / 4.0  # abertura máxima da curva de chegada
    w_min_alinhar: float = 0.08         # vence a zona morta dos motores

    # --- Orientação inicial (medida pela câmera) e filtro ---
    heading_inicial_deg: float = HEADING_INICIAL_DEG
    sinal_w: float = SINAL_W
    usar_kalman: bool = True

    # --- Laço / watchdogs ---
    loop_dt: float = 0.010
    odom_watchdog_s: float = 0.5
    cmd_watchdog_s: float = 0.5


def sat(x, a, b):
    return max(a, min(b, x))


class _ControladorBase:
    """Estado e histerese comuns aos dois controladores do professor.

    Interface usada pelo RobotRunner:
        set_target((x_m, y_m, th_deg) | None)
        step(odom) -> (v, w, done)
    """
    nome = "?"

    def __init__(self, cfg: HLCConfig):
        self.cfg = cfg
        self.wp = None
        self.fase = "INICIAL"       # INICIAL | GIRAR | ANDAR | ALINHAR
        self.v_aplicada = 0.0
        self.w_aplicada = 0.0
        self.tempo_comando = time.monotonic()

    def set_target(self, wp):
        if wp is None:
            self.wp = None
        else:
            self.wp = (float(wp[0]), float(wp[1]), float(wp[2]))
        self.fase = "INICIAL"

    def _transicao(self, delta_th):
        cfg = self.cfg
        if self.fase in ("INICIAL", "ALINHAR"):
            self.fase = "GIRAR" if abs(delta_th) > cfg.delta_girar else "ANDAR"
        elif self.fase == "GIRAR":
            if abs(delta_th) < cfg.delta_girar:
                self.fase = "ANDAR"
        elif self.fase == "ANDAR":
            if abs(delta_th) > cfg.delta_regiar:
                self.fase = "GIRAR"


class ControladorPosicao(_ControladorBase):
    """RF_posicao_rv: chega em (xd, yd) com qualquer orientação.

        dl  = ||(xd,yd) - (x,y)||          dth = normalize(atan2(dy,dx) - th)
        GIRAR: v = 0                       w = K_th*dth
        ANDAR: v = K_l*dl*cos(dth)         w = K_th*dth
    A orientação th_d do waypoint é ignorada.
    """
    nome = "POSICAO"

    def step(self, odom: Odom):
        cfg = self.cfg
        if self.wp is None:
            return 0.0, 0.0, True

        xd, yd, _ = self.wp
        th = mt.radians(odom.th_deg)
        dx = xd - odom.x
        dy = yd - odom.y
        dl = mt.hypot(dx, dy)

        if dl < cfg.eps_pos:                       # zona morta (eq. 28)
            self.fase = "INICIAL"
            return 0.0, 0.0, True

        dth = wrap_pi(mt.atan2(dy, dx) - th)       # eq. 25-27
        self._transicao(dth)

        w = cfg.k_th * dth
        if self.fase == "GIRAR":
            v = 0.0                                # eq. 30
        else:
            v = cfg.k_l * dl * mt.cos(dth)         # eq. 32

        v = sat(v, -cfg.v_max_pos, cfg.v_max_pos)
        w = sat(w, -cfg.w_max_pos, cfg.w_max_pos)
        return v, w, False


class ControladorPostura(_ControladorBase):
    """RF_postura_rv: chega em (xd, yd) E alinha com th_d (referência móvel).

        phi = atan2(dy,dx)        alpha = sat(normalize(phi - th_d))
        th_r = phi + alpha        (= 2*phi - th_d quando não satura)
        dth = normalize(th_r - th)
        GIRAR: v = 0              w = K_th*dth
        ANDAR: v = K_l*dl         w = K_th*dth
        dl < eps_p: gira no lugar até |th_d - th| < eps_th  (ALINHAR)
    """
    nome = "POSTURA"

    def step(self, odom: Odom):
        cfg = self.cfg
        if self.wp is None:
            return 0.0, 0.0, True

        xd, yd, thd_deg = self.wp
        thd = mt.radians(thd_deg)
        th = mt.radians(odom.th_deg)
        dx = xd - odom.x
        dy = yd - odom.y
        dl = mt.hypot(dx, dy)

        # Depois que chegou, o ruído da pose não tira o robô do ALINHAR
        if dl < cfg.eps_pos or (self.fase == "ALINHAR" and dl < 2.5 * cfg.eps_pos):
            dthd = wrap_pi(thd - th)
            if abs(dthd) < cfg.eps_th:
                self.fase = "INICIAL"
                return 0.0, 0.0, True
            self.fase = "ALINHAR"
            w = sat(cfg.k_th * dthd, -cfg.w_max_post, cfg.w_max_post)
            if abs(w) < cfg.w_min_alinhar:
                w = mt.copysign(cfg.w_min_alinhar, dthd)
            return 0.0, w, False

        phi = mt.atan2(dy, dx)                     # eq. 44
        alpha = sat(wrap_pi(phi - thd), -cfg.alpha_max_post, cfg.alpha_max_post)
        dth = wrap_pi(phi + alpha - th)            # eq. 45-48
        self._transicao(dth)

        w = cfg.k_th * dth
        if self.fase == "GIRAR":
            v = 0.0
        else:
            v = cfg.k_l * dl                       # eq. 53 (dlr = dl)

        v = sat(v, -cfg.v_max_post, cfg.v_max_post)
        w = sat(w, -cfg.w_max_post, cfg.w_max_post)
        return v, w, False


MODOS = {"posicao": ControladorPosicao, "postura": ControladorPostura}


def criar_controlador(modo, cfg):
    if modo not in MODOS:
        raise ValueError(f"modo inválido: {modo!r} (use {list(MODOS)})")
    return MODOS[modo](cfg)


class PoseEKF:
    #  para pose [x, y, theta] em metros e radianos.

    def __init__(self):
        self.x = np.zeros(3, dtype=float)
        self.P = np.diag([0.01**2, 0.01**2, mt.radians(5.0)**2])
        self.Q_base = np.diag([0.002**2, 0.002**2, mt.radians(0.5)**2])
        # Ruído da câmera em x, y e theta
        self.R_camera = np.diag([0.012**2, 0.012**2, mt.radians(4.0)**2])
        self.initialized = False

    def reset(self, x=0.0, y=0.0, theta=0.0):
        self.x = np.array([x, y, theta], dtype=float)
        self.P = np.diag([0.01**2, 0.01**2, mt.radians(2.0)**2])
        self.initialized = True

    def predict(self, v, omega, dt):
        if dt <= 0.0 or dt > 0.5:
            return

        px, py, theta = self.x
        dtheta = omega * dt

        # Modelo cinemático diferencial.
        if abs(omega) > 1e-6:
            radius = v / omega
            nx = px + radius * (mt.sin(theta + dtheta) - mt.sin(theta))
            ny = py - radius * (mt.cos(theta + dtheta) - mt.cos(theta))
        else:
            nx = px + v * dt * mt.cos(theta)
            ny = py + v * dt * mt.sin(theta)

        self.x = np.array([nx, ny, wrap_pi(theta + dtheta)])

        # Jacobiana do modelo de movimento.
        if abs(omega) > 1e-6:
            dfdtheta_x = (v / omega) * (mt.cos(theta + dtheta) - mt.cos(theta))
            dfdtheta_y = (v / omega) * (mt.sin(theta + dtheta) - mt.sin(theta))
        else:
            dfdtheta_x = -v * dt * mt.sin(theta)
            dfdtheta_y =  v * dt * mt.cos(theta)

        F = np.array([
            [1.0, 0.0, dfdtheta_x],
            [0.0, 1.0, dfdtheta_y],
            [0.0, 0.0, 1.0]
        ])

        # Ruído de processo cresce com o deslocamento e a rotação.
        scale = max(dt, 1e-3)
        Q = self.Q_base * scale * (1.0 + abs(v) + abs(omega))
        self.P = F @ self.P @ F.T + Q

    def update_camera(self, x_camera, y_camera, th_camera=None):
        z = [x_camera, y_camera]
        if th_camera is not None:
            z.append(th_camera)
        n = len(z)                       # 2 (sem amarelo) ou 3 medidas
        H = np.eye(3)[:n]
        R = self.R_camera[:n, :n]

        innovation = np.array(z, dtype=float) - H @ self.x
        if n == 3:
            innovation[2] = wrap_pi(innovation[2])   # evita salto em +-180°
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innovation
        self.x[2] = wrap_pi(self.x[2])

        # Forma de Joseph: mantém a covariância simétrica e semidefinida.
        A = np.eye(3) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T

    def as_odom(self, raw_odom):
        return Odom(
            float(self.x[0]),
            float(self.x[1]),
            mt.degrees(float(self.x[2])),
            raw_odom.v,
            raw_odom.w,
            raw_odom.t_ms
        )


# Registro da missão e gráficos (só leem os dados, não interferem no controle)
PASTA_RESULTADOS = "resultados"

CAMPOS_LOG = ("t_s", "x_ekf_cm", "y_ekf_cm", "th_ekf_deg",
              "x_odo_cm", "y_odo_cm", "th_odo_deg",
              "x_cam_cm", "y_cam_cm",
              "dx_corr_cm", "dy_corr_cm", "dth_corr_deg",
              "sx_cm", "sy_cm", "sth_deg",
              "v_cmd_ms", "w_cmd_rads", "th_cam_deg")


def desenhar_real_no_plano(imagem_plano, trajetoria_real_px):
    """Cópia da imagem do plano com a trajetória real em magenta."""
    img = imagem_plano.copy()
    if len(trajetoria_real_px) >= 2:
        pts = np.array(trajetoria_real_px, dtype=np.int32)
        cv.polylines(img, [pts], False, magenta, 3, cv.LINE_AA)
    if trajetoria_real_px:
        cv.circle(img, trajetoria_real_px[-1], 7, magenta, -1)
    cv.putText(img, "Verde: planejada", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, verde, 2)
    cv.putText(img, "Magenta: real", (10, 60),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, magenta, 2)
    return img


def erro_ao_caminho(xs, ys, caminho):
    """Distância [cm] de cada ponto ao segmento mais próximo do caminho."""
    erros = np.full(len(xs), np.nan)
    for i, p in enumerate(np.column_stack([xs, ys])):
        if np.all(np.isfinite(p)):
            erros[i] = min(dist_ponto_a_segmento(p, caminho[j], caminho[j + 1])
                           for j in range(len(caminho) - 1))
    return erros


def gerar_relatorio(log, caminho, imagem_plano=None, trajetoria_real_px=None,
                    usar_kalman=True):
    """Salva CSV e gráficos da missão e mostra os gráficos em janelas OpenCV."""
    if len(log) < 2 or caminho is None or len(caminho) < 2:
        print("[PLOT] Dados insuficientes para gerar gráficos.")
        return

    sufixo = "_com_kalman" if usar_kalman else "_sem_kalman"
    nome_est = "EKF" if usar_kalman else "estimada (só odometria)"
    pasta = os.path.join(PASTA_RESULTADOS,
                         time.strftime("missao_%Y%m%d_%H%M%S") + sufixo)
    os.makedirs(pasta, exist_ok=True)

    dados = np.array(log, dtype=float)
    np.savetxt(os.path.join(pasta, "log_missao.csv"), dados, delimiter=",",
               header=",".join(CAMPOS_LOG), comments="", fmt="%.5f")
    d = {nome: dados[:, i] for i, nome in enumerate(CAMPOS_LOG)}
    t = d["t_s"]

    if imagem_plano is not None:
        cv.imwrite(os.path.join(pasta, "plano_com_trajetoria_real.png"),
                   desenhar_real_no_plano(imagem_plano, trajetoria_real_px or []))

    figuras = []

    def salvar(fig, nome):
        arquivo = os.path.join(pasta, nome)
        fig.tight_layout()
        fig.savefig(arquivo, dpi=130)
        figuras.append((nome, arquivo))

    def enfeitar(ax, ylabel, xlabel="tempo [s]", legenda=True):
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3)
        if legenda:
            ax.legend()

    # 1) Trajetória no plano XY
    fig = Figure(figsize=(9, 7))
    ax = fig.subplots()
    ax.plot(caminho[:, 0], caminho[:, 1], "g--o", label="planejada (GBPF)")
    ax.plot(d["x_cam_cm"], d["y_cam_cm"], ".", color="gray", ms=3, label="câmera (medida)")
    ax.plot(d["x_odo_cm"], d["y_odo_cm"], color="orange", label="só odometria")
    if usar_kalman:
        ax.plot(d["x_ekf_cm"], d["y_ekf_cm"], "m", lw=2, label="real estimada (EKF)")
    ax.plot(*caminho[0], "bs", ms=9, label="início")
    ax.plot(*caminho[-1], "r*", ms=14, label="destino")
    ax.set_title("Trajetória planejada x executada "
                 f"(Kalman {'ligado' if usar_kalman else 'desligado'})")
    enfeitar(ax, "y [cm]", "x [cm]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.invert_yaxis()                      # y cresce para baixo, como na imagem
    salvar(fig, "1_trajetoria.png")

    # 2) Erro de trajetória (a câmera é a referência nos dois casos)
    e_est = erro_ao_caminho(d["x_ekf_cm"], d["y_ekf_cm"], caminho)
    e_cam = erro_ao_caminho(d["x_cam_cm"], d["y_cam_cm"], caminho)
    vistos = np.flatnonzero(np.isfinite(d["x_cam_cm"]))
    if len(vistos):
        rms = np.sqrt(np.nanmean(e_cam ** 2))
        maximo = np.nanmax(e_cam)
        dist_final = np.hypot(d["x_cam_cm"][vistos[-1]] - caminho[-1, 0],
                              d["y_cam_cm"][vistos[-1]] - caminho[-1, 1])
    else:
        rms = maximo = dist_final = float("nan")
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    ax.plot(t, e_cam, ".", color="gray", ms=3, label="câmera")
    ax.plot(t, e_est, "m", label=nome_est)
    ax.axhline(rms, color="k", ls="--", lw=1, label=f"RMS (câmera) = {rms:.2f} cm")
    ax.set_title(f"Erro de trajetória | máx = {maximo:.2f} cm"
                 f" | distância final ao destino = {dist_final:.2f} cm")
    enfeitar(ax, "erro [cm]")
    salvar(fig, "2_erro_trajetoria.png")

    # 3) Correção feita pelo filtro de Kalman (só existe com o filtro ligado)
    if usar_kalman:
        fig = Figure(figsize=(10, 11))
        axs = fig.subplots(4, 1, sharex=True)
        axs[0].plot(t, d["dx_corr_cm"], label="Δx")
        axs[0].plot(t, d["dy_corr_cm"], label="Δy")
        axs[0].set_title("Correção aplicada pelo EKF a cada medida da câmera")
        enfeitar(axs[0], "correção [cm]")
        axs[1].plot(t, d["dth_corr_deg"], color="tab:red", label="Δθ")
        enfeitar(axs[1], "correção [°]")
        axs[2].plot(t, np.hypot(d["x_odo_cm"] - d["x_cam_cm"], d["y_odo_cm"] - d["y_cam_cm"]),
                    color="orange", label="odometria - câmera")
        axs[2].plot(t, np.hypot(d["x_ekf_cm"] - d["x_cam_cm"], d["y_ekf_cm"] - d["y_cam_cm"]),
                    "m", label="EKF - câmera")
        axs[2].set_title("Diferença em relação à câmera")
        enfeitar(axs[2], "distância [cm]")
        axs[3].plot(t, d["sx_cm"], label="σx [cm]")
        axs[3].plot(t, d["sy_cm"], label="σy [cm]")
        axs[3].plot(t, d["sth_deg"], label="σθ [°]")
        axs[3].set_title("Incerteza do filtro (desvio padrão)")
        enfeitar(axs[3], "σ")
        salvar(fig, "3_correcao_kalman.png")

    # 4) Estados ao longo do tempo
    def continuo(graus):
        return np.degrees(np.unwrap(np.radians(graus)))

    th_est = continuo(d["th_ekf_deg"])
    # ângulo da câmera colocado na mesma volta da estimativa
    th_cam = th_est + (d["th_cam_deg"] - d["th_ekf_deg"] + 180) % 360 - 180

    fig = Figure(figsize=(10, 9))
    axs = fig.subplots(3, 1, sharex=True)
    for ax, eixo in zip(axs[:2], ("x", "y")):
        ax.plot(t, d[f"{eixo}_cam_cm"], ".", color="gray", ms=3, label="câmera")
        ax.plot(t, d[f"{eixo}_odo_cm"], color="orange", label="odometria")
        if usar_kalman:
            ax.plot(t, d[f"{eixo}_ekf_cm"], "m", label="EKF")
        enfeitar(ax, f"{eixo} [cm]")
    axs[2].plot(t, th_cam, ".", color="gray", ms=3, label="câmera (vetor)")
    axs[2].plot(t, continuo(d["th_odo_deg"]), color="orange", label="odometria")
    if usar_kalman:
        axs[2].plot(t, th_est, "m", label="EKF")
    enfeitar(axs[2], "θ [°]")
    axs[0].set_title("Estados ao longo do tempo")
    salvar(fig, "4_estados.png")

    # 5) Comandos enviados (útil para avaliar a suavidade)
    fig = Figure(figsize=(10, 6))
    axs = fig.subplots(2, 1, sharex=True)
    axs[0].step(t, d["v_cmd_ms"], where="post", label="v")
    enfeitar(axs[0], "v [m/s]")
    axs[0].set_title("Comandos do controle de alto nível")
    axs[1].step(t, d["w_cmd_rads"], where="post", color="tab:red", label="ω")
    enfeitar(axs[1], "ω [rad/s]")
    salvar(fig, "5_comandos.png")

    print(f"[PLOT] Erro RMS = {rms:.2f} cm | máx = {maximo:.2f} cm"
          f" | distância final = {dist_final:.2f} cm")
    print(f"[PLOT] Arquivos salvos em: {os.path.abspath(pasta)}")

    for nome, arquivo in figuras:
        img = cv.imread(arquivo)
        if img is not None:
            cv.namedWindow(nome, cv.WINDOW_NORMAL)
            cv.resizeWindow(nome, 800, int(800 * img.shape[0] / img.shape[1]))
            cv.imshow(nome, img)
    cv.waitKey(1)


class RobotRunner:
    # Controle local com pose filtrada e comando <V,v,w>.

    def __init__(self, ser, rx_q, camera=None, camera_origin_px=None,
                 escala_x=None, escala_y=None, cfg: HLCConfig = None,
                 modo="posicao", caminho_planejado_cm=None, imagem_plano=None):
        self.ser = ser
        self.rx_q = rx_q
        self.camera = camera
        self.camera_origin_px = (
            None if camera_origin_px is None
            else np.asarray(camera_origin_px, dtype=float).copy()
        )
        self.escala_x = escala_x
        self.escala_y = escala_y
        self.caminho_planejado_cm = (
            None if caminho_planejado_cm is None
            else np.asarray(caminho_planejado_cm, dtype=float).copy()
        )
        self.trajetoria_real_px = []
        self.ultima_posicao_px = None

        self.cfg = cfg or HLCConfig()
        self.modo = modo
        self.ctrl = criar_controlador(modo, self.cfg)
        self.queue = deque()
        self.current = None
        self.last_odom_t = time.monotonic()
        self.last_odom_ms = None
        self.ekf = PoseEKF()
        self.running = False

        # Estado da limitação de aceleraçã
        self.v_aplicada = 0.0
        self.w_aplicada = 0.0
        self.tempo_comando = time.monotonic()

        # Quadro atual e marcadores
        self.frame = None
        self.vermelho_px = None
        self.amarelo_px = None
        self.th_cam = None

        # Dados apenas para os gráficos
        self.imagem_plano = imagem_plano
        self.odom_pura = PoseEKF()      # só predição, nunca recebe a câmera
        self.log = []
        self.t0_log = None
        self.medida_cam = None          # (x_cm, y_cm) do quadro atual
        self.correcao = None            # (dx, dy, dtheta) aplicada pelo EKF
        self.cmd_atual = (0.0, 0.0)     # (v, w) em vigor

    def enqueue(self, pts):
        for (x, y, th) in pts:
            self.queue.append((float(x), float(y), float(th)))

    def clear_queue(self):
        self.queue.clear()
        self.current = None
        self.ctrl.set_target(None)
        send_v(self.ser, 0.0, 0.0)

    def read_odom_nowait(self) -> Optional[Odom]:
        latest = None
        while True:
            try:
                line = self.rx_q.get_nowait()
            except queue.Empty:
                break

            o = parse_odom(line)
            if o is not None:
                latest = o
        return latest

    def camera_update(self):
        self.vermelho_px = self.amarelo_px = self.th_cam = None
        if (self.frame is None or self.camera_origin_px is None
                or self.escala_x is None or self.escala_y is None):
            return False

        marker_px, _ = detectar_marcador_vermelho(self.frame)
        if marker_px is None:
            return False

        self.vermelho_px = marker_px
        self.amarelo_px = detectar_marcador_amarelo(
            self.frame, marker_px, self.escala_x, self.escala_y)
        if self.amarelo_px is not None:
            self.th_cam = orientacao_robo(marker_px, self.amarelo_px,
                                          self.escala_x, self.escala_y)

        # Mesma convenção do planejador (plano de imagem):
        # x positivo para a direita; y positivo para baixo.
        x_cm = (marker_px[0] - self.camera_origin_px[0]) * self.escala_x
        y_cm = (marker_px[1] - self.camera_origin_px[1]) * self.escala_y
        self.medida_cam = (x_cm, y_cm)

        # Kalman desligado: a câmera só é registrada para os gráficos
        if not self.cfg.usar_kalman or not self.ekf.initialized:
            return False

        antes = self.ekf.x.copy()
        self.ekf.update_camera(x_cm / 100.0, y_cm / 100.0, self.th_cam)
        delta = self.ekf.x - antes
        delta[2] = wrap_pi(delta[2])
        self.correcao = delta
        return True

    def registrar_dados(self):
        if not self.ekf.initialized or not self.odom_pura.initialized:
            return
        agora = time.monotonic()
        if self.t0_log is None:
            self.t0_log = agora

        nan = float("nan")
        x_cam, y_cam = self.medida_cam if self.medida_cam is not None else (nan, nan)
        th_cam = mt.degrees(self.th_cam) if self.th_cam is not None else nan
        if self.correcao is not None:
            dx, dy = self.correcao[0] * 100, self.correcao[1] * 100
            dth = mt.degrees(self.correcao[2])
        else:
            dx = dy = dth = nan
        sx, sy, sth = np.sqrt(np.diag(self.ekf.P))

        self.log.append((
            agora - self.t0_log,
            self.ekf.x[0] * 100, self.ekf.x[1] * 100, mt.degrees(self.ekf.x[2]),
            self.odom_pura.x[0] * 100, self.odom_pura.x[1] * 100,
            mt.degrees(self.odom_pura.x[2]),
            x_cam, y_cam, dx, dy, dth,
            sx * 100, sy * 100, mt.degrees(sth),
            self.cmd_atual[0], self.cmd_atual[1], th_cam
        ))

    def registrar_trajetoria(self):
        if self.camera_origin_px is None or not self.ekf.initialized:
            return

        if self.cfg.usar_kalman:
            x_cm, y_cm = self.ekf.x[0] * 100, self.ekf.x[1] * 100
        elif self.medida_cam is not None:
            x_cm, y_cm = self.medida_cam       # sem filtro: o real é a câmera
        else:
            return

        ur, vr = self.camera_origin_px
        ponto = (int(round(ur + x_cm / self.escala_x)),
                 int(round(vr + y_cm / self.escala_y)))

        if (self.ultima_posicao_px is None or np.linalg.norm(
                np.array(ponto) - np.array(self.ultima_posicao_px)) >= 2.0):
            self.trajetoria_real_px.append(ponto)
            self.ultima_posicao_px = ponto

    def run_once(self) -> Optional[Odom]:
        raw_odom = self.read_odom_nowait()

        if raw_odom is not None:
            self.last_odom_t = time.monotonic()

            if self.last_odom_ms is None:
                self.last_odom_ms = raw_odom.t_ms
                theta0 = mt.radians(self.cfg.heading_inicial_deg)
                if not self.ekf.initialized:
                    self.ekf.reset(theta=theta0)
                self.odom_pura.reset(theta=theta0)
            else:
                delta_ms = (raw_odom.t_ms - self.last_odom_ms) & 0xFFFFFFFF
                self.last_odom_ms = raw_odom.t_ms
                dt = delta_ms / 1000.0
                self.ekf.predict(raw_odom.v, self.cfg.sinal_w * raw_odom.w, dt)
                self.odom_pura.predict(raw_odom.v, self.cfg.sinal_w * raw_odom.w, dt)

        # Corrige a pose com a câmera sempre que os marcadores estiverem visíveis.
        self.medida_cam = None
        self.correcao = None
        self.camera_update()
        self.registrar_trajetoria()
        self.registrar_dados()

        if (time.monotonic() - self.last_odom_t) > self.cfg.odom_watchdog_s:
            send_v(self.ser, 0.0, 0.0)
            self.cmd_atual = (0.0, 0.0)
            self.v_aplicada = 0.0
            self.w_aplicada = 0.0
            return None

        if raw_odom is None:
            return None

        odom_filtrada = self.ekf.as_odom(raw_odom)

        if self.current is None:
            if self.queue:
                self.current = self.queue.popleft()
                self.ctrl.set_target(self.current)
                print(
                    f"[HLC:{self.ctrl.nome}] -> waypoint "
                    f"({self.current[0]:.3f}, {self.current[1]:.3f}, "
                    f"{self.current[2]:.1f}°)"
                )
            else:
                send_v(self.ser, 0.0, 0.0)
                self.cmd_atual = (0.0, 0.0)
                self.v_aplicada = 0.0
                self.w_aplicada = 0.0
                return odom_filtrada

        v, w, done = self.ctrl.step(odom_filtrada)

        if done:
            print(
                f"[HLC] waypoint atingido: ({self.current[0]:.3f}, "
                f"{self.current[1]:.3f}, {self.current[2]:.1f}°)"
            )
            send_v(self.ser, 0.0, 0.0)
            self.cmd_atual = (0.0, 0.0)
            self.v_aplicada = 0.0
            self.w_aplicada = 0.0
            self.current = None
            self.ctrl.set_target(None)
            if not self.queue:
                print("[HLC] fila vazia — robô parado.")
            return odom_filtrada

        # Tempo real transcorrido desde o último comando
        agora = time.monotonic()
        dt_cmd = agora - self.tempo_comando
        self.tempo_comando = agora

        dt_cmd = sat(dt_cmd, 0.001, 0.05)

        # Limitação da aceleração linear
        self.v_aplicada = limitar_variacao(v, self.v_aplicada, self.cfg.a_max, dt_cmd)

        # Limitação da aceleração angular
        self.w_aplicada = limitar_variacao(w, self.w_aplicada, self.cfg.alpha_max, dt_cmd)

        # Envia referência de velocidade linear (m/s) e angular (rad/s).
        send_v(self.ser, self.v_aplicada, self.cfg.sinal_w * self.w_aplicada)
        self.cmd_atual = (self.v_aplicada, self.w_aplicada)

        return odom_filtrada

    def run_loop(self, timeout_s=120.0):
        self.running = True
        t0 = time.monotonic()
        next_tick = time.perf_counter()
        started = False

        try:
            while self.running and (time.monotonic() - t0) < timeout_s:
                now = time.perf_counter()
                if now < next_tick:
                    time.sleep(next_tick - now)
                next_tick = max(next_tick + self.cfg.loop_dt, time.perf_counter())

                # Um único quadro por ciclo: usado no filtro e no desenho
                self.frame = None
                if self.camera is not None:
                    ret, frame = self.camera.read()
                    if ret:
                        self.frame = frame

                self.run_once()

                if self.frame is not None:
                    tela = self.frame.copy()
                    desenhar_trajetorias_camera(
                        tela,
                        self.caminho_planejado_cm,
                        self.trajetoria_real_px,
                        self.camera_origin_px,
                        self.escala_x,
                        self.escala_y
                    )
                    desenhar_vetores(
                        tela, self.vermelho_px, self.amarelo_px,
                        mt.radians(self.cfg.heading_inicial_deg),
                        self.escala_x, self.escala_y)
                    cv.imshow("visao", tela)

                if self.imagem_plano is not None:
                    cv.imshow("Plano GBPF", desenhar_real_no_plano(
                        self.imagem_plano, self.trajetoria_real_px))

                key = cv.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("\n[HLC] Missão interrompida pelo usuário")
                    return False

                if self.current is not None:
                    started = True

                if started and self.current is None and not self.queue:
                    print("\n[HLC] Todos os waypoints foram atingidos")
                    return True

        except KeyboardInterrupt:
            print("\n[HLC] missão interrompida pelo usuário.")
            return False

        finally:
            self.running = False
            send_v(self.ser, 0.0, 0.0)
            try:
                stop(self.ser, self.rx_q)
            except Exception:
                pass

        return False


def start_mission(ser, rx_q, pts, camera, camera_origin_px,
                  escala_x, escala_y, timeout_s=240.0, modo="posicao",
                  caminho_planejado_cm=None, imagem_plano=None,
                  theta_inicial_deg=0.0, usar_kalman=True):

    if len(pts) < 2:
        return False, "trajetória vazia"

    # O planejador trabalha em cm/rad; o controlador trabalha em m/graus.
    # O ponto 0 é a própria partida, por isso é descartado.
    vetor = np.asarray(pts, dtype=float)[1:].copy()
    vetor[:, 0:2] /= 100.0
    vetor[:, 2] = np.degrees(vetor[:, 2])

    resp = stop(ser, rx_q)
    if resp not in ("<OK>", "<P>", None):
        print(f"[SERIAL] Resposta ao parar antes da missão: {resp}")

    resp = set_pose(ser, rx_q, 0.0, 0.0, 0.0)
    if resp is None or not resp.startswith("<OK"):
        return False, f"falha ao zerar odometria: {resp}"

    drain_odom(rx_q)

    runner = RobotRunner(
        ser,
        rx_q,
        camera=camera,
        camera_origin_px=camera_origin_px,
        escala_x=escala_x,
        escala_y=escala_y,
        cfg=HLCConfig(heading_inicial_deg=theta_inicial_deg,
                      usar_kalman=usar_kalman),
        modo=modo,
        caminho_planejado_cm=caminho_planejado_cm,
        imagem_plano=imagem_plano
    )
    runner.enqueue(vetor.tolist())

    print(f"[HLC] Modo de controle: {runner.ctrl.nome}")
    print(f"[EKF] Kalman {'LIGADO' if usar_kalman else 'DESLIGADO'} | "
          f"theta inicial (câmera) = {theta_inicial_deg:+.1f}°")

    try:
        ok = runner.run_loop(timeout_s=timeout_s)
    finally:
        # Gera os gráficos mesmo se a missão for interrompida (robô já parado)
        try:
            gerar_relatorio(runner.log, runner.caminho_planejado_cm,
                            runner.imagem_plano, runner.trajetoria_real_px,
                            usar_kalman)
        except Exception as e:
            print(f"[PLOT] Falha ao gerar gráficos: {e}")
    return ok, "missão concluída" if ok else "missão interrompida ou timeout"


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


def detectar_marcador_amarelo(frame, vermelho_px, escala_x, escala_y):
    """Maior mancha amarela PERTO do marcador vermelho (ignora o resto da mesa)."""
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contornos, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    melhor, melhor_area = None, AREA_MIN_AMARELO
    for cnt in contornos:
        area = cv.contourArea(cnt)
        M = cv.moments(cnt)
        if area < melhor_area or M["m00"] == 0:
            continue
        c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        dist_cm = np.linalg.norm((c - vermelho_px) * np.array([escala_x, escala_y]))
        if dist_cm <= MAX_DIST_MARCADORES_CM:
            melhor, melhor_area = c, area
    return melhor


def angulo_vetor(inicio_px, fim_px, escala_x, escala_y):
    """Ângulo [rad] do vetor inicio -> fim (x direita, y baixo)."""
    return mt.atan2((fim_px[1] - inicio_px[1]) * escala_y,
                    (fim_px[0] - inicio_px[0]) * escala_x)


def orientacao_robo(vermelho_px, amarelo_px, escala_x, escala_y):
    """Direção do eixo x (frente) do robô a partir do vetor dos marcadores."""
    return wrap_pi(angulo_vetor(vermelho_px, amarelo_px, escala_x, escala_y)
                   + mt.radians(OFFSET_VETOR_DEG))


def medir_orientacao(camera, escala_x, escala_y, quadros=15):
    """Média circular da orientação em vários quadros, com o robô parado."""
    angulos = []
    for _ in range(quadros):
        ret, frame = camera.read()
        if not ret:
            continue
        r, _c = detectar_marcador_vermelho(frame)
        if r is None:
            continue
        a = detectar_marcador_amarelo(frame, r, escala_x, escala_y)
        if a is not None:
            angulos.append(orientacao_robo(r, a, escala_x, escala_y))
    if len(angulos) < 5:
        return None
    return mt.atan2(np.mean(np.sin(angulos)), np.mean(np.cos(angulos)))


def desenhar_vetores(img, vermelho_px, amarelo_px, theta_ref, escala_x, escala_y):
    """Amarelo = vetor dinâmico (vermelho -> amarelo).
    Branco  = vetor estático (o mesmo vetor no início; acompanha o robô).
    Azul    = eixo x (frente) atual do robô."""
    if vermelho_px is None:
        return

    o = tuple(int(round(float(v))) for v in vermelho_px)
    comp = 60.0
    if amarelo_px is not None:
        comp = max(40.0, float(np.linalg.norm(amarelo_px - vermelho_px)))

    def seta(angulo, cor):
        d = np.array([mt.cos(angulo) / escala_x, mt.sin(angulo) / escala_y])
        d *= comp / np.linalg.norm(d)
        fim = (int(o[0] + d[0]), int(o[1] + d[1]))
        cv.arrowedLine(img, o, fim, cor, 2, tipLength=0.2)

    if theta_ref is not None:
        seta(theta_ref - mt.radians(OFFSET_VETOR_DEG), branco)

    if amarelo_px is None:
        return

    a = tuple(int(round(float(v))) for v in amarelo_px)
    cv.arrowedLine(img, o, a, amarelo, 3, tipLength=0.25)

    th = orientacao_robo(vermelho_px, amarelo_px, escala_x, escala_y)
    seta(th, azul)
    texto = f"th={mt.degrees(th):+.1f}"
    if theta_ref is not None:
        texto += f"  delta={mt.degrees(wrap_pi(th - theta_ref)):+.1f}"
    cv.putText(img, texto, (o[0] + 15, o[1] - 15),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, amarelo, 2)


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

        # Preenche a região interna da arena como espaço inicialmente navegável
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

    # Remove da região navegável os obstáculos internos detectados
    for d in deteccoes:
        cv.drawContours(mascara_arena, [d["contorno"]], -1, 0, thickness=cv.FILLED)

    # Garante que toda região externa à arena seja considerada proibida
    # Os pixels fora do contorno da arena permanecem em zero
    return deteccoes, edges_fechadas, mascara_arena, contorno_arena, edges_canny


def pixel_para_mapa(ponto_px, robo_px, escala_x, escala_y):
    u, v = ponto_px
    ur, vr = robo_px

    # Eixos do plano de imagem: x positivo para a direita, y positivo para baixo
    x = (u - ur) * escala_x
    y = (v - vr) * escala_y

    return np.array([x, y], dtype=float)


def poligono_para_mapa(poly_px, robo_px, escala_x, escala_y):
    return np.array([pixel_para_mapa(p, robo_px, escala_x, escala_y) for p in poly_px])


def ponto_na_arena(pt, mascara_arena, robo_px, escala_x, escala_y):
    x, y = pt
    ur, vr = robo_px

    # Converte (x, y) do mapa de volta para (u, v) da imagem
    u = int(round(ur + x / escala_x))
    v = int(round(vr + y / escala_y))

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


def distancia_livre_mascara(pt, dist_x, robo_px, escala_x, escala_y):
    # Converte a posição do mapa para o pixel correspondente na imagem
    ur, vr = robo_px

    # x corresponde ao deslocamento horizontal e y ao vertical (eixos da imagem)
    u = int(round(ur + pt[0] / escala_x))
    v = int(round(vr + pt[1] / escala_y))

    altura, largura = dist_x.shape

    # Posições fora da imagem possuem distância livre nula
    if u < 0 or u >= largura or v < 0 or v >= altura:
        return 0.0

    # Retorna a distância física conservadora até qualquer região proibida
    return max(0.0, float(dist_x[v, u]))


def calcular_mapa_distancias(mascara_arena, escala_x, escala_y):
    # Calcula a distância em pixels até qualquer pixel proibido
    dist_pixels = cv.distanceTransform(
        mascara_arena,
        cv.DIST_L2,
        cv.DIST_MASK_PRECISE
    )

    # Calcula a distância física em uma vizinhança conservadora
    # Para evitar superestimar a distância, utiliza-se a menor escala
    dist_cm = dist_pixels * min(escala_x, escala_y)

    # Desconta um pixel para compensar a discretização da máscara
    dist_cm = np.maximum(0.0, dist_cm - min(escala_x, escala_y))

    return dist_cm


def autorizacao(pt, obstaculos, limites, dist_cm=None,
                robo_px=None, escala_x=None, escala_y=None):

    xmin, xmax, ymin, ymax = limites

    # Distância até os limites retangulares da imagem
    d_limite = min(
        pt[0] - xmin,
        xmax - pt[0],
        pt[1] - ymin,
        ymax - pt[1]
    )

    # Distância até os obstáculos poligonais detectados
    d_obstaculos = min(
        [dist_ponto_a_poli(pt, poly) for poly in obstaculos],
        default=np.inf
    )

    # Distância até as regiões proibidas da máscara, incluindo o exterior da arena
    if dist_cm is not None:
        d_mascara = distancia_livre_mascara(
            pt,
            dist_cm,
            robo_px,
            escala_x,
            escala_y
        )
    else:
        d_mascara = np.inf

    # O raio da bolha fica limitado pela menor distância de segurança
    return min(d_limite, d_obstaculos, d_mascara)


def segmento_livre(a, b, obstaculos, limites,
                   mascara_arena=None, robo_px=None,
                   escala_x=None, escala_y=None):

    comprimento = np.linalg.norm(b - a)
    n = max(2, int(np.ceil(comprimento / PASSO_VALIDACAO)) + 1)

    for t in np.linspace(0, 1, n):
        p = a + t * (b - a)

        if not nos_limites(p, limites):
            return False

        if not ponto_livre(p, obstaculos):
            return False

        # Verifica se cada ponto do segmento está dentro da arena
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


def gbpf(inicio, destino, obstaculos, limites,
         mascara_arena=None, robo_px=None,
         escala_x=None, escala_y=None, dist_cm=None):

    inicio = np.asarray(inicio, dtype=float)
    destino = np.asarray(destino, dtype=float)

    # Verifica se a posição inicial está dentro da região navegável
    if not nos_limites(inicio, limites) or not ponto_livre(inicio, obstaculos):
        return None, "Posição inicial inválida", []

    # Verifica se o destino está dentro da região navegável
    if not nos_limites(destino, limites) or not ponto_livre(destino, obstaculos):
        return None, "Posição de destino inválida", []

    if mascara_arena is not None:
        if not ponto_na_arena(inicio, mascara_arena, robo_px, escala_x, escala_y):
            return None, "Posição inicial fora da arena", []

        if not ponto_na_arena(destino, mascara_arena, robo_px, escala_x, escala_y):
            return None, "Posição de destino fora da arena", []

    # Calcula o raio inicial considerando também a fronteira da arena
    r0 = autorizacao(
        inicio,
        obstaculos,
        limites,
        dist_cm,
        robo_px,
        escala_x,
        escala_y
    )

    if r0 < R_MIN:
        return None, "Raio mínimo inicial inválido", []

    espuma = [Bolha(inicio, r0, None)]

    for _ in range(MAX_ITER):

        if np.random.random() < BIAS:
            qaux = destino.copy()
        else:
            xmin, xmax, ymin, ymax = limites
            qaux = np.array([
                np.random.uniform(xmin, xmax),
                np.random.uniform(ymin, ymax)
            ])

        id_pai = bolha_mais_proxima(qaux, espuma)
        pai = espuma[id_pai]

        qc = ponto_mais_proximo_na_superficie(qaux, pai)

        if not nos_limites(qc, limites) or not ponto_livre(qc, obstaculos):
            continue

        # Rejeita centros de bolhas localizados fora da máscara da arena
        if mascara_arena is not None:
            if not ponto_na_arena(qc, mascara_arena, robo_px, escala_x, escala_y):
                continue

        # Calcula o raio da nova bolha considerando a distância até a fronteira da arena
        ri = autorizacao(
            qc,
            obstaculos,
            limites,
            dist_cm,
            robo_px,
            escala_x,
            escala_y
        )

        # Rejeita bolhas que não possuem o raio mínimo de segurança
        if ri < R_MIN:
            continue

        # Verifica se a conexão entre as bolhas está inteiramente livre
        if not segmento_livre(
            pai.c,
            qc,
            obstaculos,
            limites,
            mascara_arena,
            robo_px,
            escala_x,
            escala_y
        ):
            continue

        id_filho = len(espuma)
        espuma.append(Bolha(qc, ri, id_pai))

        # Verifica se o destino está dentro da nova bolha e se a conexão é livre
        if np.linalg.norm(qc - destino) <= ri:
            if segmento_livre(
                qc,
                destino,
                obstaculos,
                limites,
                mascara_arena,
                robo_px,
                escala_x,
                escala_y
            ):
                caminho = extrair_rosario(espuma, id_filho, destino)
                return caminho, "Sucesso", espuma

    return None, "Limite de iterações atingido", espuma


def caminho_para_poses(caminho, theta_inicial=0.0, theta_final=None):
    if caminho is None or len(caminho) < 2:
        return np.empty((0, 3))

    poses = [[caminho[0][0], caminho[0][1], theta_inicial]]
    for i in range(1, len(caminho)):
        # Orientação de CHEGADA no ponto: mantém o robô sobre o segmento livre
        delta = caminho[i] - caminho[i - 1]
        theta = np.arctan2(delta[1], delta[0])
        poses.append([caminho[i][0], caminho[i][1], theta])

    # Orientação final escolhida com o botão direito (se houver)
    if theta_final is not None:
        poses[-1][2] = theta_final

    return np.asarray(poses)


def desenhar_plano_overlay(imagem, caminho, bolhas,
                           obstaculos, inicio, destino,
                           robo_px, escala_x, escala_y):

    if caminho is None:
        return

    ur, vr = robo_px

    def para_px(p):
        # x -> deslocamento horizontal, y -> deslocamento vertical (imagem)
        u = int(round(ur + p[0] / escala_x))
        v = int(round(vr + p[1] / escala_y))
        return u, v

    overlay = np.zeros_like(imagem)

    # Desenha as bolhas da espuma GBPF com escala independente em cada eixo
    for b in bolhas:
        centro = para_px(b.c)
        raio_x = max(1, int(round(b.r / escala_x)))
        raio_y = max(1, int(round(b.r / escala_y)))
        cv.ellipse(overlay, centro, (raio_x, raio_y), 0, 0, 360, ciano, 1)

    # Desenha os obstáculos detectados
    for poly in obstaculos:
        pts = np.array([para_px(p) for p in poly], dtype=np.int32)
        if len(pts) >= 3:
            cv.fillPoly(overlay, [pts], vermelho)

    # Desenha o caminho encontrado
    pts_caminho = np.array([para_px(p) for p in caminho], dtype=np.int32)
    if len(pts_caminho) >= 2:
        cv.polylines(overlay, [pts_caminho], False, verde, 2)

    cv.circle(overlay, para_px(inicio), 6, azul, -1)
    cv.circle(overlay, para_px(destino), 6, amarelo, -1)

    alpha = 0.5
    mask = np.any(overlay > 0, axis=2).astype(np.uint8) * 255
    mask = cv.dilate(mask, np.ones((3, 3), np.uint8))
    mask_3 = cv.merge([mask, mask, mask]).astype(np.float32) / 255.0

    imagem[:] = (
        overlay.astype(np.float32) * mask_3 +
        imagem.astype(np.float32) * (1 - mask_3) * alpha +
        imagem.astype(np.float32) * (1 - alpha)
    ).astype(np.uint8)


ser = None
rx_q = None
serial_running = None
serial_thread = None
primeira_execucao = True
pose_atual = (0.0, 0.0, 0.0)

robo_px = None
objetivo_px = None
objetivo_th_px = None
marcador_px = None
marcador_contorno = None

ultimo_caminho = None
ultimas_bolhas = None
ultimos_obstaculos = None
ultimo_inicio = None
ultimo_destino = None

trajetoria_planejada = None
trajetoria_real = []
ultima_posicao_trajetoria = None

def desenhar_trajetorias_camera(
    image,
    caminho_planejado,
    trajetoria_real,
    robo_px,
    escala_x,
    escala_y
):
    if robo_px is None:
        return image

    ur, vr = robo_px

    def mapa_para_pixel(p):
        u = int(round(ur + p[0] / escala_x))
        v = int(round(vr + p[1] / escala_y))
        return (u, v)

    if caminho_planejado is not None and len(caminho_planejado) >= 2:
        pontos = np.array(
            [mapa_para_pixel(p) for p in caminho_planejado],
            dtype=np.int32
        )

        cv.polylines(image, [pontos], False, (255, 0, 0), 3, cv.LINE_AA)
        cv.circle(image, tuple(int(c) for c in pontos[0]), 7, (255, 255, 0), -1)
        cv.circle(image, tuple(int(c) for c in pontos[-1]), 7, (0, 255, 255), -1)

        if len(trajetoria_real) >= 2:
            pontos_reais = np.array(trajetoria_real, dtype=np.int32)
            cv.polylines(image, [pontos_reais], False, (0, 255, 0), 2, cv.LINE_AA)

        cv.putText(image, "GBPF - Planejamento", (10, 85),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv.putText(image, "Trajetoria real", (10, 110),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return image

def mouse_callback(evento, x, y, flags, parametros):
    global robo_px, objetivo_px, objetivo_th_px

    # Botão direito: orientação final (aponta do destino para o clique)
    if evento == cv.EVENT_RBUTTONDOWN and objetivo_px is not None:
        objetivo_th_px = np.array([x, y], dtype=float)
        print("Orientação final definida.")
        return

    if evento != cv.EVENT_LBUTTONDOWN:
        return

    # Fallback manual se o marcador não for detectado
    if marcador_px is None and robo_px is None:
        robo_px = np.array([x, y], dtype=float)
        print(f"Posição inicial do robô definida manualmente: ({x}, {y})")
    else:
        objetivo_px = np.array([x, y], dtype=float)
        objetivo_th_px = None
        print(f"Destino selecionado: ({x}, {y})")



def inicializar_robo():
    global ser, primeira_execucao, pose_atual
    global rx_q, serial_running, serial_thread

    try:
        ser, rx_q, serial_running, serial_thread = connect(
            PORTA_SERIAL, BAUD_SERIAL
        )
        print(f"Conectado em {PORTA_SERIAL} @ {BAUD_SERIAL}.")
    except (serial.SerialException, OSError) as e:
        print(f"Falha ao abrir serial: {e}")
        return False

    if not handshake(ser, rx_q):
        print("Falha no handshake com o firmware.")
        close(ser, serial_running, serial_thread)
        ser = None
        return False

    resp = stop(ser, rx_q)
    print("Resposta ao comando de parada:", resp)

    resp = set_pose(ser, rx_q, 0.0, 0.0, 0.0)
    print("Resposta ao comando <Z,0,0,0>:", resp)

    if resp is None or not resp.startswith("<OK"):
        print("Firmware não confirmou a pose. Abortando.")
        close(ser, serial_running, serial_thread)
        ser = None
        return False

    primeira_execucao = False
    pose_atual = (0.0, 0.0, 0.0)
    return True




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
print("Botão direito: orientação final (modo postura)")
print("P: executar GBPF | M: posição/postura | K: Kalman | C: limpar | Q: sair")
modo_controle = MODO_PADRAO
usar_kalman = KALMAN_PADRAO
print(f"Modo de controle inicial: {modo_controle.upper()}")


while True:

    ret, frame = camera.read()

    if not ret:
        print("Falha na captura.")
        break

    altura, largura = frame.shape[:2]

    # Calcula a escala real convertendo a resolução da imagem para a mesa física
    escala_x = 1.0 / 5.99
    escala_y = 1.0 / 5.83

    marcador_px, marcador_contorno = detectar_marcador_vermelho(frame)

    if marcador_px is not None:
        robo_px = marcador_px.copy()

    # Detecta os obstáculos e constrói a máscara da região navegável
    if robo_px is not None:
        deteccoes, bordas_fechadas, mascara_arena, contorno_arena, bordas_canny = detectar_obstaculos(
            frame,
            robo_px,
            escala_x,
            escala_y
        )
    else:
        deteccoes = []
        bordas_fechadas = None
        mascara_arena = np.zeros((altura, largura), dtype=np.uint8)
        contorno_arena = None
        bordas_canny = None

    imagem = frame.copy()

    if contorno_arena is not None:
        cv.drawContours(imagem, [contorno_arena], -1, amarelo, 3)

    for d in deteccoes:
        pts = np.round(d["approx"]).astype(np.int32)
        cv.polylines(imagem, [pts], True, d["cor"], 2)
        cx, cy = (int(c) for c in np.round(d["centroide"]))
        cv.putText(imagem, d["nome"], (cx, cy), cv.FONT_HERSHEY_SIMPLEX, 0.5, d["cor"], 2)

    if marcador_px is not None:
        cv.circle(imagem, tuple(int(c) for c in np.round(marcador_px)), 8, verde, -1)
        cv.putText(imagem, "ROBO", (int(marcador_px[0]) + 10, int(marcador_px[1]) + 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, verde, 2)
        amarelo_px = detectar_marcador_amarelo(frame, marcador_px, escala_x, escala_y)
        desenhar_vetores(imagem, marcador_px, amarelo_px, None, escala_x, escala_y)
    elif robo_px is not None:
        cv.circle(imagem, tuple(int(c) for c in np.round(robo_px)), 7, verde, -1)
        cv.putText(imagem, "ROBO (manual)", (int(robo_px[0]) + 10, int(robo_px[1])), cv.FONT_HERSHEY_SIMPLEX, 0.5, verde, 2)

    if objetivo_px is not None:
        destino_px = tuple(int(c) for c in np.round(objetivo_px))
        cv.circle(imagem, destino_px, 7, vermelho, -1)
        if objetivo_th_px is not None:
            cv.arrowedLine(imagem, destino_px,
                           tuple(int(c) for c in np.round(objetivo_th_px)),
                           vermelho, 2, tipLength=0.2)

    # Eixos do sistema de coordenadas (x -> direita, y -> baixo) na origem do robô
    if robo_px is not None:
        o = tuple(int(c) for c in np.round(robo_px))
        cv.arrowedLine(imagem, o, (o[0] + 60, o[1]), vermelho, 1, tipLength=0.2)
        cv.putText(imagem, "x", (o[0] + 65, o[1] + 5), cv.FONT_HERSHEY_SIMPLEX, 0.6, vermelho, 2)
        cv.arrowedLine(imagem, o, (o[0], o[1] + 60), verde, 1, tipLength=0.2)
        cv.putText(imagem, "y", (o[0] + 5, o[1] + 75), cv.FONT_HERSHEY_SIMPLEX, 0.6, verde, 2)

    cv.putText(imagem, "Clique: destino | P: GBPF | M: modo | K: Kalman | C: limpar | Q: sair", (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.5, branco, 2)
    cv.putText(imagem, f"Modo: {modo_controle.upper()}", (10, 50), cv.FONT_HERSHEY_SIMPLEX, 0.6, amarelo, 2)
    cv.putText(imagem, f"Kalman: {'ON' if usar_kalman else 'OFF'}", (10, 75), cv.FONT_HERSHEY_SIMPLEX, 0.6, amarelo, 2)

    cv.imshow("Camera", imagem)

    if bordas_canny is not None:
        cv.imshow("Bordas Canny", bordas_canny)

    if bordas_fechadas is not None:
        cv.imshow("Bordas fechadas", bordas_fechadas)

    cv.imshow("Regiao navegavel", mascara_arena)

    key = cv.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("m"):
        modo_controle = "postura" if modo_controle == "posicao" else "posicao"
        print(f"Modo de controle: {modo_controle.upper()}")

    elif key == ord("k"):
        usar_kalman = not usar_kalman
        print(f"Filtro de Kalman: {'LIGADO' if usar_kalman else 'DESLIGADO'}")

    elif key == ord("c"):
        robo_px = None
        objetivo_px = None
        objetivo_th_px = None
        ultimo_caminho = None
        ultimas_bolhas = None
        ultimos_obstaculos = None

        try:
            cv.destroyWindow("Plano GBPF")
        except cv.error:
            pass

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

        # Captura os obstáculos e a máscara navegável no instante do planejamento
        deteccoes_capturadas, _, mascara_arena_capturada, _, _ = detectar_obstaculos(
            frame_capturado,
            robo_px_uso,
            escala_x,
            escala_y
        )

        inicio = np.array([0.0, 0.0])

        # Converte o destino para o sistema de imagem (x direita, y baixo)
        destino = pixel_para_mapa(
            objetivo_px,
            robo_px_uso,
            escala_x,
            escala_y
        )

        obstaculos = [
            poligono_para_mapa(
                d["approx"],
                robo_px_uso,
                escala_x,
                escala_y
            )
            for d in deteccoes_capturadas
        ]

        # Os limites x vêm da largura da imagem; os limites y vêm da altura
        xmin = -robo_px_uso[0] * escala_x
        xmax = (largura - robo_px_uso[0]) * escala_x
        ymin = -robo_px_uso[1] * escala_y
        ymax = (altura - robo_px_uso[1]) * escala_y

        limites = (xmin, xmax, ymin, ymax)

        # Calcula o mapa de distâncias até todas as regiões proibidas
        # A região externa à arena e os obstáculos internos são considerados proibidos
        dist_cm = calcular_mapa_distancias(
            mascara_arena_capturada,
            escala_x,
            escala_y
        )

        # Executa o GBPF utilizando o mapa de distâncias para limitar os raios das bolhas
        caminho, status_gbpf, bolhas = gbpf(
            inicio,
            destino,
            obstaculos,
            limites,
            mascara_arena_capturada,
            robo_px_uso,
            escala_x,
            escala_y,
            dist_cm
        )

        print("Resultado do algoritmo:", status_gbpf)

        if caminho is not None:

            theta0 = medir_orientacao(camera, escala_x, escala_y)
            if theta0 is None:
                print("Marcadores vermelho/amarelo não detectados; sem orientação.")
                continue

            theta_final = None
            if objetivo_th_px is not None:
                theta_final = angulo_vetor(objetivo_px, objetivo_th_px,
                                           escala_x, escala_y)

            poses = caminho_para_poses(caminho, theta0, theta_final)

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
            cv.waitKey(1)

            poses_exibicao = poses.copy()
            poses_exibicao[:, 0:2] /= 100.0
            poses_exibicao[:, 2] = np.degrees(poses_exibicao[:, 2])

            print("Poses [x_m, y_m, theta_deg] (x direita, y baixo):")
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

            confirmacao = input(
                f"Modo {modo_controle.upper()} | Kalman {'ON' if usar_kalman else 'OFF'}"
                " — enviar waypoints e iniciar missão? (s/N): "
            ).strip().lower()

            if confirmacao == "s":
                try:
                    ok, msg = start_mission(
                        ser,
                        rx_q,
                        poses.tolist(),
                        camera,
                        robo_px_uso.copy(),
                        escala_x,
                        escala_y,
                        modo=modo_controle,
                        caminho_planejado_cm=caminho.copy(),
                        imagem_plano=imagem_plano.copy(),
                        theta_inicial_deg=mt.degrees(theta0),
                        usar_kalman=usar_kalman
                    )
                    print(msg)

                except (serial.SerialException, OSError) as e:
                    print(f"Erro serial: {e}")
                    send_v(ser, 0.0, 0.0)

camera.release()

if ser is not None:
    try:
        send_v(ser, 0.0, 0.0)
        if rx_q is not None:
            stop(ser, rx_q)
    except Exception:
        pass

    if serial_running is not None and serial_thread is not None:
        close(ser, serial_running, serial_thread)
    elif ser.is_open:
        ser.close()

cv.destroyAllWindows()