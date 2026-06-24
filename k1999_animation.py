"""
DeepLine - Animacao K1999 / Trajetoria Otima (AWS DeepRacer)
TCC - Pedro Victor Venancio dos Santos

Video curto (~11 s) que mostra, na ordem do roteiro:
  1. As bordas de uma curva fechada (hairpin / "U").
  2. A linha central pontilhada (Baseline).
  3. A linha central "esticando" como um elastico ate tangenciar o apice
     -> Linha Otima K1999 (colorida pelo perfil de velocidade, igual ao app.py).
  4. Um carro percorrendo rapidamente a linha K1999.
  5. No apice, pisca "+1.0 Reward" e "Target Speed".

IMPORTANTE: a deformacao NAO e falsa. Usamos o MESMO algoritmo elastico do
projeto (optimizar_k1999_real, de app.py), capturando estados intermediarios
da otimizacao para animar a relaxacao real da linha.

--------------------------------------------------------------------------
COMO RENDERIZAR
--------------------------------------------------------------------------
  Alta qualidade (1080p, p/ o slide):
      manim -qh k1999_animation.py K1999Trajetoria
  Previa rapida:
      manim -ql k1999_animation.py K1999Trajetoria

  O .mp4 e salvo em:
      media/videos/k1999_animation/<qualidade>/K1999Trajetoria.mp4
--------------------------------------------------------------------------
"""

import shutil
import numpy as np
from manim import *

# --- ffmpeg: usa o binario do imageio-ffmpeg se nao houver ffmpeg no PATH ---
if shutil.which("ffmpeg") is None:
    try:
        import imageio_ffmpeg
        config.ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

# Fundo branco (tema claro)
config.background_color = "#FFFFFF"

# Cores (tema claro)
COR_TEXTO = "#1E2228"     # textos escuros (titulo etc.)
COR_BORDA = "#2C313A"     # bordas da pista (escuras sobre fundo claro)
COR_ASFALTO = "#DCE0E6"   # asfalto: cinza claro (NAO branco)
COR_BASE = "#717A88"      # linha central pontilhada
COR_REWARD = "#0F8A3C"    # "+1.0 Reward" (verde escuro)
COR_SPEED = "#C77400"     # "Target Speed" (ambar)
COR_APEX = "#0F8A3C"      # marcador do apice (zona de recompensa)
COR_K1999 = "#16A34A"     # linha K1999 durante a deformacao

# =============================================================================
# 1. GEOMETRIA DA PISTA (hairpin / curva em "U")
# =============================================================================
TRACK_WIDTH = 1.30        # largura da pista (m)
CURVE_RADIUS = 1.45       # raio da linha central na curva (m)
STRAIGHT_LEN = 3.0        # comprimento das retas de entrada/saida (m)
N_STR = 16                # nº de pontos por reta
N_CUR = 64                # nº de pontos na curva


def build_track():
    """Gera linha central + bordas interna/externa de um hairpin (abre p/ esquerda)."""
    R = CURVE_RADIUS
    # Reta superior: y = +R, x de -STRAIGHT_LEN -> 0 (esq -> dir)
    top = np.column_stack([
        np.linspace(-STRAIGHT_LEN, 0.0, N_STR, endpoint=False),
        np.full(N_STR, R),
    ])
    # Curva: centro (0,0), de +90deg a -90deg (horario, passando pela direita)
    th = np.linspace(np.pi / 2, -np.pi / 2, N_CUR, endpoint=False)
    curve = np.column_stack([R * np.cos(th), R * np.sin(th)])
    # Reta inferior: y = -R, x de 0 -> -STRAIGHT_LEN (dir -> esq)
    bot = np.column_stack([
        np.linspace(0.0, -STRAIGHT_LEN, N_STR, endpoint=True),
        np.full(N_STR, -R),
    ])
    center = np.vstack([top, curve, bot])

    # Normal "a direita" do sentido de marcha = lado de dentro do U (consistente)
    t = np.gradient(center, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    right_normal = np.column_stack([t[:, 1], -t[:, 0]])

    inner = center + right_normal * (TRACK_WIDTH / 2.0)   # borda interna
    outer = center - right_normal * (TRACK_WIDTH / 2.0)   # borda externa
    return center, inner, outer


# =============================================================================
# 2. ALGORITMO K1999 (o "elastico") - mesma logica de app.py, versao aberta
# =============================================================================
def optimize_k1999(center, inner, outer, iterations=1600, car_margin=0.06,
                   n_anchor=2, n_snapshots=34):
    """
    Otimiza a trajetoria (mesma ideia do optimizar_k1999_real): cada ponto e
    puxado para o meio dos vizinhos e projetado na secao transversal segura da
    pista. Como o traçado e ABERTO (hairpin), as pontas ficam ancoradas e nao
    ha 'wrap-around'.
    Retorna (linha_otimizada, lista_de_snapshots) para animar a relaxacao.
    """
    opt = np.copy(center)
    n = len(center)

    # Encolhe a pista pela margem do carro (mesmo passo do app.py)
    w = outer - inner
    wlen = np.linalg.norm(w, axis=1, keepdims=True)
    wdir = np.divide(w, wlen, out=np.zeros_like(w), where=wlen > 0)
    safe_inner = inner + wdir * car_margin
    safe_outer = outer - wdir * car_margin

    # Agenda de snapshots densa no inicio -> sensacao de elastico
    sched = set(np.unique(np.round(np.geomspace(1, iterations, n_snapshots)).astype(int)))
    snaps = [np.copy(opt)]

    for it in range(1, iterations + 1):
        new = np.copy(opt)
        for i in range(n_anchor, n - n_anchor):
            target = (opt[i - 1] + opt[i + 1]) / 2.0  # reta = meio dos vizinhos
            A = safe_inner[i]
            B = safe_outer[i]
            AB = B - A
            denom = np.dot(AB, AB)
            t = np.dot(target - A, AB) / denom if denom > 0 else 0.0
            t = max(0.0, min(1.0, t))              # restringe a pista
            new[i] = A + t * AB
        opt = new
        if it in sched:
            snaps.append(np.copy(opt))
    return opt, snaps


# =============================================================================
# 3. FISICA: perfil de velocidade (forca centripeta) - igual ao app.py
# =============================================================================
def circumradius(p1, p2, p3):
    a = np.linalg.norm(p2 - p3)
    b = np.linalg.norm(p1 - p3)
    c = np.linalg.norm(p1 - p2)
    s = (a + b + c) / 2.0
    area2 = s * (s - a) * (s - b) * (s - c)
    if area2 <= 1e-10:
        return 999.0
    return (a * b * c) / (4.0 * np.sqrt(area2))


def velocity_profile(line, max_speed=4.0, min_speed=1.0, mu=0.7, g=9.81):
    n = len(line)
    v = np.zeros(n)
    for i in range(n):
        p1 = line[max(i - 1, 0)]
        p2 = line[i]
        p3 = line[min(i + 1, n - 1)]
        r = circumradius(p1, p2, p3)
        v[i] = min(max_speed, max(min_speed, np.sqrt(mu * g * r)))
    return v


def speed_color(t):
    """Cor pela velocidade: amarelo = lento (apice), verde = rapido (retas).
    Mantem o destaque 'verde/amarelo' da linha otima."""
    t = float(np.clip(t, 0.0, 1.0))
    # tema claro: ambar = lento (apice), verde = rapido (retas)
    stops = [(0.0, (214, 128, 12)), (0.5, (150, 170, 40)), (1.0, (22, 163, 74))]
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            rgb = [int(round(c0[k] + (c1[k] - c0[k]) * f)) for k in range(3)]
            return "#{:02X}{:02X}{:02X}".format(*rgb)
    return "#16A34A"


# =============================================================================
# 4. CENA
# =============================================================================
class K1999Trajetoria(Scene):
    def construct(self):
        center, inner, outer = build_track()
        opt, snaps = optimize_k1999(center, inner, outer)
        speed = velocity_profile(opt)

        # --- transforma coordenadas da pista -> coordenadas de cena ---
        # (deixa espaco a direita p/ o texto de recompensa)
        allpts = np.vstack([inner, outer])
        mins, maxs = allpts.min(axis=0), allpts.max(axis=0)
        track_c = (mins + maxs) / 2.0
        track_w, track_h = (maxs - mins)
        s = min(8.4 / track_w, 6.2 / track_h)
        target_c = np.array([-1.8, 0.15])

        def TS(arr2d):
            a = np.atleast_2d(np.asarray(arr2d, dtype=float))
            xy = (a - track_c) * s + target_c
            return np.column_stack([xy, np.zeros(len(xy))])

        # --- mobjects da pista ---
        road = VMobject(fill_color=COR_ASFALTO, fill_opacity=1.0, stroke_width=0)
        road.set_points_as_corners(np.vstack([TS(outer), TS(inner)[::-1]]))
        road.set_z_index(0)

        inner_m = VMobject(stroke_color=COR_BORDA, stroke_width=5).set_z_index(1)
        inner_m.set_points_as_corners(TS(inner))
        outer_m = VMobject(stroke_color=COR_BORDA, stroke_width=5).set_z_index(1)
        outer_m.set_points_as_corners(TS(outer))

        # --- linha central pontilhada (Baseline) ---
        center_m = VMobject().set_points_as_corners(TS(center))
        baseline = DashedVMobject(center_m, num_dashes=46, dashed_ratio=0.55)
        baseline.set_stroke(color=COR_BASE, width=4).set_z_index(2)

        # --- normalizacao da velocidade p/ colorir a linha (perfil fisico) ---
        vmin, vmax = float(speed.min()), float(speed.max())

        # --- linha K1999 (comeca igual ao centro; sera "esticada") ---
        race = VMobject(stroke_width=7).set_z_index(3)
        race.set_points_as_corners(TS(center))
        race.set_color(COR_K1999)

        snaps_scene = [TS(s_) for s_ in snaps]

        def morpher(mob, alpha):
            pos = alpha * (len(snaps_scene) - 1)
            i = min(int(np.floor(pos)), len(snaps_scene) - 2)
            f = pos - i
            pts = snaps_scene[i] * (1 - f) + snaps_scene[i + 1] * f
            mob.set_points_as_corners(pts)

        # --- apice: ponto da curva que mais tangencia a borda interna ---
        cstart, cend = N_STR, N_STR + N_CUR
        d_inner = np.linalg.norm(opt[cstart:cend] - inner[cstart:cend], axis=1)
        apex = cstart + int(np.argmin(d_inner))

        opt_scene = TS(opt)
        path_1 = VMobject().set_points_as_corners(opt_scene[:apex + 1])
        path_2 = VMobject().set_points_as_corners(opt_scene[apex:])
        apex_pt = opt_scene[apex]

        # linha K1999 ja colorida pelo perfil de velocidade (como o scatter do app.py)
        seg = VGroup(*[
            Line(opt_scene[i], opt_scene[i + 1],
                 stroke_color=speed_color((speed[i] - vmin) / (vmax - vmin + 1e-9)),
                 stroke_width=8)
            for i in range(len(opt_scene) - 1)
        ]).set_z_index(3)

        # --- carro ---
        car = VGroup(
            Dot(radius=0.26, color="#1F2630", fill_opacity=0.18),
            Dot(radius=0.13, color="#1F2630"),
        ).set_z_index(10)
        car.move_to(opt_scene[0])

        # --- textos / rotulos ---
        title = Text("DeepLine — Trajetória K1999", weight=BOLD, color=COR_TEXTO).scale(0.46)
        title.to_edge(UP, buff=0.18).set_z_index(5)

        p_top = TS(center[N_STR // 2])[0]
        lbl_base = Text("Baseline (linha central)", color=COR_BASE).scale(0.40)
        lbl_base.next_to([p_top[0], p_top[1], 0], UP, buff=0.12).set_z_index(5)

        # rotulo abaixo da borda externa da reta inferior (longe das pontilhadas)
        p_bot = TS(outer[N_STR + N_CUR + N_STR // 2])[0]
        lbl_k = Text("Linha Ótima K1999", color="#15803D", weight=BOLD).scale(0.42)
        lbl_k.next_to([p_bot[0], p_bot[1], 0], DOWN, buff=0.22).set_z_index(5)

        apex_dot = Dot(point=apex_pt, radius=0.085, color=COR_APEX).set_z_index(11)
        reward = VGroup(
            Text("+1.0 Reward", color=COR_REWARD, weight=BOLD),
            Text("Target Speed", color=COR_SPEED, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).scale(0.58)
        reward.next_to([apex_pt[0], apex_pt[1], 0], RIGHT, buff=0.55).set_z_index(11)

        # =====================================================================
        # SEQUENCIA DE ANIMACAO  (~11 s)
        # =====================================================================
        # 1) titulo + bordas da pista
        self.play(FadeIn(title, shift=DOWN * 0.15), run_time=0.5)
        self.play(FadeIn(road), Create(outer_m), Create(inner_m), run_time=1.5)

        # 2) linha central pontilhada (Baseline)
        self.play(Create(baseline), FadeIn(lbl_base, shift=UP * 0.1), run_time=1.2)

        # 3) o "elastico" K1999 (deformacao real do otimizador)
        self.play(FadeIn(race), run_time=0.3)
        self.play(UpdateFromAlphaFunc(race, morpher), run_time=2.2,
                  rate_func=rate_functions.ease_in_out_sine)
        # revela o perfil de velocidade (verde=rapido nas retas, amarelo=lento no apice)
        self.play(FadeOut(race), FadeIn(seg), FadeIn(lbl_k, shift=DOWN * 0.1), run_time=0.7)

        # 4) carro percorre a linha K1999
        self.play(FadeIn(car, scale=0.5), run_time=0.3)
        self.play(MoveAlongPath(car, path_1), rate_func=rate_functions.linear, run_time=1.5)

        # 5) APICE: pisca a recompensa (funcao de recompensa ativada)
        self.play(
            FadeIn(apex_dot, scale=0.4),
            Flash(apex_pt, color=COR_REWARD, line_length=0.22,
                  num_lines=14, flash_radius=0.38),
            run_time=0.45,
        )
        self.play(FadeIn(reward, shift=RIGHT * 0.12), run_time=0.3)
        self.play(reward.animate.set_opacity(0.12),
                  rate_func=rate_functions.there_and_back, run_time=0.55)

        # carro segue ate o fim
        self.play(MoveAlongPath(car, path_2), rate_func=rate_functions.linear, run_time=1.5)
        self.play(FadeOut(reward), FadeOut(apex_dot), run_time=0.4)
        self.wait(0.4)
