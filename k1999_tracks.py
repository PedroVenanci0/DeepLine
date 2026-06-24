"""
DeepLine - Animacao K1999 em PISTAS REAIS do AWS DeepRacer (TCC - Pedro V. V. dos Santos).

Mesma ideia do k1999_animation.py (o hairpin didatico), mas agora rodando o
otimizador K1999 nos arquivos .npy reais (re:Invent, Tokyo, Summit). O elastico,
o perfil de velocidade e as bordas sao todos REAIS:
  - bordas interna/externa vem direto do .npy (colunas 2:4 e 4:6);
  - o "elastico" e o MESMO algoritmo do app.py (optimizar_k1999_real), aqui
    vetorizado (e Jacobi: le o estado antigo, escreve o novo), entao roda as
    10000 iteracoes igual ao app.py em fracao de segundo;
  - a cor da linha = perfil de velocidade (forca centripeta + lookahead), igual
    ao scatter RdYlGn do app.py (verde=rapido, amarelo=lento no apice).

--------------------------------------------------------------------------
COMO RENDERIZAR (uma cena por pista)
--------------------------------------------------------------------------
  manim -qh k1999_tracks.py K1999Reinvent
  manim -qh k1999_tracks.py K1999Tokyo
  manim -qh k1999_tracks.py K1999Summit      # bonus

  Previa rapida: troque -qh por -ql
  Saida: media/videos/k1999_tracks/1080p60/<NomeDaCena>.mp4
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

config.background_color = "#FFFFFF"        # fundo branco

# --- tema claro ---
COR_TEXTO = "#1E2228"     # textos escuros (titulo etc.)
COR_BORDA = "#2C313A"     # bordas da pista (escuras sobre fundo claro)
COR_ASFALTO = "#DCE0E6"   # asfalto: cinza claro (NAO branco)
COR_BASE = "#717A88"      # linha central pontilhada
COR_REWARD = "#0F8A3C"    # "+1.0 Reward" (verde escuro)
COR_SPEED = "#C77400"     # "Target Speed" (ambar)
COR_K1999 = "#16A34A"     # linha K1999 (verde)


# =============================================================================
# Dados da pista
# =============================================================================
def load_track(path):
    """Le o .npy (N,6) e limpa: remove ponto de fechamento duplicado e pontos
    consecutivos degenerados (passo ~0)."""
    a = np.load(path, allow_pickle=True).astype(float)
    if np.linalg.norm(a[0, :2] - a[-1, :2]) < 1e-6:
        a = a[:-1]
    keep = [0]
    for i in range(1, len(a)):
        if np.linalg.norm(a[i, :2] - a[keep[-1], :2]) > 1e-3:
            keep.append(i)
    a = a[keep]
    return a[:, 0:2].copy(), a[:, 2:4].copy(), a[:, 4:6].copy()


def resample_closed(center, inner, outer, spacing=0.045):
    """Reamostra a pista (fechada) com espaçamento uniforme ao longo do arco.
    Waypoints densos => o otimizador produz uma linha bem mais suave."""
    ce = np.vstack([center, center[:1]])
    seg = np.linalg.norm(np.diff(ce, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    n_new = max(len(center), int(round(total / spacing)))
    si = np.linspace(0, total, n_new, endpoint=False)

    def itp(a):
        ae = np.vstack([a, a[:1]])
        return np.column_stack([np.interp(si, s, ae[:, d]) for d in range(a.shape[1])])

    return itp(center), itp(inner), itp(outer)


def smooth_closed(arr, w=7, passes=1):
    """Média móvel periódica (suaviza a linha sem mexer no comprimento)."""
    if w < 3:
        return arr
    arr = np.atleast_2d(arr.T).T if arr.ndim == 1 else arr
    k = np.ones(w) / w
    h = w // 2
    for _ in range(passes):
        ext = np.vstack([arr[-h:], arr, arr[:h]])
        arr = np.column_stack([np.convolve(ext[:, d], k, mode="valid") for d in range(arr.shape[1])])
    return arr


def clamp_to_track(o, inner, outer, edge_margin=0.02):
    """Rede de seguranca: empurra de volta SO os pontos que sairiam da pista
    (a suavizacao raramente faz isso), preservando os demais intactos."""
    cen = (inner + outer) / 2.0
    u = outer - inner
    ulen = np.linalg.norm(u, axis=1, keepdims=True)
    un = np.divide(u, ulen, out=np.zeros_like(u), where=ulen > 0)
    half = ulen[:, 0] / 2.0 - edge_margin
    off = np.sum((o - cen) * un, axis=1)
    excess = off - np.clip(off, -half, half)
    return o - excess[:, None] * un


# =============================================================================
# K1999 (o "elastico") - identico ao app.py, porem vetorizado (loop fechado)
# =============================================================================
def optimize_k1999_closed(center, inner, outer, iterations=10000,
                          car_margin=0.05, n_snapshots=36):
    opt = np.copy(center)
    n = len(center)

    w = outer - inner
    wlen = np.linalg.norm(w, axis=1, keepdims=True)
    wdir = np.divide(w, wlen, out=np.zeros_like(w), where=wlen > 0)
    A = inner + wdir * car_margin           # borda interna segura
    B = outer - wdir * car_margin           # borda externa segura
    AB = B - A
    denom = np.sum(AB * AB, axis=1)
    denom[denom == 0] = 1.0

    sched = set(np.unique(np.round(np.geomspace(1, iterations, n_snapshots)).astype(int)))
    snaps = [np.copy(opt)]

    for it in range(1, iterations + 1):
        target = (np.roll(opt, 1, axis=0) + np.roll(opt, -1, axis=0)) / 2.0
        t = np.clip(np.sum((target - A) * AB, axis=1) / denom, 0.0, 1.0)
        opt = A + t[:, None] * AB
        if it in sched:
            snaps.append(np.copy(opt))
    return opt, snaps


# =============================================================================
# Fisica: perfil de velocidade (forca centripeta + lookahead) - igual ao app.py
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


def velocity_profile_closed(line, max_speed=4.0, min_speed=1.0, mu=0.7, g=9.81,
                            lookahead=6, accel=0.4):
    n = len(line)
    v_ideal = np.zeros(n)
    for i in range(n):
        r = circumradius(line[i - 1], line[i], line[(i + 1) % n])
        v_ideal[i] = min(max_speed, max(min_speed, np.sqrt(mu * g * r)))

    v_profile = np.copy(v_ideal)            # frenagem antecipada (lookahead)
    for i in range(n):
        m = v_ideal[i]
        for j in range(1, lookahead + 1):
            m = min(m, v_ideal[(i + j) % n])
        v_profile[i] = min(v_ideal[i], m * 1.3)

    v_final = np.copy(v_profile)            # aceleracao limitada (lookbehind)
    for _ in range(2):
        for i in range(n):
            v_final[i] = min(v_profile[i], v_final[i - 1] + accel)
            v_final[i] = min(max_speed, max(min_speed, v_final[i]))
    return v_final


def speed_color(t):
    """amarelo = lento (apice), verde = rapido (retas)."""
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
# Cena base (parametrizada por pista)
# =============================================================================
class K1999TrackScene(Scene):
    track_file = None
    titulo = "DeepLine — K1999"
    iterations = 10000
    spacing = 0.045     # reamostragem (m) -> linha mais suave
    smooth_w = 7        # janela da suavizacao final

    def construct(self):
        center, inner, outer = load_track(self.track_file)
        center, inner, outer = resample_closed(center, inner, outer, self.spacing)
        opt, snaps = optimize_k1999_closed(center, inner, outer, iterations=self.iterations)
        # suaviza a linha (remove o "biquinho" do projetor) e garante dentro da pista
        opt = clamp_to_track(smooth_closed(opt, self.smooth_w, 1), inner, outer)
        snaps = snaps + [opt]      # o morph termina exatamente na linha final suave
        lookahead = max(6, int(round(0.7 / self.spacing)))
        speed = smooth_closed(velocity_profile_closed(opt, lookahead=lookahead), 5, 1)[:, 0]
        n = len(center)

        # gira a pista p/ o apice (ponto mais lento) cair a ~55% da volta do carro
        apex0 = int(np.argmin(speed))
        k = int(0.55 * n) - apex0
        center, inner, outer = (np.roll(a, k, axis=0) for a in (center, inner, outer))
        opt = np.roll(opt, k, axis=0)
        speed = np.roll(speed, k, axis=0)
        snaps = [np.roll(s, k, axis=0) for s in snaps]
        apex = int(0.55 * n)

        # --- transformacao pista -> cena (ajusta a pista inteira ao quadro) ---
        allpts = np.vstack([inner, outer])
        mins, maxs = allpts.min(0), allpts.max(0)
        tc = (mins + maxs) / 2.0
        tw, th = (maxs - mins)
        s = min(12.6 / tw, 6.5 / th)
        target = np.array([0.0, -0.25])

        def TS(arr):
            arr = np.atleast_2d(np.asarray(arr, float))
            xy = (arr - tc) * s + target
            return np.column_stack([xy, np.zeros(len(xy))])

        inner_s, outer_s = TS(inner), TS(outer)
        center_s, opt_s = TS(center), TS(opt)

        def loop(a):
            return np.vstack([a, a[:1]])

        # --- superficie da pista (quads por segmento: robusto p/ qualquer forma) ---
        road = VGroup(*[
            Polygon(inner_s[i], outer_s[i], outer_s[(i + 1) % n], inner_s[(i + 1) % n],
                    stroke_width=0, fill_color=COR_ASFALTO, fill_opacity=1.0)
            for i in range(n)
        ]).set_z_index(0)

        inner_m = VMobject(stroke_color=COR_BORDA, stroke_width=4).set_z_index(1)
        inner_m.set_points_as_corners(loop(inner_s))
        outer_m = VMobject(stroke_color=COR_BORDA, stroke_width=4).set_z_index(1)
        outer_m.set_points_as_corners(loop(outer_s))

        center_m = VMobject().set_points_as_corners(loop(center_s))
        baseline = DashedVMobject(center_m, num_dashes=max(48, n // 2), dashed_ratio=0.5)
        baseline.set_stroke(color=COR_BASE, width=3).set_z_index(2)

        # --- linha K1999 colorida pela velocidade ---
        vmin, vmax = float(speed.min()), float(speed.max())

        def sc(i):
            return speed_color((speed[i] - vmin) / (vmax - vmin + 1e-9))

        seg = VGroup(*[
            Line(opt_s[i], opt_s[(i + 1) % n], stroke_color=sc(i), stroke_width=7)
            for i in range(n)
        ]).set_z_index(3)

        # --- linha que sera "esticada" (verde solido durante o morph) ---
        race = VMobject(stroke_width=6).set_z_index(3)
        race.set_points_as_corners(loop(center_s))
        race.set_color(COR_K1999)
        snaps_s = [loop(TS(sn)) for sn in snaps]

        def morpher(mob, alpha):
            pos = alpha * (len(snaps_s) - 1)
            i = min(int(np.floor(pos)), len(snaps_s) - 2)
            f = pos - i
            mob.set_points_as_corners(snaps_s[i] * (1 - f) + snaps_s[i + 1] * f)

        # --- trajeto do carro (volta completa, dividida no apice) ---
        path_pts = loop(opt_s)
        path_1 = VMobject().set_points_as_corners(path_pts[:apex + 1])
        path_2 = VMobject().set_points_as_corners(path_pts[apex:])
        apex_pt = opt_s[apex]

        car = VGroup(
            Dot(radius=0.22, color="#1F2630", fill_opacity=0.18),
            Dot(radius=0.11, color="#1F2630"),
        ).set_z_index(10)
        car.move_to(path_pts[0])

        # --- apice + recompensa (texto fora da pista, com fundo translucido) ---
        apex_dot = Dot(point=apex_pt, radius=0.09, color=COR_REWARD).set_z_index(11)
        # texto da recompensa apontando p/ DENTRO da pista (infield vazio) -> nunca corta
        centroid = TS(center.mean(0))[0]
        inward = centroid - apex_pt
        inward = inward / (np.linalg.norm(inward) + 1e-9)
        rpos = apex_pt + inward * 1.35
        rpos[0] = float(np.clip(rpos[0], -4.8, 4.8))
        rpos[1] = float(np.clip(rpos[1], -2.7, 2.9))

        reward_txt = VGroup(
            Text("+1.0 Reward", color=COR_REWARD, weight=BOLD),
            Text("Target Speed", color=COR_SPEED, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.13).scale(0.5)
        reward_bg = SurroundingRectangle(reward_txt, buff=0.16, corner_radius=0.1,
                                         fill_color="#FFFFFF", fill_opacity=0.78,
                                         stroke_color="#C2C8D0", stroke_width=1)
        reward = VGroup(reward_bg, reward_txt).move_to([rpos[0], rpos[1], 0]).set_z_index(12)

        # --- titulo + legenda ---
        title = Text(self.titulo, weight=BOLD, color=COR_TEXTO).scale(0.5)
        title.to_edge(UP, buff=0.16).set_z_index(8)

        sw1 = DashedLine([-0.26, 0, 0], [0.26, 0, 0], dash_length=0.07).set_stroke(COR_BASE, 3)
        row1 = VGroup(sw1, Text("Baseline (centro da pista)", color=COR_BASE).scale(0.34)) \
            .arrange(RIGHT, buff=0.18)
        xs = np.linspace(-0.26, 0.26, 4)
        cols = ["#16A34A", "#8BA017", "#D6800C"]
        sw2 = VGroup(*[Line([xs[j], 0, 0], [xs[j + 1], 0, 0], stroke_width=6, stroke_color=cols[j])
                       for j in range(3)])
        row2 = VGroup(sw2, Text("Linha K1999  (cor = velocidade)", color="#15803D").scale(0.34)) \
            .arrange(RIGHT, buff=0.18)
        leg_items = VGroup(row1, row2).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        leg_bg = SurroundingRectangle(leg_items, buff=0.18, corner_radius=0.1,
                                      fill_color="#F4F6F9", fill_opacity=0.92,
                                      stroke_color="#C2C8D0", stroke_width=1)
        legend = VGroup(leg_bg, leg_items).to_corner(UL, buff=0.28).set_z_index(8)

        # =====================================================================
        # SEQUENCIA  (~13 s)
        # =====================================================================
        self.play(FadeIn(title, shift=DOWN * 0.15), run_time=0.5)
        self.play(FadeIn(road), Create(outer_m), Create(inner_m), run_time=1.4)
        self.play(Create(baseline), FadeIn(legend), run_time=1.0)

        self.play(FadeIn(race), run_time=0.3)
        self.play(UpdateFromAlphaFunc(race, morpher), run_time=2.2,
                  rate_func=rate_functions.ease_in_out_sine)
        self.play(FadeOut(race), FadeIn(seg), run_time=0.6)

        self.play(FadeIn(car, scale=0.5), run_time=0.3)
        self.play(MoveAlongPath(car, path_1), rate_func=rate_functions.linear, run_time=1.8)
        self.play(
            FadeIn(apex_dot, scale=0.4),
            Flash(apex_pt, color=COR_REWARD, line_length=0.22, num_lines=14, flash_radius=0.38),
            run_time=0.45,
        )
        self.play(FadeIn(reward, shift=np.array([float(inward[0]), float(inward[1]), 0.0]) * 0.15),
                  run_time=0.3)
        self.play(reward_txt.animate.set_opacity(0.28),
                  rate_func=rate_functions.there_and_back, run_time=0.5)
        self.play(MoveAlongPath(car, path_2), rate_func=rate_functions.linear, run_time=2.0)
        self.play(FadeOut(reward), FadeOut(apex_dot), run_time=0.4)
        self.wait(0.4)


# =============================================================================
# Cenas por pista
# =============================================================================
class K1999Reinvent(K1999TrackScene):
    track_file = "tracks/reinvent_base.npy"
    titulo = "DeepLine — re:Invent (K1999)"


class K1999Tokyo(K1999TrackScene):
    track_file = "tracks/Tokyo_Training_track.npy"
    titulo = "DeepLine — Tokyo Training Track (K1999)"


class K1999Summit(K1999TrackScene):
    track_file = "tracks/2022_summit_speedway.npy"
    titulo = "DeepLine — 2022 Summit Speedway (K1999)"
