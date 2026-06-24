# DeepLine 🏎️🏁

**Visualização animada do algoritmo K1999 (AWS DeepRacer) — feita com Manim.**

DeepLine gera vídeos curtos e didáticos que mostram, visualmente, como a
trajetória **K1999** transforma a linha central da pista (*baseline*) na
**linha ótima de corrida**, cortando as curvas pelo ápice — e colore essa linha
pelo **perfil de velocidade** (verde = rápido nas retas, âmbar = lento nas
curvas). Material de apoio para o TCC sobre otimização de trajetórias no AWS
DeepRacer.

> Autor: **Pedro Victor Venâncio dos Santos**

---

## ✨ O que os vídeos mostram

1. As bordas da pista + a linha central pontilhada (*baseline*).
2. O **"elástico" K1999** esticando a linha até tangenciar o ápice — usando o
   **mesmo algoritmo** do otimizador do projeto (versão vetorizada, 10000
   iterações), animando os estados reais da convergência.
3. A linha ótima colorida pelo **perfil de velocidade** (física de força
   centrípeta + *lookahead* de frenagem).
4. Um carro percorrendo a linha; no ápice, pisca **"+1.0 Reward" / "Target
   Speed"** (a função de recompensa ativada pelo acerto geométrico).

Tema claro: fundo branco, asfalto cinza claro, ótimo para slides.

---

## 🎬 Cenas disponíveis

| Arquivo | Cena | Descrição |
|---|---|---|
| `k1999_animation.py` | `K1999Trajetoria` | Curva "U" (hairpin) didática |
| `k1999_tracks.py` | `K1999Reinvent` | Pista real re:Invent |
| `k1999_tracks.py` | `K1999Tokyo` | Pista real Tokyo Training Track |
| `k1999_tracks.py` | `K1999Summit` | Pista real 2022 Summit Speedway |

---

## 🎥 Vídeos prontos

Os 4 vídeos finais (1080p · 60fps · tema claro) estão em **`videos/`**:

- `videos/K1999Trajetoria.mp4` — curva didática (hairpin)
- `videos/K1999Reinvent.mp4` — pista re:Invent
- `videos/K1999Tokyo.mp4` — pista Tokyo Training Track
- `videos/K1999Summit.mp4` — pista 2022 Summit Speedway

---

## 🚀 Como renderizar

```bash
# ambiente (já criado em venv/)
venv\Scripts\activate

# alta qualidade (1080p, para o slide)
manim -qh k1999_tracks.py K1999Tokyo

# prévia rápida
manim -ql k1999_tracks.py K1999Tokyo
```

Os `.mp4` saem em `media/videos/<arquivo>/1080p60/<Cena>.mp4`.

> Dica: no Windows, **renderize em primeiro plano** (não em background) — o
> Manim pode travar no subprocesso do ffmpeg se for jogado para segundo plano.

---

## 🧩 Pipeline de cada pista (em `k1999_tracks.py`)

`load_track` → `resample_closed` (waypoints uniformes) → **otimização K1999**
→ `smooth_closed` (suaviza e tira as "pontas" das curvas fechadas) →
`clamp_to_track` (garante a linha dentro das bordas).

Espelha o otimizador offline original (Streamlit):
**[deepraceroptimization](https://github.com/PedroVenanci0/deepraceroptimization)**.
