# Créditos
- Ideia inspirada num vídeo de referência enviado pelo usuário (2026 | 2027). Boneco, cenário 3D, fogo, letras e sons são nossos.
- Texturas: Poly Haven (CC0), em `../duas-dores/assets/texturas`.
- Sons de fogo (CC0, do pacote Ubuntu `cdogs-sdl-data`): `flamer.ogg` de shastrocks (freesound 182119), `flamer_switch.ogg` de tompallant (260448) e Nic3_one (166546), `fireball.ogg` de Julien Matthey (105016), `gas_leak.ogg` de davidou (88495).
- Versão 3 (todos CC0): fogueira, passos, impactos, tecido e chiado do pacote npm `game-sound-effects` 0.2.5 (Kenney e autores do OpenGameArt); sopros, batida grave e toque de vidro do `@fastmotion/sfx` 0.7.0 (SFX Kit by Wyzowl). `fireball.ogg` continua em uso; `flamer*` e `gas_leak` só na versão 2.
- Outros sons: ver `../duas-dores/assets/CREDITOS.md`.
- Fontes: Coolvetica (Typodermic Desktop EULA) e Creato Display (SIL OFL), fora do git. Sem elas o código usa League Gothic (OFL).

Refazer: `python mundo.py g 100 64` (fogo1-3 podem ser em 50%), `python fogo.py g/fogo.npz` (simulacao do fogo), `python filme.py g mudo.mp4`, `python sons.py fx.wav` e juntar com ffmpeg. Tempos e poses em `cena.py`.
