"""Ritmo do video: converte tempo do video <-> tempo da animacao. Menor que 1 = mais devagar."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.ndimage import gaussian_filter1d
import render as R
FIM = R.ti+4.35
TRECHOS = [(0, .45), (.36, .92), (R.TA_PULO, 1.0), (R.ti+.9, .92)]   # so a abertura respira; a acao e em velocidade real
_t = np.arange(0, FIM+.001, .001); _r = np.ones_like(_t)
for a, v in TRECHOS: _r[_t >= a] = v
_r = gaussian_filter1d(_r, 50, mode="nearest")
_T = np.concatenate([[0], np.cumsum(.001/_r[:-1])]); DUR = float(np.floor(_T[-1]*30)/30)
def cena(T): return np.interp(T, _T, _t)
def video(t): return float(np.interp(t, _t, _T))
def taxa(T): return float(np.interp(cena(T), _t, _r))
if __name__ == "__main__":
    print("duracao", round(DUR, 2)); [print(n, round(video(t), 2)) for n, t in dict(passo1=.43, passo2=1.5, pulo=R.TA_PULO, pousoA=R.TA_POUSO, saiA=R.pistaA.t1, desceB=R.TB, solta=R.TB_LIP, queda=R.ti, frase1=R.ti+.9, passo3=R.ti+2.04, frase2=R.ti+2.2).items()]
