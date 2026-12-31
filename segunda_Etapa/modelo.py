"""Elección de destino (logit multinomial con término de tamaño), un modelo por propósito.

    V_ij = log(sum_k w_k x_jk) + a_j - b1 d_ij - b2 log(1 + d_ij) - b3 d_hj + c1 [j = origen] + c2 [j = hogar]

x_jk es la cantidad del atractor k en la celda j, w_k > 0 su peso, d la distancia en km desde el origen (i) y el hogar (h).
a_j corrige lo que los atractores no explican de cada celda; está penalizado, y en una celda sin historia vale 0."""
import h3
import numpy as np
import pandas as pd
import torch

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

PROPOSITOS = {
    "Al trabajo": "trabajo", "Por trabajo": "trabajo", "Al estudio": "estudio", "Por estudio": "estudio",
    "De compras": "compras", "De salud": "salud", "Trámites": "tramites", "Recreación": "recreacion",
    "Comer o Tomar algo": "recreacion", "Visitar a alguien": "visita", "Buscar o Dejar a alguien": "acompanar",
    "Buscar o dejar algo": "acompanar", "Otra actividad (especifique)": "otro",
}


def segmento(proposito, edad, estudios):
    """Trabajo se separa por nivel de estudios de la persona, y estudio por edad."""
    s = proposito.map(PROPOSITOS).astype(object)
    s = s.mask(s == "trabajo", np.where(estudios == "universitaria", "trabajo_universitaria", "trabajo_otros"))
    return s.mask(s == "estudio", np.select([edad < 14, edad < 19], ["estudio_basica", "estudio_media"], "estudio_superior"))


def distancias(celdas):
    lat, lon = np.array([h3.cell_to_latlng(c) for c in celdas]).T
    xy = np.c_[lon * 111.32 * np.cos(np.radians(-33.45)), lat * 110.9]
    return np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=DISPOSITIVO)


class Destinos:
    def __init__(self, celdas, atractores, penalizacion=1.0):
        self.celdas, self.categorias = list(celdas), list(atractores.columns)
        self.D = tensor(distancias(self.celdas))
        self.escala = atractores.mean().clip(lower=1e-9)
        self.penalizacion, self.params = penalizacion, {}
        self.usar(atractores)

    def usar(self, atractores):
        """Cambia los atractores (otra fecha o un escenario) sin reentrenar."""
        self.x = tensor(atractores / self.escala)
        return self

    def utilidad(self, p, i, h):
        J = torch.arange(len(self.celdas), device=DISPOSITIVO)
        tamano = torch.log(self.x @ p["w"].exp() + 1e-4)
        b = torch.nn.functional.softplus(p["b"])  # la distancia nunca atrae
        d = self.D[i]
        V = tamano + p["a"] - b[0] * d - b[1] * torch.log1p(d) - b[2] * self.D[h]
        return V + p["c"][0] * (J == i[:, None]) + p["c"][1] * (J == h[:, None])

    def ajustar(self, seg, origen, hogar, destino, visibles=None):
        """visibles: máscara de celdas elegibles, para validar con celdas que el modelo no vio."""
        origen, hogar, destino = (torch.as_tensor(np.asarray(v), device=DISPOSITIVO) for v in (origen, hogar, destino))
        oculta = tensor(np.zeros(len(self.celdas)) if visibles is None else np.where(visibles, 0.0, -1e9))
        for s in np.unique(seg):
            f = torch.as_tensor(np.flatnonzero(np.asarray(seg) == s), device=DISPOSITIVO)
            p = {"w": torch.full((len(self.categorias),), -3.0), "a": torch.zeros(len(self.celdas)),
                 "b": torch.full((3,), -2.0), "c": torch.zeros(2)}
            p = {k: v.to(DISPOSITIVO).requires_grad_() for k, v in p.items()}
            opt = torch.optim.LBFGS(p.values(), max_iter=150, history_size=10, line_search_fn="strong_wolfe")

            def paso():
                opt.zero_grad()
                L = torch.nn.functional.cross_entropy(self.utilidad(p, origen[f], hogar[f]) + oculta, destino[f], reduction="sum")
                L = (L + self.penalizacion * (p["a"] ** 2).sum() + 0.01 * ((p["w"] + 3) ** 2).sum()) / len(f)
                L.backward()
                return L

            opt.step(paso)
            self.params[s] = {k: v.detach() for k, v in p.items()}
        return self

    @torch.no_grad()
    def proba(self, seg, origen, hogar):
        P = np.empty((len(origen), len(self.celdas)), "float32")
        for s in np.unique(seg):
            f = np.flatnonzero(np.asarray(seg) == s)
            i, h = (torch.as_tensor(np.asarray(v)[f], device=DISPOSITIVO) for v in (origen, hogar))
            P[f] = self.utilidad(self.params[s], i, h).softmax(1).cpu().numpy()
        return P

    @torch.no_grad()
    def sortear(self, seg, origen, hogar, semilla, n):
        """n destinos por viaje. Con la misma semilla, un escenario solo mueve viajes hacia las celdas que ganan atracción."""
        azar = torch.Generator(DISPOSITIVO).manual_seed(int(semilla))
        destino = np.empty((len(origen), n), int)
        for s in np.unique(seg):
            f = np.flatnonzero(np.asarray(seg) == s)
            i, h = (torch.as_tensor(np.asarray(v)[f], device=DISPOSITIVO) for v in (origen, hogar))
            V = self.utilidad(self.params[s], i, h)
            for k in range(n):
                u = torch.rand(V.shape, generator=azar, device=DISPOSITIVO).clamp(1e-20, 1 - 1e-7)
                destino[f, k] = (V - torch.log(-torch.log(u))).argmax(1).cpu().numpy()
        return destino

    def pesos(self):
        """Aporte medio de cada categoría a la atracción, por propósito (%)."""
        w = pd.DataFrame({s: p["w"].exp().cpu().numpy() for s, p in self.params.items()}, index=self.categorias)
        return 100 * w / w.sum()
