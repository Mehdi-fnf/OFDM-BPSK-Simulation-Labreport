import tkinter as tk
from tkinter import ttk, messagebox
import math
import cmath
import random
import os
import multiprocessing

# ============================================================
# SIMULATION OFDM EN PYTHON DE BASE
# Bibliotheques externes : aucune
# Bibliotheques utilisees : tkinter, math, cmath, random
# ============================================================

# -------------------- PARAMETRES GENERAUX --------------------

NFFT = 64
CP = 16
N_SYMBOLES = 300
DELTA_F = 15000.0
FS = NFFT * DELTA_F
TU = 1.0 / DELTA_F
TCP = CP / FS
T_OFDM = TU + TCP

# -------------------- PARAMETRES DE LA SIMULATION BER --------------------
# Symboles simules par SNR (au maximum) = N_BLOCS * N_SYMBOLES_BLOC * N_ACTIVE
# Pour chaque SNR, la simulation s'arrete des que ERREURS_CIBLE erreurs sont
# observees (precision de l'ordre de 3 %) : seuls les SNR eleves utilisent
# tous les blocs. N_BLOCS se choisit dans la fenetre de configuration.

SNR_MAX_DB = 20
N_BLOCS = 200
N_SYMBOLES_BLOC = 1000
ERREURS_CIBLE = 1000

# Courbe BER : un point simule n'est affiche que s'il a au moins ERREURS_MIN_TRACE
# erreurs (mesure fiable). Au-dela (SNR eleve), l'AWGN est prolonge par le calcul
# analytique. BER_LOG_MIN = limite basse de l'axe (-16 -> 10^-16).
ERREURS_MIN_TRACE = 10
BER_LOG_MIN = -16

# Calcul en parallele sur tous les coeurs du processeur (bibliotheque standard).
# Mettre False si le programme se bloque (ex. dans certains editeurs).
UTILISER_MULTIPROCESS = True

# Graphe 10b (sans CP) : le symbole 2 est rapproche du symbole 1 de ce nombre
# d'echantillons, pour mieux voir le chevauchement (0 = symboles cote a cote).
RAPPROCHEMENT_SYMBOLE_2 = 10

PRECISIONS = {
    "Rapide (20 blocs)": 20,
    "Normale (100 blocs)": 100,
    "Précise (200 blocs)": 200
}

random.seed(10)

ORDRE_MODULATION = {
    "BPSK": 2, "QPSK": 4, "8-PSK": 8, "16-PSK": 16,
    "2-ASK": 2, "4-ASK": 4, "8-ASK": 8, "16-ASK": 16
}
MODULATIONS = list(ORDRE_MODULATION.keys())

# -------------------- OUTILS MATHEMATIQUES --------------------

def moyenne(valeurs):
    if not valeurs:
        return 0.0
    return sum(valeurs) / len(valeurs)


def dft_lente(signal):
    """Transformee de Fourier discrete directe (tailles quelconques)."""
    n_total = len(signal)
    resultat = []
    for k in range(n_total):
        somme = 0j
        for n in range(n_total):
            angle = -2.0 * math.pi * k * n / n_total
            somme += signal[n] * complex(math.cos(angle), math.sin(angle))
        resultat.append(somme)
    return resultat


def fft(x):
    """FFT recursive (taille = puissance de 2)."""
    n = len(x)
    if n == 1:
        return [x[0]]
    pairs = fft(x[0::2])
    impairs = fft(x[1::2])
    resultat = [0j] * n
    for k in range(n // 2):
        t = cmath.exp(-2j * math.pi * k / n) * impairs[k]
        resultat[k] = pairs[k] + t
        resultat[k + n // 2] = pairs[k] - t
    return resultat


def dft(signal):
    n = len(signal)
    if n & (n - 1) == 0:
        return fft(signal)
    return dft_lente(signal)


def idft(spectre):
    """Transformee inverse : idft(X) = conj(dft(conj(X))) / N."""
    n = len(spectre)
    conjugue = [v.conjugate() for v in spectre]
    return [v.conjugate() / n for v in dft(conjugue)]


def convolution(x, h):
    resultat = [0j] * (len(x) + len(h) - 1)
    for n in range(len(resultat)):
        somme = 0j
        debut = max(0, n - len(x) + 1)
        fin = min(len(h) - 1, n)
        for k in range(debut, fin + 1):
            somme += h[k] * x[n-k]
        resultat[n] = somme
    return resultat


# -------------------- MODULATION ET DEMODULATION --------------------

def facteur_ask(M):
    energie = sum(i*i for i in range(M)) / M
    return math.sqrt(energie)


def niveaux_ask(M):
    facteur = facteur_ask(M)
    return [i / facteur for i in range(M)]


def constellation_ideale(modulation, M):
    """Symbole associe a chaque indice 0..M-1."""
    if modulation == "BPSK":
        return [complex(-1, 0), complex(1, 0)]
    if "PSK" in modulation:
        points = []
        for i in range(M):
            phase = math.pi/M + 2*math.pi*i/M
            points.append(complex(math.cos(phase), math.sin(phase)))
        return points
    return [complex(niveau, 0) for niveau in niveaux_ask(M)]


def bits_vers_indices(bits, B):
    indices = []
    for i in range(0, len(bits), B):
        valeur = 0
        for j in range(B):
            valeur = valeur * 2 + bits[i+j]
        indices.append(valeur)
    return indices


def demoduler_indices(symboles, modulation, M):
    """Decision a distance minimale : renvoie l'indice de chaque symbole."""
    indices = []

    if modulation == "BPSK":
        for z in symboles:
            indices.append(1 if z.real >= 0 else 0)

    elif "PSK" in modulation:
        for z in symboles:
            phase = (cmath.phase(z) - math.pi/M) % (2*math.pi)
            indices.append(int(round(phase*M/(2*math.pi))) % M)

    else:
        facteur = facteur_ask(M)
        for z in symboles:
            i = int(round(z.real * facteur))
            indices.append(min(M-1, max(0, i)))

    return indices


def compter_erreurs(indices_tx, indices_rx, M):
    """Nombre d'erreurs BINAIRES entre deux listes d'indices."""
    popcount = [bin(i).count("1") for i in range(M)]
    total = 0
    for a, b in zip(indices_tx, indices_rx):
        if a != b:
            total += popcount[a ^ b]
    return total


def erreurs_pour_chaque_snr(symboles_tx, bruit, indices_tx, sigmas, actifs,
                            modulation, M):
    """Erreurs pour chaque SNR actif avec le MEME bruit (courbe monotone)."""
    resultat = [0] * len(sigmas)
    for j in actifs:
        recu = [z + sigmas[j]*n for z, n in zip(symboles_tx, bruit)]
        e = compter_erreurs(indices_tx, demoduler_indices(recu, modulation, M), M)
        resultat[j] = e
        if e == 0:
            break   # 0 erreur : inutile de calculer les SNR plus eleves
    return resultat


def simuler_bloc(parametres):
    """Simule un bloc de symboles (fonction executee en parallele)."""
    (graine, n_active, modulation, M, B, indices_actifs, taps, sigmas,
     actifs_awgn, actifs_rayleigh, n_symboles) = parametres

    random.seed(graine)
    gauss = random.gauss
    constellation = constellation_ideale(modulation, M)

    n_total = n_symboles * n_active
    indices_tx = [random.getrandbits(B) for _ in range(n_total)]
    symboles_tx = [constellation[i] for i in indices_tx]

    e_awgn = [0] * len(sigmas)
    e_rayleigh = [0] * len(sigmas)

    if actifs_awgn:
        bruit = [complex(gauss(0, 1), gauss(0, 1)) for _ in range(n_total)]
        e_awgn = erreurs_pour_chaque_snr(symboles_tx, bruit, indices_tx,
                                         sigmas, actifs_awgn, modulation, M)

    if actifs_rayleigh:
        # Facteurs exp(-j 2 pi k n / NFFT) pour calculer H(k) des porteuses actives
        W = [[cmath.exp(-2j*math.pi*k*i/NFFT) for i in range(len(taps))]
             for k in indices_actifs]
        bruit = []      # bruit divise par H(k) : (H*z + n) / H = z + n/H
        for s in range(n_symboles):
            # Canal Rayleigh multitrajet : un jeu de trajets par symbole OFDM
            h = [complex(gauss(0, 1), gauss(0, 1)) * (tap/math.sqrt(2))
                 for tap in taps]
            for k in range(n_active):
                Hk = sum(a*b for a, b in zip(h, W[k]))
                if abs(Hk) < 1e-12:
                    Hk = 1e-12 + 0j
                bruit.append(complex(gauss(0, 1), gauss(0, 1)) / Hk)
        e_rayleigh = erreurs_pour_chaque_snr(symboles_tx, bruit, indices_tx,
                                             sigmas, actifs_rayleigh, modulation, M)

    return e_awgn, e_rayleigh


def tester_pool(x):
    return x


def ber_awgn_analytique(constellation, B, sigma):
    """BER AWGN calcule par la formule (somme sur les paires de symboles).
    Exact en BPSK, tres precis a fort SNR pour les autres modulations."""
    M = len(constellation)
    total = 0.0
    for i in range(M):
        for j in range(M):
            if i != j:
                distance = abs(constellation[i] - constellation[j])
                q = 0.5 * math.erfc(distance / (2*sigma) / math.sqrt(2))
                total += bin(i ^ j).count("1") * q
    return total / (M * B)


def couper_bas(x, y, ymin):
    """Coupe une courbe decroissante a la limite basse de l'axe."""
    rx = []
    ry = []
    for i in range(len(x)):
        if y[i] >= ymin:
            rx.append(x[i])
            ry.append(y[i])
        else:
            if i > 0 and y[i-1] >= ymin:
                t = (ymin - y[i-1]) / (y[i] - y[i-1])
                rx.append(x[i-1] + t*(x[i]-x[i-1]))
                ry.append(ymin)
            break
    return rx, ry


# -------------------- FONCTIONS DE GRAPHIQUES --------------------

COULEURS = [
    "#1565c0", "#d32f2f", "#2e7d32", "#ef6c00",
    "#7b1fa2", "#00838f", "#5d4037", "#455a64"
]

class TableauGraphiques:
    def __init__(self, fenetre):
        self.fenetre = fenetre
        self.canvas = tk.Canvas(fenetre, bg="#eef1f5", highlightthickness=0)
        self.barre = ttk.Scrollbar(fenetre, orient="vertical",
                                   command=self.canvas.yview)
        self.barre.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.configure(yscrollcommand=self.barre.set)
        self.position = 15
        self.graphes = []
        self.canvas.bind("<Button-3>", self.tout_reafficher)
        self.canvas.bind("<MouseWheel>", self.defiler)
        self.canvas.bind("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

    def defiler(self, event):
        self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def ajouter(self, titre, series, xlabel, ylabel,
                xmin=None, xmax=None, ymin=None, ymax=None,
                mode="line", y_tick_log=False, egal=False,
                axes_zero=False, textes=None):
        """
        series : liste de dictionnaires
            nom, x, y                       (obligatoires)
            couleur, marqueur ("o" ou "s"), tirets (True/False), stem (True/False)
        mode="scatter" : nuage de points
        egal=True      : meme echelle sur X et Y (constellations)
        textes         : liste de (x, y, texte, dx, dy, couleur)
        """
        x0 = 90
        x1 = 950

        # Legende : 8 colonnes maximum, plusieurs lignes si necessaire
        nb = len(series)
        colonnes = max(1, min(nb, 8))
        largeur_col = min(190, 850 / colonnes)
        lignes_leg = (nb + colonnes - 1) // colonnes

        top = self.position
        y0 = top + 62 + 16*lignes_leg
        y1 = y0 + 207
        bas = y1 + 40

        valeurs_x = []
        valeurs_y = []
        for serie in series:
            valeurs_x.extend(serie["x"])
            valeurs_y.extend(serie["y"])

        if not valeurs_x:
            return

        if xmin is None:
            xmin = min(valeurs_x)
        if xmax is None:
            xmax = max(valeurs_x)
        if ymin is None:
            ymin = min(valeurs_y)
        if ymax is None:
            ymax = max(valeurs_y)

        if xmax == xmin:
            xmin -= 0.5
            xmax += 0.5
        if ymax == ymin:
            ymin -= 0.5
            ymax += 0.5

        if not y_tick_log:
            marge_y = (ymax-ymin)*0.08
            ymin -= marge_y
            ymax += marge_y

        if egal:
            echelle = max((xmax-xmin)/(x1-x0), (ymax-ymin)/(y1-y0))
            cx = (xmin+xmax)/2
            cy = (ymin+ymax)/2
            xmin = cx - echelle*(x1-x0)/2
            xmax = cx + echelle*(x1-x0)/2
            ymin = cy - echelle*(y1-y0)/2
            ymax = cy + echelle*(y1-y0)/2

        def px(x):
            return x0 + (x-xmin)*(x1-x0)/(xmax-xmin)

        def py(y):
            return y1 - (y-ymin)*(y1-y0)/(ymax-ymin)

        # Cadre, titre, zone de trace
        self.canvas.create_rectangle(
            22, top, 1020, bas,
            fill="white", outline="#c8ced8", width=1
        )
        self.canvas.create_text(
            520, top+25, text=titre,
            font=("Arial", 14, "bold"), fill="#172b4d"
        )
        self.canvas.create_rectangle(
            x0, y0, x1, y1, fill="white",
            outline="#404854", width=1
        )

        # Graduations Y
        if y_tick_log:
            debut = int(math.ceil(ymin))
            fin = int(math.floor(ymax))
            pas = 1 if fin - debut <= 9 else 2
            graduations_y = list(range(debut, fin+1, pas))
        else:
            graduations_y = [ymax - i*(ymax-ymin)/5 for i in range(6)]

        for val in graduations_y:
            yy = py(val)
            self.canvas.create_line(x0, yy, x1, yy, fill="#e3e7ed")
            if y_tick_log:
                etiquette_y = "10^" + str(int(val))
            else:
                etiquette_y = "%.3g" % val
            self.canvas.create_text(
                x0-10, yy, text=etiquette_y,
                anchor="e", font=("Arial", 8), fill="#333333"
            )

        # Graduations X
        for i in range(6):
            valx = xmin + i*(xmax-xmin)/5
            xx = px(valx)
            self.canvas.create_line(xx, y0, xx, y1, fill="#edf0f4")
            self.canvas.create_text(
                xx, y1+13, text="%.3g" % valx,
                font=("Arial", 8), fill="#333333"
            )

        self.canvas.create_text(
            520, y1+28, text=xlabel,
            font=("Arial", 9), fill="#333333"
        )
        self.canvas.create_text(
            35, (y0+y1)/2, text=ylabel, angle=90,
            font=("Arial", 9), fill="#333333"
        )

        # Axes passant par zero (constellations)
        if axes_zero:
            if xmin < 0 < xmax:
                self.canvas.create_line(px(0), y0, px(0), y1, fill="black")
            if ymin < 0 < ymax:
                self.canvas.create_line(x0, py(0), x1, py(0), fill="black")

        # Courbes et legende
        lignes = []
        legendes = []
        for j, serie in enumerate(series):
            couleur = serie.get("couleur", COULEURS[j % len(COULEURS)])
            n = min(len(serie["x"]), len(serie["y"]))
            pts = [(px(serie["x"][i]), py(serie["y"][i])) for i in range(n)]
            ids = []

            if mode == "scatter":
                for (xx, yy) in pts:
                    ids.append(self.canvas.create_oval(
                        xx-2.5, yy-2.5, xx+2.5, yy+2.5,
                        fill=couleur, outline=couleur
                    ))
            else:
                marqueur = serie.get("marqueur")
                if serie.get("stem"):
                    yz = py(0)
                    for (xx, yy) in pts:
                        ids.append(self.canvas.create_line(
                            xx, yz, xx, yy, fill=couleur, width=2
                        ))
                    if not marqueur:
                        marqueur = "o"
                elif len(pts) >= 2:
                    coords = []
                    for (xx, yy) in pts:
                        coords.extend([xx, yy])
                    options = {"fill": couleur, "width": 2}
                    if serie.get("tirets"):
                        options["dash"] = (6, 4)
                    ids.append(self.canvas.create_line(*coords, **options))

                if marqueur:
                    r = serie.get("taille", 4)
                    for (xx, yy) in pts:
                        if marqueur == "s":
                            ids.append(self.canvas.create_rectangle(
                                xx-r, yy-r, xx+r, yy+r,
                                fill=couleur, outline=couleur
                            ))
                        else:
                            ids.append(self.canvas.create_oval(
                                xx-r, yy-r, xx+r, yy+r,
                                fill=couleur, outline=couleur
                            ))
            lignes.append(ids)

            # Legende cliquable
            lx = x0 + (j % colonnes)*largeur_col
            ly = top + 55 + 16*(j // colonnes)
            trait = self.canvas.create_line(
                lx, ly, lx+24, ly, fill=couleur, width=3
            )
            texte = self.canvas.create_text(
                lx+30, ly, text=serie["nom"],
                anchor="w", font=("Arial", 8), fill="#222222"
            )
            legendes.append((trait, texte))
            self.canvas.tag_bind(
                trait, "<Button-1>",
                lambda event, g=len(self.graphes), k=j: self.basculer(g, k)
            )
            self.canvas.tag_bind(
                texte, "<Button-1>",
                lambda event, g=len(self.graphes), k=j: self.basculer(g, k)
            )

        # Annotations (etiquettes de points, "0 erreur", ...)
        if textes:
            for (xv, yv, texte, dx, dy, couleur_t) in textes:
                self.canvas.create_text(
                    px(xv)+dx, py(yv)+dy, text=texte,
                    font=("Arial", 7), fill=couleur_t, justify="center"
                )

        self.graphes.append({
            "lignes": lignes,
            "legendes": legendes,
            "selection": set()
        })

        self.position += (bas - top) + 20
        self.canvas.configure(scrollregion=(0, 0, 1050, self.position+20))

    def basculer(self, numero, indice):
        graphe = self.graphes[numero]
        selection = graphe["selection"]

        if len(selection) == 1 and indice in selection:
            selection.clear()
        elif indice in selection:
            selection.remove(indice)
        else:
            selection.add(indice)

        for i, ids in enumerate(graphe["lignes"]):
            visible = len(selection) == 0 or i in selection
            for item in ids:
                self.canvas.itemconfigure(
                    item, state=("normal" if visible else "hidden")
                )

        for i, (trait, texte) in enumerate(graphe["legendes"]):
            visible = len(selection) == 0 or i in selection
            self.canvas.itemconfigure(
                trait, state=("normal" if visible else "hidden")
            )
            self.canvas.itemconfigure(
                texte, fill=("#222222" if visible else "#bbbbbb")
            )

    def tout_reafficher(self, event=None):
        for graphe in self.graphes:
            graphe["selection"].clear()
            for ids in graphe["lignes"]:
                for item in ids:
                    self.canvas.itemconfigure(item, state="normal")
            for trait, texte in graphe["legendes"]:
                self.canvas.itemconfigure(trait, state="normal")
                self.canvas.itemconfigure(texte, fill="#222222")


# -------------------- CONFIGURATION UTILISATEUR --------------------

def lancer_configuration():
    config = {}

    root = tk.Tk()
    root.title("Configuration OFDM")
    root.geometry("520x690")
    root.resizable(False, False)

    tk.Label(root, text="CONFIGURATION OFDM",
             font=("Arial", 18, "bold"), fg="#1B4F72").pack(pady=(15, 8))

    tk.Label(root, text="Réalisé par :",
             font=("Arial", 11, "bold"), fg="#2E4053").pack(pady=3)
    tk.Label(root, text="Dendani Khalil Mohamed Essadek",
             font=("Arial", 11)).pack(pady=2)
    tk.Label(root, text="Khodja Mehdi",
             font=("Arial", 11)).pack(pady=(2, 10))

    tk.Label(root, text="Nombre de sous-porteuses actives (1 à " + str(NFFT-1) + ")",
             font=("Arial", 11)).pack(pady=5)
    entree_n = ttk.Entry(root, width=10, font=("Arial", 11), justify="center")
    entree_n.insert(0, str(NFFT-1))
    entree_n.pack(pady=5)

    tk.Label(root, text="Type de modulation",
             font=("Arial", 11)).pack(pady=5)
    combo_mod = ttk.Combobox(
        root, values=MODULATIONS, state="readonly",
        font=("Arial", 11)
    )
    combo_mod.set("BPSK")
    combo_mod.pack(pady=5)

    tk.Label(root, text="Type de séquence binaire",
             font=("Arial", 11)).pack(pady=5)
    combo_mode = ttk.Combobox(
        root, values=["Aleatoire", "Personnalisee"],
        state="readonly", font=("Arial", 11)
    )
    combo_mode.set("Aleatoire")
    combo_mode.pack(pady=5)

    tk.Label(root, text="Séquence personnalisée (0 et 1)",
             font=("Arial", 11)).pack(pady=5)
    entree = ttk.Entry(root, width=45, font=("Arial", 11))
    entree.pack(pady=5)

    tk.Label(root, text="Précision du calcul BER",
             font=("Arial", 11)).pack(pady=5)
    combo_prec = ttk.Combobox(
        root, values=list(PRECISIONS.keys()), state="readonly",
        font=("Arial", 11)
    )
    combo_prec.set("Précise (200 blocs)")
    combo_prec.pack(pady=5)

    tk.Label(
        root,
        text="Cliquez sur VALIDER pour lancer la simulation",
        font=("Arial", 10), fg="gray"
    ).pack(pady=12)

    def valider():
        try:
            texte_n = entree_n.get().strip()
            if not texte_n.isdigit() or not (1 <= int(texte_n) <= NFFT-1):
                messagebox.showerror(
                    "Erreur",
                    "Entrez un nombre entier de sous-porteuses entre 1 et " +
                    str(NFFT-1) + "."
                )
                return
            n_active = int(texte_n)
            modulation = combo_mod.get()
            mode = combo_mode.get()
            M = ORDRE_MODULATION[modulation]
            B = M.bit_length() - 1

            if mode == "Personnalisee":
                sequence = entree.get().strip()
                if not sequence or any(c not in "01" for c in sequence):
                    messagebox.showerror("Erreur", "Entrez uniquement des 0 et des 1.")
                    return
                if len(sequence) != n_active*B:
                    messagebox.showerror(
                        "Erreur",
                        "La séquence doit contenir exactement " +
                        str(n_active*B) + " bits."
                    )
                    return
                bits_initiaux = [int(c) for c in sequence]
            else:
                bits_initiaux = [random.randint(0, 1) for _ in range(n_active*B)]

            config["N_ACTIVE"] = n_active
            config["MODULATION"] = modulation
            config["M"] = M
            config["B"] = B
            config["BITS"] = bits_initiaux
            config["N_BLOCS"] = PRECISIONS[combo_prec.get()]
            root.destroy()

        except Exception as erreur:
            messagebox.showerror("Erreur", str(erreur))

    tk.Button(
        root, text="VALIDER", command=valider,
        font=("Arial", 14, "bold"), bg="#2E86C1",
        fg="white", activebackground="#1B4F72",
        activeforeground="white", width=18, height=2
    ).pack(pady=15)

    root.mainloop()
    return config


# -------------------- SIMULATION PRINCIPALE --------------------

def simulation(config):
    n_active = config["N_ACTIVE"]
    modulation = config["MODULATION"]
    M = config["M"]
    B = config["B"]

    # 1. Bits et symboles (la 1ere colonne vient de la sequence de configuration)
    constellation = constellation_ideale(modulation, M)

    symboles_tous = []
    for k in range(n_active):
        ligne = []
        for s in range(N_SYMBOLES):
            if s == 0:
                groupe = config["BITS"][k*B:(k+1)*B]
                indice = bits_vers_indices(groupe, B)[0]
            else:
                indice = random.getrandbits(B)
            ligne.append(constellation[indice])
        symboles_tous.append(ligne)

    # 2. Placement des sous-porteuses
    indices_actifs = list(range(NFFT//2+1, NFFT)) + list(range(1, NFFT//2+1))
    indices_actifs = indices_actifs[:n_active]

    symboles_temp = []
    for s in range(N_SYMBOLES):
        X = [0j] * NFFT
        for k in range(n_active):
            X[indices_actifs[k]] = symboles_tous[k][s]
        symboles_temp.append(X)

    # 3. IFFT et prefixe cyclique
    signal_sans_cp = []
    signal_avec_cp = []
    for X in symboles_temp:
        x = [v*math.sqrt(NFFT) for v in idft(X)]
        signal_sans_cp.append(x)
        signal_avec_cp.append(x[-CP:] + x)

    signal = []
    for bloc in signal_avec_cp:
        signal.extend(bloc)

    # 4. Sous-porteuses : frequence de chaque porteuse active
    t = [i/FS for i in range(NFFT)]
    frequences = []
    for indice in indices_actifs:
        n_freq = indice if indice < NFFT//2 else indice - NFFT
        frequences.append(n_freq*DELTA_F)

    sous_porteuses = [
        [math.cos(2*math.pi*fk*temps) for temps in t]
        for fk in frequences
    ]

    # 5. Spectres individuels (sinc^2)
    nb_freq = 2000
    f_spectre = [-FS/2 + i*FS/(nb_freq-1) for i in range(nb_freq)]
    spectres_individuels = []
    for fk in frequences:
        courbe = []
        for f in f_spectre:
            u = TU*(f-fk)
            if abs(u) < 1e-12:
                sinc = 1.0
            else:
                sinc = math.sin(math.pi*u)/(math.pi*u)
            courbe.append(sinc*sinc)
        spectres_individuels.append(courbe)

    # 6. DSP (methode de Welch : 1024 points, Hann, recouvrement 50 %)
    nperseg = 1024
    pas = nperseg // 2
    fenetre_hann = [0.5-0.5*math.cos(2*math.pi*i/nperseg) for i in range(nperseg)]
    energie_fenetre = sum(w*w for w in fenetre_hann)

    dsp = [0.0]*nperseg
    nb_segments = 0
    for debut in range(0, len(signal)-nperseg+1, pas):
        segment = signal[debut:debut+nperseg]
        moy = sum(segment)/nperseg
        segment_f = [(segment[i]-moy)*fenetre_hann[i] for i in range(nperseg)]
        spec = dft(segment_f)
        for i in range(nperseg):
            dsp[i] += abs(spec[i])**2
        nb_segments += 1
    dsp = [v/(nb_segments*FS*energie_fenetre) for v in dsp]

    ordre = list(range(nperseg//2, nperseg)) + list(range(0, nperseg//2))
    freq_dsp = [((i if i < nperseg//2 else i-nperseg)*FS/nperseg)/1000 for i in ordre]
    dsp = [dsp[i] for i in ordre]
    dsp_db = [10*math.log10(v+1e-15) for v in dsp]

    # 7. Canaux non selectif et selectif
    h_non = [1.0]
    h_selectif = [1.0, 0.6, 0.3, 0.15]
    H_non = dft(h_non + [0j]*(NFFT-1))
    H_sel = dft(h_selectif + [0j]*(NFFT-len(h_selectif)))

    ordre_canal = list(range(NFFT//2, NFFT)) + list(range(0, NFFT//2))
    freq_canaux = [((i if i < NFFT//2 else i-NFFT)*FS/NFFT)/1000 for i in ordre_canal]
    module_non = [abs(H_non[i]) for i in ordre_canal]
    module_sel = [abs(H_sel[i]) for i in ordre_canal]
    phase_non = [math.degrees(cmath.phase(H_non[i])) for i in ordre_canal]
    phase_sel = [math.degrees(cmath.phase(H_sel[i])) for i in ordre_canal]

    # 8. ISI sans prefixe cyclique (deux symboles successifs)
    deux_symboles = signal_sans_cp[0] + signal_sans_cp[1]
    sortie_isi = convolution(deux_symboles, h_selectif)

    # 8b. Symboles 1 et 2 apres le canal, chacun dans sa propre couleur
    #     (la sortie totale est la somme des deux contributions)
    L = len(h_selectif)                         # longueur du canal
    sortie_s1 = convolution(signal_sans_cp[0], h_selectif)
    sortie_s2 = convolution(signal_sans_cp[1], h_selectif)
    sortie_b1 = convolution(signal_avec_cp[0], h_selectif)
    sortie_b2 = convolution(signal_avec_cp[1], h_selectif)
    nb_chevauche = L - 1                        # echantillons de la queue du symbole 1

    # 9. Egalisation avec prefixe cyclique (50 premiers symboles OFDM)
    constellation_egalisee = []
    for s in range(min(N_SYMBOLES, 50)):
        sortie = convolution(signal_avec_cp[s], h_selectif)[CP:CP+NFFT]
        Y = dft(sortie)
        for k in indices_actifs:
            if abs(H_sel[k]) > 1e-12:
                constellation_egalisee.append(Y[k]/H_sel[k]/math.sqrt(NFFT))

    # 10. BER AWGN et Rayleigh multitrajet (egalisation Zero Forcing)
    n_blocs = config.get("N_BLOCS", N_BLOCS)
    snr_db = list(range(0, SNR_MAX_DB+1))
    n_snr = len(snr_db)

    taps = [0.8, 0.5, 0.3, 0.2]
    norme = math.sqrt(sum(v*v for v in taps))
    taps = [v/norme for v in taps]

    energie_symbole = moyenne([abs(z)**2 for z in constellation])
    Eb = energie_symbole / B
    sigmas = [math.sqrt(Eb / (10**(snr/10)) / 2) for snr in snr_db]

    bits_par_bloc = N_SYMBOLES_BLOC * n_active * B
    erreurs_awgn = [0] * n_snr
    erreurs_rayleigh = [0] * n_snr
    blocs_awgn = [0] * n_snr          # blocs utilises pour chaque SNR
    blocs_rayleigh = [0] * n_snr
    actifs_awgn = list(range(n_snr))  # SNR dont le BER n'est pas encore mesure
    actifs_rayleigh = list(range(n_snr))

    # Calcul en parallele si possible
    n_proc = (os.cpu_count() or 1) if UTILISER_MULTIPROCESS else 1
    pool = None
    if n_proc > 1:
        try:
            pool = multiprocessing.Pool(n_proc)
            pool.map_async(tester_pool, [1]).get(timeout=15)
        except Exception:
            if pool is not None:
                pool.terminate()
            pool = None
            n_proc = 1

    print("\n========== SIMULATION BER ==========")
    print("Blocs max :", n_blocs, "| Symboles par bloc :", N_SYMBOLES_BLOC,
          "| Sous-porteuses :", n_active, "| Processus :", n_proc)

    fen_calcul = tk.Tk()
    fen_calcul.title("Calcul en cours")
    fen_calcul.geometry("430x100")
    etiquette = tk.Label(fen_calcul, text="", font=("Arial", 12))
    etiquette.pack(expand=True)

    bloc = 0
    try:
        while bloc < n_blocs and (actifs_awgn or actifs_rayleigh):
            etiquette.config(text="Simulation BER : bloc " + str(bloc+1) +
                                  " / " + str(n_blocs) + " (maximum)")
            fen_calcul.update()

            n_tour = min(n_proc, n_blocs - bloc)
            taches = [(1000 + bloc + i, n_active, modulation, M, B,
                       indices_actifs, taps, sigmas,
                       actifs_awgn, actifs_rayleigh, N_SYMBOLES_BLOC)
                      for i in range(n_tour)]
            if pool is not None:
                resultats = pool.map(simuler_bloc, taches)
            else:
                resultats = [simuler_bloc(t) for t in taches]

            for e_a, e_r in resultats:
                for j in range(n_snr):
                    erreurs_awgn[j] += e_a[j]
                    erreurs_rayleigh[j] += e_r[j]
            for j in actifs_awgn:
                blocs_awgn[j] += n_tour
            for j in actifs_rayleigh:
                blocs_rayleigh[j] += n_tour
            bloc += n_tour

            # Un SNR est termine des que ERREURS_CIBLE erreurs sont observees
            actifs_awgn = [j for j in actifs_awgn if erreurs_awgn[j] < ERREURS_CIBLE]
            actifs_rayleigh = [j for j in actifs_rayleigh
                               if erreurs_rayleigh[j] < ERREURS_CIBLE]
    finally:
        if pool is not None:
            pool.terminate()
        fen_calcul.destroy()

    bits_awgn = [b * bits_par_bloc for b in blocs_awgn]
    bits_rayleigh = [b * bits_par_bloc for b in blocs_rayleigh]
    ber_awgn = [erreurs_awgn[i]/bits_awgn[i] for i in range(n_snr)]
    ber_rayleigh = [erreurs_rayleigh[i]/bits_rayleigh[i] for i in range(n_snr)]
    total_bits = n_blocs * bits_par_bloc      # nombre maximal de bits par SNR

    for i in range(n_snr):
        print(
            "SNR =", "%2d" % snr_db[i], "dB |",
            "Erreurs AWGN =", "%7d" % erreurs_awgn[i], "|",
            "BER AWGN =", "%.6e" % ber_awgn[i], "|",
            "Erreurs Rayleigh =", "%7d" % erreurs_rayleigh[i], "|",
            "BER Rayleigh =", "%.6e" % ber_rayleigh[i]
        )

    # Courbe AWGN : simulation tant que la mesure est fiable (assez d'erreurs),
    # puis prolongement par le calcul analytique pour les SNR plus eleves.
    n_sim = 0
    while n_sim < n_snr and erreurs_awgn[n_sim] >= ERREURS_MIN_TRACE:
        n_sim += 1

    ber_awgn_trace = []
    for i in range(n_snr):
        if i < n_sim:
            ber_awgn_trace.append(ber_awgn[i])
        else:
            ber_awgn_trace.append(ber_awgn_analytique(constellation, B, sigmas[i]))
    ber_awgn_log = [math.log10(max(v, 1e-300)) for v in ber_awgn_trace]

    # Une seule courbe AWGN : points simules + points calcules (SNR eleves)
    snr_awgn, log_awgn = couper_bas(snr_db, ber_awgn_log, BER_LOG_MIN)

    # Rayleigh : seulement les points mesures avec au moins une erreur
    snr_ray = [snr_db[i] for i in range(n_snr) if erreurs_rayleigh[i] > 0]
    log_ray = [math.log10(ber_rayleigh[i]) for i in range(n_snr)
               if erreurs_rayleigh[i] > 0]

    ymin_log = BER_LOG_MIN
    snr_theo = []
    ber_theo_log = []
    if modulation == "BPSK":
        snr_theo = list(snr_db)
        ber_theo_log = [math.log10(0.5*math.erfc(math.sqrt(10**(snr/10))))
                        for snr in snr_db]
        snr_theo, ber_theo_log = couper_bas(snr_theo, ber_theo_log, ymin_log)

    # 11. Resume dans la console
    print("\n========== VERIFICATION DES DIMENSIONS ==========")
    print("Bits transmis par bloc :", (n_active, N_SYMBOLES_BLOC, B))
    print("Symboles transmis par bloc :", (n_active, N_SYMBOLES_BLOC))
    print("Nombre de sous-porteuses :", n_active)
    print("Bits par symbole :", B)

    print("\n========== CONFIGURATION OFDM ==========")
    print("Modulation :", modulation)
    print("Ordre M :", M)
    print("Bits par symbole :", B)
    print("Sous-porteuses actives :", n_active)
    print("Bits par symbole OFDM :", n_active*B)
    print("NFFT :", NFFT)
    print("Préfixe cyclique :", CP)
    print("Espacement fréquentiel :", DELTA_F/1000, "kHz")
    print("Durée utile :", TU*1e6, "µs")
    print("Durée du CP :", TCP*1e6, "µs")
    print("Durée OFDM :", T_OFDM*1e6, "µs")
    print("Bande occupée approximative :", n_active*DELTA_F/1000, "kHz")

    print("\n========== CHEVAUCHEMENT DES SYMBOLES ==========")
    print("Longueur du canal :", L, "échantillons -> queue de", nb_chevauche,
          "échantillons")
    print("Sans CP : la queue du symbole 1 tombe dans les", nb_chevauche,
          "premiers échantillons UTILES du symbole 2 -> chevauchement (ISI)")
    if CP >= nb_chevauche:
        print("Avec CP (", CP, "échantillons ) : la queue tombe dans le CP du",
              "symbole 2, supprimé à la réception -> pas de chevauchement")
    else:
        print("Avec CP : CP trop court, la queue déborde sur la partie utile")

    print("\n========== RESULTATS BER ==========")
    for i in range(n_snr):
        print(
            "%2d" % snr_db[i], "dB : AWGN =", "%.6e" % ber_awgn_trace[i],
            ("(" + str(erreurs_awgn[i]) + " erreurs)" if i < n_sim
             else "(calcul analytique)") + ", Rayleigh =",
            "%.6e" % ber_rayleigh[i],
            "(" + str(erreurs_rayleigh[i]) + " erreurs)"
        )
    print("\nNombre de blocs BER (maximum) :", n_blocs)
    print("Symboles par bloc :", N_SYMBOLES_BLOC)
    print("Bits par SNR (maximum) :", total_bits)
    print("\nClic gauche sur la légende : sélectionner / ajouter / retirer une courbe")
    print("Clic droit : réafficher toutes les courbes")

    # 12. Affichage graphique
    fen = tk.Tk()
    fen.title("Simulation OFDM - Python de base")
    fen.geometry("1150x850")
    fen.configure(bg="#eef1f5")

    entete = tk.Frame(fen, bg="#17365d", height=82)
    entete.pack(fill="x")
    tk.Label(entete, text="SIMULATION OFDM",
             bg="#17365d", fg="white",
             font=("Arial", 20, "bold")).pack(pady=(10, 2))
    tk.Label(entete,
             text=modulation + " | NFFT = " + str(NFFT) + " | CP = " + str(CP) +
                  " | " + str(n_active) + " sous-porteuses actives",
             bg="#17365d", fg="#e6edf5",
             font=("Arial", 10)).pack()

    tk.Label(
        fen,
        text="Clic gauche sur une coleur : voir seulement la courbe qui a cette coleur (cliquer sur autre coleur tu vois 2 courbe)  |  Clic droit : tout réafficher",
        bg="#eef1f5", fg="#394b63", font=("Arial", 9)
    ).pack(pady=5)

    resume = (
        "Modulation : " + modulation +
        "    M : " + str(M) +
        "    Bits/symbole : " + str(B) +
        "    Sous-porteuses : " + str(n_active) +
        "    NFFT : " + str(NFFT) +
        "    CP : " + str(CP) + "\n"
        "Δf = 15 kHz    Durée utile : %.3f µs" % (TU*1e6) +
        "    Durée CP : %.3f µs" % (TCP*1e6) +
        "    BER : jusqu'à " + str(total_bits) + " bits par SNR"
    )
    tk.Label(
        fen, text=resume, bg="#e4eaf2", fg="#263746",
        font=("Consolas", 9), justify="left", padx=10, pady=6
    ).pack(side="bottom", fill="x")

    zone = tk.Frame(fen)
    zone.pack(fill="both", expand=True)
    graphes = TableauGraphiques(zone)

    # 01 Constellation
    graphes.ajouter(
        "01 - Constellation " + modulation,
        [{"nom": "Constellation idéale",
          "x": [z.real for z in constellation],
          "y": [z.imag for z in constellation]}],
        "I", "Q", mode="scatter", egal=True, axes_zero=True,
        textes=[(z.real, z.imag, str(i), 9, -9, "#222222")
                for i, z in enumerate(constellation)]
    )

    # 02 Signal temporel
    n_aff = min(500, len(signal))
    graphes.ajouter(
        "02 - Signal OFDM temporel",
        [{"nom": "Signal OFDM",
          "x": [i/FS*1000 for i in range(n_aff)],
          "y": [signal[i].real for i in range(n_aff)]}],
        "Temps (ms)", "Amplitude"
    )

    # 03 Comparaison avec et sans CP (deux symboles)
    for i in range(2):
        avec = [v.real for v in signal_avec_cp[i]]
        sans = [v.real for v in signal_sans_cp[i]]
        graphes.ajouter(
            "03" + "ab"[i] + " - Symbole OFDM " + str(i+1) + " : avec et sans CP",
            [
                {"nom": "Sans CP", "x": list(range(CP, NFFT+CP)), "y": sans,
                 "marqueur": "o", "taille": 2},
                {"nom": "Avec CP", "x": list(range(NFFT+CP)), "y": avec,
                 "couleur": "#d32f2f", "tirets": True},
                {"nom": "Fin du CP", "x": [CP, CP], "y": [min(avec), max(avec)],
                 "couleur": "#2e7d32", "tirets": True}
            ],
            "Numéro d'échantillon", "Amplitude", xmin=0, xmax=NFFT+CP
        )

    # 04 Sous-porteuses
    graphes.ajouter(
        "04 - Sous-porteuses OFDM",
        [{"nom": "Porteuse " + str(k+1), "x": [v*1e6 for v in t],
          "y": sous_porteuses[k]} for k in range(n_active)],
        "Temps (µs)", "Amplitude"
    )

    # 05 Spectres individuels
    graphes.ajouter(
        "05 - Spectres individuels des sous-porteuses",
        [{"nom": "Porteuse " + str(k+1), "x": [v/1000 for v in f_spectre],
          "y": spectres_individuels[k]} for k in range(n_active)],
        "Fréquence (kHz)", "Puissance normalisée"
    )

    # 06 DSP lineaire
    graphes.ajouter(
        "06 - DSP OFDM en échelle linéaire",
        [{"nom": "DSP linéaire", "x": freq_dsp, "y": dsp}],
        "Fréquence (kHz)", "DSP"
    )

    # 07 DSP en dB
    graphes.ajouter(
        "07 - DSP OFDM en échelle dB",
        [{"nom": "DSP en dB", "x": freq_dsp, "y": dsp_db}],
        "Fréquence (kHz)", "DSP (dB)"
    )

    # 08 Canaux
    graphes.ajouter(
        "08a - Module de la réponse fréquentielle",
        [{"nom": "Non sélectif", "x": freq_canaux, "y": module_non},
         {"nom": "Sélectif", "x": freq_canaux, "y": module_sel}],
        "Fréquence (kHz)", "|H(f)|"
    )
    graphes.ajouter(
        "08b - Phase de la réponse fréquentielle",
        [{"nom": "Non sélectif", "x": freq_canaux, "y": phase_non},
         {"nom": "Sélectif", "x": freq_canaux, "y": phase_sel}],
        "Fréquence (kHz)", "Phase (°)"
    )

    # 09 Reponse impulsionnelle
    graphes.ajouter(
        "09 - Réponse impulsionnelle du canal",
        [{"nom": "Réponse impulsionnelle",
          "x": list(range(len(h_selectif))), "y": h_selectif, "stem": True}],
        "Echantillon", "Amplitude", xmin=-0.5, xmax=len(h_selectif)-0.5, ymin=0
    )

    # 10 ISI
    module_isi = [abs(v) for v in sortie_isi]
    graphes.ajouter(
        "10 - Propagation du canal et effet de l'ISI sans CP",
        [{"nom": "Sortie du canal", "x": list(range(len(module_isi))),
          "y": module_isi},
         {"nom": "Début du deuxième symbole", "x": [NFFT, NFFT],
          "y": [0, max(module_isi)], "couleur": "#d32f2f", "tirets": True}],
        "Echantillons", "Amplitude"
    )

    # 10b Sans CP : symboles 1 et 2 apres le canal
    # Le symbole 2 est rapproche du symbole 1 (RAPPROCHEMENT_SYMBOLE_2 echantillons)
    debut2 = NFFT - RAPPROCHEMENT_SYMBOLE_2
    y_s1 = [v.real for v in sortie_s1]
    y_s2 = [v.real for v in sortie_s2]
    bas_s = min(y_s1 + y_s2)
    haut_s = max(y_s1 + y_s2)
    graphes.ajouter(
        "10b - SANS préfixe cyclique : symbole 2 très proche du symbole 1 " +
        "(rapproché de " + str(RAPPROCHEMENT_SYMBOLE_2) + " échantillons)",
        [
            {"nom": "Symbole 1", "x": list(range(len(y_s1))), "y": y_s1,
             "couleur": "#1565c0", "marqueur": "o", "taille": 2},
            {"nom": "Symbole 2", "x": [debut2 + i for i in range(len(y_s2))],
             "y": y_s2, "couleur": "#d32f2f", "marqueur": "o", "taille": 2},
            {"nom": "Début du symbole 2", "x": [debut2, debut2],
             "y": [bas_s, haut_s], "couleur": "#555555", "tirets": True},
            {"nom": "Fin du symbole 1 (avec sa queue)",
             "x": [NFFT+nb_chevauche-1, NFFT+nb_chevauche-1], "y": [bas_s, haut_s],
             "couleur": "#ef6c00", "tirets": True}
        ],
        "Numéro d'échantillon", "Amplitude"
    )

    # 10c Avec CP : symboles 1 et 2 apres le canal
    bloc_cp = NFFT + CP
    y_b1 = [v.real for v in sortie_b1]
    y_b2 = [v.real for v in sortie_b2]
    bas_b = min(y_b1 + y_b2)
    haut_b = max(y_b1 + y_b2)
    graphes.ajouter(
        "10c - AVEC préfixe cyclique : symboles 1 et 2 après le canal",
        [
            {"nom": "Symbole 1 (partie utile)",
             "x": list(range(CP, len(y_b1))), "y": y_b1[CP:],
             "couleur": "#1565c0", "marqueur": "o", "taille": 2},
            {"nom": "Symbole 2 (partie utile)",
             "x": [bloc_cp + i for i in range(CP, len(y_b2))], "y": y_b2[CP:],
             "couleur": "#d32f2f", "marqueur": "o", "taille": 2},
            {"nom": "Préfixe cyclique du symbole 1",
             "x": list(range(CP+1)), "y": y_b1[:CP+1],
             "couleur": "#7b1fa2", "marqueur": "o", "taille": 2},
            {"nom": "Préfixe cyclique du symbole 2",
             "x": [bloc_cp + i for i in range(CP+1)], "y": y_b2[:CP+1],
             "couleur": "#7b1fa2", "marqueur": "o", "taille": 2},
            {"nom": "Début du symbole 2", "x": [bloc_cp, bloc_cp],
             "y": [bas_b, haut_b], "couleur": "#555555", "tirets": True},
            {"nom": "Fin de la queue du symbole 1",
             "x": [bloc_cp+nb_chevauche-1, bloc_cp+nb_chevauche-1],
             "y": [bas_b, haut_b], "couleur": "#ef6c00", "tirets": True},
            {"nom": "Début de la partie utile du symbole 2",
             "x": [bloc_cp+CP, bloc_cp+CP], "y": [bas_b, haut_b],
             "couleur": "#2e7d32", "tirets": True}
        ],
        "Numéro d'échantillon", "Amplitude"
    )

    # 11 Egalisation
    graphes.ajouter(
        "11 - Constellation après égalisation",
        [{"nom": "Symboles égalisés",
          "x": [z.real for z in constellation_egalisee],
          "y": [z.imag for z in constellation_egalisee]}],
        "I", "Q", mode="scatter", egal=True
    )

    # 12 BER
    series_ber = [
        {"nom": "AWGN (simulation + calcul analytique)", "x": snr_awgn,
         "y": log_awgn, "couleur": "#1f77b4", "marqueur": "o"}
    ]
    series_ber.append({"nom": "Rayleigh multitrajet simulé", "x": snr_ray,
                       "y": log_ray, "couleur": "#ff7f0e", "marqueur": "s"})
    if ber_theo_log:
        series_ber.append({"nom": "BPSK théorique AWGN", "x": snr_theo,
                           "y": ber_theo_log, "couleur": "#d62728",
                           "tirets": True})
    graphes.ajouter(
        "12 - BER en fonction de SNR - " + modulation,
        series_ber, "SNR (dB)", "BER",
        xmin=0, xmax=SNR_MAX_DB, ymin=ymin_log, ymax=0,
        y_tick_log=True
    )

    fen.mainloop()


# -------------------- PROGRAMME PRINCIPAL --------------------

if __name__ == "__main__":
    configuration = lancer_configuration()

    if configuration:
        simulation(configuration)