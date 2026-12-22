---
titolo_ricerca: "Campionatori veloci per la diffusione"
descrizione: "Come generare con meno passi: risolvere l'equazione della
  diffusione con metodi numerici di ordine alto invece di simularla, e quale
  campionatore usare."
---
# Meno passi: risolvere l'equazione invece di simularla

Il metodo che tutti conoscono per seguire numericamente una traiettoria è
quello che Eulero descrive nelle *Institutiones calculi integralis* del 1768:
si calcola la direzione in cui si sta andando, si avanza di un piccolo passo in
quella direzione e si ripete il calcolo nel punto raggiunto. Con passi
abbastanza piccoli il metodo funziona. È il più semplice di tutti ed è del
primo ordine, cioè il suo errore diminuisce solo in proporzione al passo: per
questo, fra i metodi in uso, è tra i meno precisi. Ha poi un secondo limite:
non sfrutta nulla di ciò che dell'equazione si conosce in anticipo, e la tratta
come una scatola nera da interrogare a ogni passo.

L'equazione della diffusione ha invece una struttura particolare, detta
**semilineare** (*semi-linear*): il suo secondo membro è la somma di un termine
lineare nello stato e di un termine che contiene la rete. Il termine lineare
deriva dallo schedule del rumore, che abbiamo scelto noi, e si risolve in forma
chiusa, senza alcuna approssimazione. Il termine che contiene la rete, e
soltanto quello, va approssimato numericamente. [Un integratore che tratta
separatamente i due termini ha portato il costo di un'immagine da qualche
centinaio di valutazioni della rete a una ventina]{.pt-matita}, con la stessa
rete e gli stessi pesi, senza alcun riaddestramento: la traiettoria è la
stessa, e cambia soltanto il modo, più accorto, di percorrerla.

## Metà dell'equazione si risolve a mano

`````{tab} Elementare

Una barca scende lungo un fiume, spinta da due forze. La prima è la corrente,
che la trascina in un modo del tutto prevedibile, perché del fiume abbiamo la
carta, con i tratti lenti e le rapide. La seconda sono i colpi di remo di chi
sta a bordo, che dipendono da dove si trova la barca e da ciò che il rematore
vede.

Per prevedere dove arriverà la barca si può procedere in due modi. Il primo è
calcolare ogni secondo lo spostamento complessivo e sommare gli spostamenti: il
procedimento funziona, ma il lavoro è in parte sprecato, perché a ogni secondo
si ricalcola anche l'effetto della corrente, che era già noto. Il secondo è
tenere separati i due contributi. L'effetto della corrente si calcola una volta
per tutte con carta e penna (in termini tecnici, si integra), e i passi del
calcolo numerico si dedicano soltanto ai colpi di remo, che sono la parte
imprevedibile.

L'equazione della diffusione ha proprio questa forma. Un suo termine dice
«riscala lo stato di questo fattore», e il fattore dipende dallo schedule del
rumore, scelto da noi: per questo lo si conosce esattamente in qualunque
istante, come la corrente sulla carta del fiume. L'altro termine dice «e adesso
correggi lo stato come indica la rete», ed è l'unico che non si conosce in
anticipo: sono i colpi di remo.

Un metodo che tratta i due termini allo stesso modo, come quello di Eulero,
spreca passi per ricalcolare qualcosa che è già noto. [Un metodo che li separa,
invece, dedica tutti i suoi passi al termine che conta]{.pt-matita}. Il
guadagno è grande per due ragioni. La prima è che lungo il ritorno il fattore
di scala cambia di ordini di grandezza, e un metodo che lo segue a piccoli
passi accumula un errore che il calcolo esatto evita. La seconda è che verso la
fine la correzione della rete diventa molto sensibile, perché quando il rumore
rimasto è poco basta uno scostamento minuscolo dello stato per cambiarla di
molto. Anche l'intensità di quella correzione dipende dallo schedule: il metodo
che separa i due termini la calcola in anticipo, quello di Eulero no, e in quel
tratto dovrebbe fare passi cortissimi.

`````

`````{tab} Superiore

Scritta con la parametrizzazione sul rumore, la PF-ODE ha struttura
semilineare:

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t}
= \underbrace{f(t)\,\mathbf{x}}_{\text{lineare, noto}}
+ \underbrace{\frac{g^2(t)}{2\sigma_t}\,
\boldsymbol{\epsilon}_\theta(\mathbf{x},t)}_{\text{non lineare, la rete}} ,
$$

dove si è usata la relazione $\nabla\log p_t =
-\boldsymbol{\epsilon}_\theta/\sigma_t$. La parte lineare ammette una soluzione
esatta con il metodo del fattore integrante. Posto $\alpha_t =
\exp\!\big(\int_0^t f\big)$, la variazione delle costanti fornisce, per un
passo da $s$ a $t$,

$$
\mathbf{x}_t = \frac{\alpha_t}{\alpha_s}\,\mathbf{x}_s
+ \alpha_t\int_s^t \frac{g^2(u)}{2\,\alpha_u\,\sigma_u}\,
\boldsymbol{\epsilon}_\theta(\mathbf{x}_u,u)\,\mathrm{d}u .
$$

Il primo addendo è esatto per qualunque ampiezza del passo: non contiene alcuna
approssimazione, e quindi non accumula errore. Ne segue che [tutto l'errore di
discretizzazione sta nell'integrale, cioè nella sola parte che dipende dalla
rete]{.pt-matita}.

Un metodo che risolve esattamente la parte lineare e approssima soltanto
l'integrale si chiama **integratore esponenziale** (*exponential integrator*).
È una famiglia di metodi sviluppata per i problemi rigidi (*stiff*), cioè
quelli con costanti di tempo molto più brevi del passo che si vorrebbe usare.
Nella PF-ODE, però, la rigidità sta nel termine della rete, vicino a $t = 0$,
mentre il coefficiente lineare $f(t) = -\tfrac12\beta(t)$ ne è esente: resta
fra $-0{,}05$ e $-10$, e all'indietro, nel verso della generazione, allarga lo
stato invece di smorzarlo. A otto passi uniformi ($\Delta t = 1/8$) vale
$|\Delta t\, f| \le 1{,}25$, quindi la parte lineare non contiene nulla che
vari molto più in fretta del passo, e non è rigida. Lungo l'intera traiettoria,
però, il fattore di scala che essa produce varia di ordini di grandezza, e un
metodo che approssima la parte lineare passo per passo, come Eulero, accumula
su di essa un errore che la soluzione esatta evita.

Il termine della rete si comporta diversamente. Con
$\boldsymbol{\epsilon}_\theta \approx (\mathbf{x} -
\alpha_t\mathbf{x}_0)/\sigma_t$, la sua derivata rispetto a $\mathbf{x}$ vale
circa $g^2(t)/(2\sigma_t^2)$, che sul banco di prova passa da $10$ a $t = 1$ a
circa $545$ a $t = 10^{-3}$. Il cambio di variabile verso il log-rapporto
segnale-rumore $\lambda$ neutralizza questa rigidità: il coefficiente davanti
alla rete, che contiene $1/\sigma_t$, diventa il peso $e^{-\lambda}$, che si
integra in forma chiusa, e resta da approssimare la sola
$\hat{\boldsymbol{\epsilon}}_\theta(\lambda)$, che in $\lambda$ varia
lentamente. Eulero a passi uniformi in $t$ non ha nessuno dei due accorgimenti:
non integra in forma chiusa il peso e non lavora nella variabile in cui la rete
varia lentamente. Per questo si comporta peggio di quanto prometterebbe il suo
ordine nominale.

`````

## Il tempo giusto non è il tempo

`````{tab} Elementare

C'è una seconda idea, indipendente dalla prima e altrettanto efficace: scegliere
bene come distribuire i passi lungo il percorso.

Distribuire i passi in modo uniforme nel tempo sembra la scelta naturale, ma
non lo è, perché lungo il percorso non succede sempre la stessa quantità di
cose. Nella prima parte del ritorno l'immagine non si distingue dal rumore, e i
cambiamenti sono grossolani; nell'ultimo tratto si decidono i dettagli, e lì
servono passi fitti. Con passi uniformi nel tempo, parecchi cadono dove non
servono.

[Conviene distribuire i passi secondo quanto segnale c'è rispetto al rumore, e
misurare questa quantità per moltiplicazioni invece che per somme]{.pt-matita}.
Ad esempio, un passo porta il rapporto fra segnale e rumore da un centesimo a
un decimo, il successivo da un decimo a 1, quello dopo ancora da 1 a 10. Ogni
passo moltiplica il rapporto per dieci, cioè lo cambia nella stessa
proporzione, e per questo i passi risultano ugualmente informativi. Misurare
una grandezza in questo modo, per fattori invece che per differenze, vuol dire
usare una scala logaritmica.

Questa scelta è un cambio di variabile: un'operazione che non modifica
l'equazione, ma soltanto il modo di percorrerla, e che può produrre già una
parte importante del risparmio. Il guadagno però dipende dal metodo: la stessa
spaziatura che aiuta molto un metodo può peggiorarne un altro. Per questo nelle
librerie la spaziatura dei passi è un'impostazione a sé, indipendente dal
metodo di calcolo: cambiando la spaziatura cambia l'immagine, anche se il
metodo resta lo stesso.

`````

`````{tab} Superiore

Introduciamo il **log-rapporto segnale-rumore**

$$
\lambda_t := \log\frac{\alpha_t}{\sigma_t},
$$

che è una funzione strettamente decrescente di $t$, e quindi invertibile:
$t = t_\lambda(\lambda)$. Il rapporto che compare nella definizione è quello
fra le ampiezze; di conseguenza $\lambda_t$ è la metà del logaritmo del
rapporto segnale-rumore $\mathrm{SNR}(t) = \alpha_t^2/\sigma_t^2$ della
sezione sul limite continuo, e infatti DPM-Solver lo chiama *half-logSNR*. Chi
definisce il log-SNR in base al rapporto fra le potenze trova $2\lambda_t$ dove
qui compare $\lambda_t$.

Con il cambio di variabile nell'integrale, e usando l'identità
$\mathrm{d}\lambda = -\tfrac{g^2}{2\sigma_t^2}\mathrm{d}t$, valida per gli
schedule affini, la soluzione esatta assume la forma

$$
\mathbf{x}_t = \frac{\alpha_t}{\alpha_s}\,\mathbf{x}_s
- \alpha_t\int_{\lambda_s}^{\lambda_t} e^{-\lambda}\,
\hat{\boldsymbol{\epsilon}}_\theta(\lambda)\,\mathrm{d}\lambda ,
$$

dove $\hat{\boldsymbol{\epsilon}}_\theta(\lambda) :=
\boldsymbol{\epsilon}_\theta(\mathbf{x}_{t_\lambda},t_\lambda)$. Questa
riscrittura è il fondamento di DPM-Solver {cite}`lu2022dpm`, e ha due
conseguenze.

La prima riguarda l'integrale, che è pesato esponenzialmente e quindi si
approssima bene sviluppando $\hat{\boldsymbol{\epsilon}}$ in serie di Taylor in
$\lambda$. I coefficienti che servono sono gli integrali
$\int e^{-\lambda}\lambda^k\,\mathrm{d}\lambda$, che hanno una primitiva
elementare, per cui non occorre alcuna quadratura numerica.

La seconda riguarda la griglia dei passi. [Distribuire i passi uniformemente in
$\lambda$ invece che in $t$ li concentra dove il termine della rete è più
ripido]{.pt-matita}, e su schedule come quello lineare di DDPM la differenza
fra le due griglie, a parità di valutazioni, è sostanziale. Il verso della
differenza dipende però dal metodo e dallo schedule del rumore, come mostra il
banco di prova. Per questo motivo nei campionatori delle librerie la griglia è
un parametro separato dal metodo.

La parametrizzazione che le librerie hanno adottato più di tutte è quella di
Karras e colleghi {cite}`karras2022elucidating`. Si scrive il dato rumoroso come
$\mathbf{x} = \mathbf{x}_0 + \sigma\boldsymbol{\epsilon}$ e si usa $\sigma$
stesso come tempo, così che la PF-ODE diventa
$\mathrm{d}\mathbf{x}/\mathrm{d}\sigma = \big(\mathbf{x} - D_\theta(\mathbf{x};\sigma)\big)/\sigma$,
con $D_\theta$ la rete che stima $\mathbf{x}_0$. La griglia è

$$
\sigma_i = \Big(\sigma_{\max}^{1/\rho}
  + \tfrac{i}{N-1}\big(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho}\big)\Big)^{\rho},
\qquad i = 0, \dots, N-1,
$$

con $\rho = 7$, $\sigma_{\min} = 0{,}002$ e $\sigma_{\max} = 80$. Per
$\rho = 1$ la griglia sarebbe uniforme in $\sigma$, per $\rho \to \infty$
geometrica, cioè uniforme in $\lambda = -\log\sigma$; il valore $\rho = 7$ sta
fra i due casi. Il metodo è quello di Heun, del secondo ordine: compie un passo
di Eulero, valuta la rete una seconda volta nel punto d'arrivo e fa la media
delle due pendenze; l'ultimo passo, verso $\sigma = 0$, è lasciato a Eulero. Le
valutazioni della rete sono quindi $2N - 1$, e su CIFAR-10 ne bastano
trentacinque. Le librerie attivano questa griglia con l'opzione dei «sigma di
Karras».

`````

## DDIM è il primo gradino della scala, e si vede

`````{tab} Elementare

Torniamo alla barca, con l'effetto della corrente già calcolato con carta e
penna. Resta da stimare l'effetto dei colpi di remo lungo ciascun tratto, e la
stima più semplice consiste nel supporre che il rematore continui a remare, per
tutto il tratto, come all'inizio. Il calcolo che ne risulta era già noto: è
DDIM, il campionatore veloce comparso pochi mesi dopo DDPM. All'epoca ci si era
arrivati per tutt'altra strada, quella raccontata nella {doc}`sezione su come
funziona la diffusione
</ModelliDiffusione/come-funziona>`; [visto da qui, DDIM è il primo gradino di
una scala]{.pt-matita}.

I gradini della scala si chiamano **ordini**. Un metodo del primo ordine, come
DDIM, stima ogni tratto guardando soltanto come rema il rematore all'inizio.
Un metodo del secondo ordine lo guarda anche a metà strada, controlla se il suo
modo di remare sta cambiando e corregge la stima di conseguenza: interroga la
rete due volte invece di una, ma ottiene un passo molto più preciso. L'ordine
indica quanto rapidamente diminuisce l'errore quando si accorciano i passi. Se
i passi si dimezzano, l'errore di un metodo del primo ordine si dimezza, mentre
quello di un metodo del secondo ordine diventa quattro volte più piccolo.
Riconoscere in DDIM il primo gradino ha un vantaggio pratico immediato: indica
come costruire il secondo.

`````

`````{tab} Superiore

Approssimando $\hat{\boldsymbol{\epsilon}}_\theta(\lambda)\approx
\hat{\boldsymbol{\epsilon}}_\theta(\lambda_s)$, cioè trattando la predizione
della rete come costante sul passo, l'integrale si calcola in forma chiusa e
resta

$$
\mathbf{x}_t = \frac{\alpha_t}{\alpha_s}\,\mathbf{x}_s
- \sigma_t\big(e^{h}-1\big)\,
\boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s),
\qquad h := \lambda_t - \lambda_s ,
$$

che, scritta in un'altra forma, è l'aggiornamento DDIM
{cite}`song2021denoising`:

$$
\mathbf{x}_t = \alpha_t\underbrace{\frac{\mathbf{x}_s
- \sigma_s\boldsymbol{\epsilon}_\theta}{\alpha_s}}_{\hat{\mathbf{x}}_0}
+ \sigma_t\,\boldsymbol{\epsilon}_\theta .
$$

Le due scritture sono equivalenti, e la seconda è quella con cui DDIM viene
presentato di solito: si stima il dato pulito e lo si riporta al livello di
rumore successivo. L'errore locale è $O(h^2)$ e quello globale $O(h)$: [DDIM è
un metodo del primo ordine e un integratore esponenziale, non il metodo di
Eulero applicato alla PF-ODE nel tempo $t$]{.pt-matita}. La differenza fra i
due si misura sul banco di prova, e risulta grande. Nelle variabili di Karras e
colleghi, cioè $\mathbf{x}/\alpha_t$ con $\sigma_t/\alpha_t$ come tempo, lo
stesso passo coincide invece con un passo di Eulero.

Il metodo del secondo ordine, DPM-Solver-2, valuta la rete anche in un punto
intermedio $s_1$, scelto in modo che $\lambda_{s_1} = \lambda_s + r_1 h$:

$$
\begin{aligned}
\mathbf{u} &= \frac{\alpha_{s_1}}{\alpha_s}\,\mathbf{x}_s
- \sigma_{s_1}\big(e^{r_1 h}-1\big)\,
\boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s),
\\
\mathbf{x}_t &= \frac{\alpha_t}{\alpha_s}\,\mathbf{x}_s
- \sigma_t\big(e^{h}-1\big)\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s)
- \frac{\sigma_t}{2r_1}\big(e^{h}-1\big)
\big(\boldsymbol{\epsilon}_\theta(\mathbf{u},s_1)
- \boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s)\big) ,
\end{aligned}
$$

dove l'ultimo termine corregge il passo del primo ordine con la variazione di
$\boldsymbol{\epsilon}_\theta$ fra l'inizio del passo e il punto intermedio,
cioè con una stima della sua derivata in $\lambda$. Con $r_1 = \tfrac12$ i due
termini in $\boldsymbol{\epsilon}_\theta(\mathbf{x}_s,s)$ si elidono e resta
$\mathbf{x}_t = (\alpha_t/\alpha_s)\,\mathbf{x}_s -
\sigma_t(e^{h}-1)\,\boldsymbol{\epsilon}_\theta(\mathbf{u},s_1)$, che è il passo
usato sul banco di prova: due valutazioni per passo, con errore globale
$O(h^2)$ {cite}`lu2022dpm`.

`````

Per verificare che queste tre scelte convengano davvero (risolvere in forma
chiusa la parte lineare, distribuire i passi secondo il rapporto
segnale-rumore, usare un ordine più alto) si usa lo stesso banco di prova della
{doc}`sezione sul limite continuo </ModelliDiffusione/sde-e-ode>`: una
distribuzione con due sole mode, un punteggio esatto calcolato con una
formula, nessuna rete addestrata. In questo modo i metodi si confrontano fra
loro senza che la qualità del modello influisca sul risultato.

```python
import numpy as np

MODI = np.array([-1.5, 1.5])
T_MIN = 1e-3
B_MIN, B_MAX = 0.1, 20.0
beta = lambda t: B_MIN + t * (B_MAX - B_MIN)
alpha = lambda t: np.exp(-0.5 * (B_MIN * t + 0.5 * (B_MAX - B_MIN) * t**2))
sigma = lambda t: np.sqrt(1 - alpha(t)**2)
lam = lambda t: np.log(alpha(t) / sigma(t))          # log-SNR

def eps(x, t):
    """La rete perfetta: il rumore atteso, in forma chiusa."""
    a, s = alpha(t), sigma(t)
    d = x[:, None] - a * MODI[None, :]
    w = np.exp(-0.5 * (d / s)**2)
    w /= w.sum(axis=1, keepdims=True)
    return (w * d).sum(axis=1) / s

# t in funzione di lambda, invertito una volta sola su una griglia fitta
_t = np.linspace(T_MIN, 1.0, 200_001)
_l = lam(_t)
t_di_lam = lambda L: float(np.interp(L, _l[::-1], _t[::-1]))

rng = np.random.default_rng(0)
z = rng.normal(size=2000)

def eulero(M):
    """Eulero in t: tratta l'equazione come una scatola nera."""
    ts = np.linspace(1.0, T_MIN, M + 1)
    x = z.copy()
    for k in range(M):
        t = ts[k]
        campo = -0.5 * beta(t) * x + 0.5 * beta(t) / sigma(t) * eps(x, t)
        x = x + (ts[k + 1] - t) * campo
    return x

def ddim(M):
    """Integratore esponenziale del primo ordine, a passi uguali in lambda."""
    Ls = np.linspace(lam(1.0), lam(T_MIN), M + 1)
    x = z.copy()
    for k in range(M):
        s, t = t_di_lam(Ls[k]), t_di_lam(Ls[k + 1])
        h = Ls[k + 1] - Ls[k]
        x = alpha(t) / alpha(s) * x - sigma(t) * (np.exp(h) - 1) * eps(x, s)
    return x

def dpm2(M):
    """DPM-Solver del secondo ordine: due valutazioni per passo."""
    Ls = np.linspace(lam(1.0), lam(T_MIN), M + 1)
    x = z.copy()
    for k in range(M):
        s, t = t_di_lam(Ls[k]), t_di_lam(Ls[k + 1])
        h = Ls[k + 1] - Ls[k]
        m = t_di_lam(Ls[k] + h / 2)
        u = alpha(m) / alpha(s) * x - sigma(m) * (np.exp(h / 2) - 1) * eps(x, s)
        x = alpha(t) / alpha(s) * x - sigma(t) * (np.exp(h) - 1) * eps(u, m)
    return x

riferimento = dpm2(1000)                     # la soluzione, praticamente esatta
scarto = lambda x: float(np.abs(x - riferimento).mean())

print("valutazioni   Eulero      DDIM        DPM-2")
misure = {}
for N in (8, 16, 32, 64, 128):
    misure[N] = (scarto(eulero(N)), scarto(ddim(N)), scarto(dpm2(N // 2)))
    print(f"{N:11d}   {misure[N][0]:.3e}   {misure[N][1]:.3e}   "
          f"{misure[N][2]:.3e}")
# -> valutazioni   Eulero      DDIM        DPM-2
# ->           8   1.164e-01   1.265e-02   5.940e-02
# ->          16   3.015e-02   4.737e-03   5.012e-03
# ->          32   1.059e-02   2.063e-03   6.528e-04
# ->          64   5.673e-03   9.624e-04   1.411e-04
# ->         128   3.593e-03   4.650e-04   3.655e-05

print("ordine misurato:", [round(float(np.log(misure[32][i] / misure[128][i])
                                       / np.log(4)), 2) for i in range(3)])
# -> ordine misurato: [0.78, 1.07, 2.08]

# la griglia e il metodo, separati: ciascuno sulla griglia dell'altro
def eulero_in_lambda(M):
    Ls = np.linspace(lam(1.0), lam(T_MIN), M + 1)
    ts = [t_di_lam(L) for L in Ls]
    x = z.copy()
    for k in range(M):
        t = ts[k]
        campo = -0.5 * beta(t) * x + 0.5 * beta(t) / sigma(t) * eps(x, t)
        x = x + (ts[k + 1] - t) * campo
    return x

def ddim_in_t(M):
    ts = np.linspace(1.0, T_MIN, M + 1)
    x = z.copy()
    for k in range(M):
        s, t = ts[k], ts[k + 1]
        h = lam(t) - lam(s)
        x = alpha(t) / alpha(s) * x - sigma(t) * (np.exp(h) - 1) * eps(x, s)
    return x

print("32 valutazioni: Eulero in lambda", f"{scarto(eulero_in_lambda(32)):.3e}",
      "  DDIM in t", f"{scarto(ddim_in_t(32)):.3e}")
rapporto = scarto(eulero_in_lambda(32)) / scarto(eulero_in_lambda(128))
print("ordine di Eulero in lambda:", round(float(np.log(rapporto) / np.log(4)), 2))
# -> 32 valutazioni: Eulero in lambda 2.787e-03   DDIM in t 1.143e-03
# -> ordine di Eulero in lambda: 1.09
```

Gli ordini misurati, cioè gli esponenti $p$ per cui raddoppiando i passi
l'errore si divide per $2^p$, confermano la teoria per due metodi su tre: DDIM
è del primo ordine ($1{,}07$), DPM-Solver del secondo ($2{,}08$), mentre
Eulero non raggiunge il primo ordine ($0{,}78$). La tabella, però, mescola
l'effetto del metodo con quello della griglia: Eulero procede a passi uniformi
in $t$, DDIM e DPM-Solver a passi uniformi in $\lambda$.

Per separare i due effetti si scambiano le griglie fra Eulero e DDIM, sullo
stesso banco di prova. Sulla griglia in $\lambda$ Eulero torna del primo ordine
($1{,}09$), e a trentadue valutazioni il suo scarto scende da
$1{,}1 \cdot 10^{-2}$ a $2{,}8 \cdot 10^{-3}$; DDIM, invece, sulla griglia
uniforme in $t$ fa meglio che su quella in $\lambda$ ($1{,}1 \cdot 10^{-3}$
contro $2{,}1 \cdot 10^{-3}$). Il ritardo di Eulero viene quindi soprattutto
dalla griglia, che in $t$ lascia pochi passi dove il termine della rete è più
ripido. Quale griglia convenga, d'altra parte, dipende dal metodo e dallo
schedule del rumore.

La {numref}`fig-griglie-di-passi` mette a confronto le due griglie, disegnate
una sopra l'altra.

```{figure} ../figures/griglie-di-passi.svg
:name: fig-griglie-di-passi
:alt: "Due righe con 16 passi ciascuna sull'intervallo che va dal rumore (a sinistra) al dato pulito (a destra). Nella griglia uniforme in t i passi sono equidistanti; in quella uniforme in lambda si infittiscono verso il dato, e nell'ultimo decimo ne cadono 6 invece di 2. Accanto a ogni riga lo scarto dopo 32 valutazioni: sulla griglia in t vince DDIM, e sulla griglia in lambda Eulero migliora di quasi quattro volte, mentre DDIM peggiora."
:width: 100%

Gli stessi sedici passi, distribuiti in due modi fra il rumore e il dato
pulito. La griglia uniforme in $\lambda$ si infittisce verso il dato, dove il
termine della rete è ripido: a trentadue valutazioni lo scarto di Eulero
diventa quasi quattro volte più piccolo, mentre quello di DDIM cresce. Gli
scarti sono quelli stampati dal codice della sezione.
```

Resta da tradurre gli scarti in valutazioni della rete, perché è il loro numero
a determinare il costo reale di un campione. Per raggiungere lo scarto che DDIM
ottiene con trentadue valutazioni, a Eulero ne servono più di centoventotto,
mentre a DPM-Solver del secondo ordine ne basta una ventina: la stima si ricava
interpolando fra le righe della tabella con sedici e con trentadue valutazioni.
Con le stesse trentadue valutazioni, poi, DPM-Solver è già tre volte più
preciso di DDIM.

## Quando l'ordine alto smette di aiutare

La tabella delle misure contiene anche un controesempio, a prima vista
sorprendente.

`````{tab} Elementare

Con otto sole valutazioni il metodo del secondo ordine fa peggio di quello del
primo: il suo scarto è di quasi sei centesimi, contro poco più di uno. Non si
tratta di un errore nei numeri: [i metodi di ordine alto sono più precisi
quando i passi sono piccoli, e più fragili quando sono grandi]{.pt-matita}. Un
metodo del secondo ordine guarda avanti usando l'informazione raccolta a metà
del passo. Se il passo è enorme, quella informazione viene da un punto molto
lontano da quello in cui il passo finirà, e la correzione peggiora il risultato
invece di migliorarlo.

Dove cada il confine dipende però dal problema. Sul banco di prova cade attorno
alle sedici valutazioni; nei modelli veri cade molto più in basso, tanto che lì
l'ordine alto vince già con dieci valutazioni, e lo stesso rovesciamento si
vede semmai fra il secondo ordine e il terzo.

In pratica, l'ordine alto incontra altri due limiti.

Il primo riguarda la guida, la tecnica descritta nella {doc}`sezione su Stable
Diffusion </ModelliDiffusione/stable-diffusion>`: interroga la rete due volte,
con la richiesta e senza, e moltiplica la differenza fra le due risposte per
sette o dieci. Questa moltiplicazione rende l'uscita della rete molto più
grande del normale. Un metodo del secondo ordine, a partire dalle risposte già
ottenute, prevede come la risposta cambierà lungo il passo (questa operazione
si chiama estrapolazione); su una grandezza così amplificata la previsione
diventa imprecisa, e il passo devia dalla traiettoria. Il rimedio è cambiare la
grandezza su cui si fa la previsione. Invece del disturbo si prevede la stima
dell'immagine pulita: con la guida forte anche questa esce dai limiti, ma i
limiti di un'immagine sono noti, e vi si può riportare dentro. È la modifica
che porta da DPM-Solver a DPM-Solver++, con i suoi due «più», ed è pensata per
la generazione con la guida, che in pratica usano tutti.

Il secondo limite è che, sotto una certa soglia, la precisione non dipende più
dal metodo. Se la rete stima il disturbo con un proprio errore, nessun
integratore può correggere quell'errore: si arriva a un pavimento, e da lì
in giù aumentare l'ordine o il numero dei passi non serve. Per scendere sotto
quel pavimento bisogna cambiare il modello, e i modi per farlo sono l'argomento
della {doc}`sezione sui generatori a un passo </ModelliDiffusione/pochi-passi>`.

`````

`````{tab} Superiore

Consideriamo tre limiti dell'ordine alto, per importanza pratica decrescente.

**Stabilità a passo grande.** L'errore locale di un metodo di ordine $p$ è
$O(h^{p+1})$, con una costante proporzionale alla derivata $p$-esima di
$\hat{\boldsymbol{\epsilon}}$ in $\lambda$. [Per $h$ grande la costante prevale
sull'esponente, e la gerarchia degli ordini si rovescia]{.pt-matita}. Sul banco
di prova il punto di pareggio fra primo e secondo ordine cade attorno alle
sedici valutazioni. Si noti che questa soglia non si trasferisce ai modelli
addestrati. Nel lavoro di DPM-Solver, su CIFAR-10, l'ordine alto batte DDIM già
a dieci valutazioni, e il rovesciamento si osserva fra secondo e terzo ordine:
a dodici valutazioni prevale il secondo, a diciotto il terzo
{cite}`lu2022dpm`. È una delle ragioni per cui le librerie adottano come
predefinito il secondo ordine e non il terzo.

**Guida forte.** Con la classifier-free guidance la quantità integrata è
$\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\varnothing +
w\,(\boldsymbol{\epsilon}_c-\boldsymbol{\epsilon}_\varnothing)$, dove
$\boldsymbol{\epsilon}_\varnothing$ e $\boldsymbol{\epsilon}_c$ sono la
predizione senza il testo e con il testo, e $w$ è il peso della guida (un
numero, da non confondere con il peso $w(t)$ della loss). La norma di
$\tilde{\boldsymbol{\epsilon}}$ cresce linearmente in $w$, e con la norma
cresce anche la sua derivata in $\lambda$. DPM-Solver++ {cite}`lu2022dpmpp`
risolve il problema con due modifiche. La prima riscrive l'integrale nella
parametrizzazione $\hat{\mathbf{x}}_0$: a guida alta anche il dato predetto
esce dall'intervallo dei dati, ma nei modelli che lavorano sui pixel
quell'intervallo è noto, e una soglia dinamica ve lo riporta, cosa che con il
rumore predetto non si può fare direttamente. Nei modelli latenti, i cui valori
non hanno limiti fissati, la soglia non si applica. La seconda adotta uno
schema multipasso invece che a passo singolo, cioè uno schema che riusa le
valutazioni precedenti, come i metodi di Adams: a parità di ordine compie una
sola valutazione nuova per passo: al secondo ordine, la metà di quelle di un
metodo a passo singolo. Nella parametrizzazione sul dato, con
$\hat{\mathbf{x}}_0$ al posto di $\boldsymbol{\epsilon}_\theta$, il passo del
primo ordine è

$$
\mathbf{x}_t = \frac{\sigma_t}{\sigma_s}\,\mathbf{x}_s
+ \alpha_t\big(1 - e^{-h}\big)\,\hat{\mathbf{x}}_0(\mathbf{x}_s, s),
$$

che è ancora DDIM. Il secondo ordine multipasso vi aggiunge un termine che
contiene la differenza fra le ultime due stime di $\hat{\mathbf{x}}_0$, sempre
con una sola valutazione nuova per passo. DEIS {cite}`zhang2023fast`, uscito
poco prima di DPM-Solver, arriva alla stessa famiglia di integratori
esponenziali per un'altra via: estrapola $\boldsymbol{\epsilon}_\theta$ con un
polinomio.

**Il pavimento dell'errore del modello.** Sia $\delta$ l'errore quadratico
medio della rete rispetto al punteggio vero. L'errore del campione generato
contiene allora un termine che dipende da $\delta$ e che nessun integratore
riduce. Le stime note, però, sono maggiorazioni: dicono che quel termine non
sparisce rimpicciolendo il passo, non che esista un pavimento sotto cui non si
possa scendere. Nei modelli veri, il punto in cui quel termine comincia a
dominare dipende dal modello e dal compito, e non esiste una cifra che valga
per tutti.
Si osserva che sotto le dieci valutazioni la qualità dei solutori che non
richiedono addestramento cala in modo netto. La ricerca è proseguita anche dopo
DPM-Solver++, con metodi come UniPC {cite}`zhao2023unipc`, ma in quella fascia
i guadagni si contano in punti di FID. Sotto quella soglia conviene cambiare
modello, e sceglierne uno che percorra una traiettoria più corta, o che la
salti.

`````

## In pratica: quale campionatore

```python
# lo scarto dal riferimento con quattro budget di valutazioni della rete
for N in (8, 16, 32, 64):
    print(N, f"{misure[N][1]:.1e}", f"{misure[N][2]:.1e}",
          "primo ordine" if misure[N][1] < misure[N][2] else "secondo ordine")
# -> 8 1.3e-02 5.9e-02 primo ordine
# -> 16 4.7e-03 5.0e-03 primo ordine
# -> 32 2.1e-03 6.5e-04 secondo ordine
# -> 64 9.6e-04 1.4e-04 secondo ordine
```

Sul banco di prova la regola è netta: [fino alle sedici valutazioni conviene il
primo ordine, oltre conviene il secondo]{.pt-matita}. Sui modelli veri il
principio resta valido, ma la soglia è diversa.

Nel lavoro di DPM-Solver, ad esempio, su CIFAR-10 con un modello addestrato,
l'ordine alto batte DDIM già con dieci valutazioni: il FID è $13{,}58$ per DDIM
e va da $6{,}4$ a $11{,}3$ per DPM-Solver, secondo la variante; a quindici
valutazioni è $8{,}92$ per DDIM, contro valori fra $3{,}8$ e $4{,}8$. Con pochi
passi, a rovesciarsi è invece il confronto fra secondo e terzo ordine. A dodici
valutazioni, su un modello a tempo continuo, il FID è $5{,}28$ per il secondo
ordine e $6{,}03$ per il terzo; a diciotto è $3{,}43$ per il secondo e $2{,}90$
per il terzo, che a quel punto fa meglio {cite}`lu2022dpm`. Questi numeri sono
riportati dal lavoro citato, non misurati qui.

Nelle librerie il primo ordine si chiama `DDIM`, e anche `Euler`, che però non
è l'Eulero della tabella: compie i suoi passi sulla scala del rumore invece che
sul tempo, e a parità di livelli di rumore coincide con DDIM. Il secondo ordine
si chiama `DPMSolverMultistep`, nella variante DPM-Solver++, oppure `Heun`.

La griglia si sceglie con un'impostazione a parte, e il nome può trarre in
inganno: il parametro chiamato *timestep spacing* sceglie fra tre spaziature
tutte uniformi nel tempo, mentre la griglia che concentra i passi dove servono
si attiva con un altro parametro, quello che ridistribuisce i livelli di
rumore.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L'equazione da percorrere è nota per metà. Un termine riscala lo stato
  secondo lo schedule del rumore, che abbiamo scelto noi, e si risolve con
  carta e penna; l'altro contiene la rete. I metodi che sfruttano questa
  struttura dedicano i passi soltanto al secondo termine, quelli generici a
  tutti e due.
- I passi vanno distribuiti non secondo il tempo ma secondo quanto segnale
  c'è rispetto al rumore, in scala logaritmica: così ogni passo cambia le cose
  nella stessa proporzione. La spaziatura è un parametro separato dal metodo:
  già da sola può produrre una parte del risparmio, ma quale convenga dipende
  dal metodo.
- DDIM è il primo gradino della scala degli ordini, ricavato per un'altra
  strada nel 2020. Riconoscerlo come tale indica subito come costruire i
  gradini successivi.
- Sul banco di prova, per raggiungere la precisione che DDIM ottiene con
  trentadue valutazioni, a Eulero ne servono più di centoventotto e a un
  metodo del secondo ordine una ventina; con trentadue valutazioni, il metodo
  del secondo ordine è già tre volte più preciso.
- L'ordine alto non conviene sempre. Con pochissimi passi è più fragile e fa
  peggio: sul banco di prova fino alle sedici valutazioni, mentre nei modelli
  veri il confine cade più in basso, e l'ordine alto vince già con dieci. Con
  la guida forte va riscritto in modo da prevedere la stima dell'immagine
  pulita invece del disturbo. Infine, sotto una certa soglia il limite diventa
  l'errore della rete, che nessun integratore può eliminare.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La PF-ODE è semilineare: la parte $f(t)\mathbf{x}$ ha soluzione esatta per
  fattore integrante, e l'intero errore di discretizzazione sta nell'integrale
  che contiene $\boldsymbol{\epsilon}_\theta$. I metodi che sfruttano questa
  separazione sono gli integratori esponenziali, una famiglia nata per i
  problemi stiff.
- Nel tempo $\lambda_t=\log(\alpha_t/\sigma_t)$ la soluzione è $\mathbf{x}_t =
  \frac{\alpha_t}{\alpha_s}\mathbf{x}_s -
  \alpha_t\int_{\lambda_s}^{\lambda_t}e^{-\lambda}
  \hat{\boldsymbol{\epsilon}}_\theta\,\mathrm{d}\lambda$: l'integrale è pesato
  esponenzialmente, quindi lo si approssima con uno sviluppo di Taylor in
  $\lambda$, i cui coefficienti $\int e^{-\lambda}\lambda^k\,\mathrm{d}\lambda$
  sono in forma chiusa.
- Troncando lo sviluppo all'ordine zero si ritrova DDIM,
  $\mathbf{x}_t=\frac{\alpha_t}{\alpha_s}\mathbf{x}_s-\sigma_t(e^h-1)
  \boldsymbol{\epsilon}_\theta$, che è quindi un integratore esponenziale del
  primo ordine e non l'Eulero sul tempo (con $\sigma_t/\alpha_t$ come tempo
  coincide con un passo di Eulero). Gli ordini misurati sul banco di prova
  sono $0{,}78$ per Eulero, $1{,}07$ per DDIM e $2{,}08$ per DPM-Solver-2.
- L'ordine alto ha tre limiti. Il primo è l'instabilità a passo grande: sul
  banco di prova il pareggio con il primo ordine cade attorno alle sedici
  valutazioni, mentre su CIFAR-10, con un modello addestrato, l'ordine alto
  vince già a dieci e il rovesciamento si vede fra secondo e terzo ordine. Il
  secondo è la norma di $\tilde{\boldsymbol{\epsilon}}$, che cresce con la
  guida; da qui DPM-Solver++, che estrapola $\hat{\mathbf{x}}_0$ ed è
  multipasso. Il terzo è il pavimento dovuto all'errore $\delta$ della rete.
- La griglia è una scelta separata dal metodo, e non ha una risposta
  unica: sul banco di prova la griglia uniforme in $\lambda$ migliora
  nettamente Eulero e penalizza DDIM. Per questo le librerie offrono più
  spaziature: uniforme in $t$, uniforme in $\lambda$, o quella di Karras e
  colleghi in $\sigma^{1/\rho}$.
```
`````

Il pavimento dell'errore del modello è il limite pratico di ogni modo di
percorrere meglio una traiettoria. Per scendere sotto le dieci valutazioni
bisogna quindi cambiare il problema: invece di seguire la traiettoria un tratto
alla volta con un solutore, si insegna a una rete a saltare da un capo
all'altro, cioè a coprire con una sola valutazione un tratto lungo, o l'intera
traiettoria.
