---
titolo_ricerca: "Addestrare un modello video: obiettivo, dati, FVD e VBench"
descrizione: "Che cosa impara un modello che genera video, e da che cosa: flow
  matching sul latente video, spostamento del rumore, cura dei dati e
  didascalie, addestramento per tappe, e perché FVD e VBench si lasciano
  ingannare da un video fermo."
---
# Insegnare il movimento: dati, addestramento, misura

L’addestramento di Stable Video Diffusion parte da 577 milioni di clip, circa
duecentododici anni di filmato, e dopo i filtri ne conserva 152 milioni
{cite}`blattmann2023stable`. Quasi tre clip su quattro vengono quindi scartati:
quelli in cui non si muove niente, quelli coperti di scritte, le inquadrature di
cattiva qualità e i clip la cui didascalia non corrisponde a ciò che si vede.
Ciò che si scarta conta quanto ciò che si tiene, perché un modello di
diffusione impara la distribuzione dei dati che riceve, e nel caso del video
quella distribuzione comprende anche il movimento: se metà dei clip mostrasse
un’inquadratura fissa, metà di ciò che il modello impara sarebbe restare fermo.

Ciò che il modello impara sul tempo dipende da che cosa gli si chiede di
predire a ogni passo dell’addestramento, da quali clip vede e in quale ordine,
e dal criterio con cui si giudicano i video che genera. Quest’ultima scelta
sembra la più innocua, ed è quella che può premiare proprio il video fermo che
la cura dei dati ha cercato di eliminare.

## L’obiettivo e quanto rumore mettere

Wan, HunyuanVideo e Movie Gen sono tre generatori di video i cui report sono
pubblici, e ciascuno addestra un {doc}`Transformer di diffusione
</ModelliDiffusione/diffusion-transformer>`, cioè una rete che riceve un latente
rumoroso e predice in quale direzione spostarlo. Il latente è la versione
compressa del clip che l’autoencoder della {doc}`sezione sulla compressione del
tempo </GenerazioneVideo/comprimere-il-tempo>` ricava dai fotogrammi, con meno
fotogrammi e meno posizioni per lato: è il tensore
$\mathbf{x}_0\in\mathbb{R}^{F'\times H/c_s\times W/c_s\times C}$.

L’obiettivo di addestramento è il {doc}`flow matching
</ModelliDiffusione/flow-matching>` nella forma detta rectified flow: il dato e
il rumore sono collegati da un segmento di retta, e la rete impara la velocità
con cui lo si percorre. La convenzione è quella del libro, con $t=0$ sul dato e
$t=1$ sul rumore. Qui $t$ indica il tempo della diffusione, mentre $i$ è
l’indice del fotogramma: sono due tempi diversi, e il primo scorre anche quando
il video è fermo. Resta da decidere quale $t$ estrarre a ogni passo
dell’addestramento e di quanto spostarlo quando la risoluzione cresce.

`````{tab} Elementare

Prendi un filmato pulito e una schermata di neve, come quella di un televisore
senza antenna. Il filmato si trasforma nella neve lungo una strada dritta, e a
metà strada è un miscuglio dei due in parti uguali. Addestrare la rete vuol dire
insegnarle una freccia, che in ogni punto della strada indica da che parte si va
verso la neve e con quale passo. Per ogni esempio si prendono un clip vero e una
neve estratta a caso e si sceglie un punto della strada; la rete, che legge
anche la descrizione del filmato, deve indovinare la freccia. La risposta giusta
è la stessa lungo tutta la strada, e si calcola facilmente: è la differenza fra
la neve e il filmato. Se un puntino del filmato vale 0,2 e la neve nello stesso
punto vale 0,9, la freccia dice «sali di 0,7», e lo dice sia all’inizio della
strada sia a metà, dove il puntino vale 0,55.

Per il video conta un dettaglio in più: la freccia riguarda il clip intero,
tutti i fotogrammi insieme, e il punto della strada è uno solo. La neve cade
quindi con la stessa intensità su ogni fotogramma del clip.

Non tutti i punti della strada hanno la stessa probabilità di essere scelti.
[Si scelgono più spesso quelli di mezzo]{.pt-matita}, dove filmato e neve sono
così mescolati che non si distingue bene né l’uno né l’altra, e indovinare la
freccia è più difficile.

Quando il modello genera un filmato, la strada si percorre al contrario. Si
parte dal fondo, dove c’è solo neve e del filmato non resta nessuna traccia, e
si cammina contro la freccia: a ogni passo la rete indica da che parte sta la
neve, e si fa un piccolo passo dalla parte opposta, fino ad arrivare a un
filmato. Per tornare indietro, quindi, non serve una seconda freccia: basta
quella che porta verso la neve, seguita al contrario.

Resta un’ultima questione, che riguarda le dimensioni del filmato. Una
fotografia di sedici pixel per lato, coperta di neve fitta, si riconosce a
malapena. La stessa scena a sessantaquattro pixel per lato contiene le stesse
informazioni, distribuite
su molti più punti: ogni porzione della scena è rappresentata da sedici volte
più punti vicini, come una frase ripetuta sedici volte in una stanza rumorosa.
Se si fa la media di quei sedici punti vicini, la scena resta, mentre la neve,
che cade a caso, in parte si cancella.

Si cancella però solo in parte, perché sedici granelli presi a caso non si
compensano tutti: nella media il loro disturbo si divide per la radice quadrata
di sedici, cioè per quattro e non per sedici. Questo basta perché la stessa neve
faccia meno danno. Per lasciare all’esercizio la difficoltà che aveva a sedici
pixel bisogna quindi addensare la neve, cioè spostare la strada verso la neve:
con il lato quadruplicato serve una neve quattro volte più intensa.

`````

`````{tab} Superiore

Sia $\mathbf{x}_0=\mathcal{E}(\text{clip})$ il latente, dove $\mathcal{E}$ è
l’encoder del VAE; sia
$\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ un rumore della
stessa forma, e sia $\mathbf{c}$ la codifica del testo, una matrice con un
vettore per ciascun token. Con un unico $t\in[0,1]$ per clip, uguale su tutti i
fotogrammi latenti, il flow matching è la regressione

$$
\mathbf{x}_t=(1-t)\,\mathbf{x}_0+t\,\boldsymbol{\epsilon},
\qquad
\mathcal{L}(\theta)=\mathbb{E}\Big[\big\lVert
\mathbf{v}_\theta(\mathbf{x}_t,t,\mathbf{c})
-(\boldsymbol{\epsilon}-\mathbf{x}_0)
\big\rVert_2^2\Big],
$$

dove $\mathbf{v}_\theta$ è il Transformer e il valore atteso è calcolato
rispetto a clip, rumore e $t$. Il tempo si estrae come $t=1/(1+e^{-u})$ con
$u\sim\mathcal{N}(0,1)$, cioè dalla distribuzione logit-normale usata da
Movie Gen, che concentra l’addestramento sugli istanti intermedi
{cite}`polyak2024movie`. Un livello di
rumore unico per tutto il clip è coerente con l’attenzione 3D piena, che
mescola fra loro tutti i token. Assegnare a ogni fotogramma un proprio $t$
cambierebbe l’obiettivo, ed è ciò che fa Diffusion Forcing, descritto nella
{doc}`sezione sul tempo reale </GenerazioneVideo/generare-mentre-scorre>`. In
generazione si procede nel verso opposto, da $t=1$ a $t=0$: si parte da
$\boldsymbol{\epsilon}$ e si segue all’indietro la velocità appresa, nel caso
più semplice con il passo di Eulero

$$
\mathbf{x}_{t-\Delta t}=\mathbf{x}_t-\Delta t\,
\mathbf{v}_\theta(\mathbf{x}_t,t,\mathbf{c}),
$$

dove $\Delta t$ è la lunghezza del passo.

Wan, HunyuanVideo e Movie Gen scrivono lo stesso obiettivo nel verso opposto,
con la notazione $x_t=t\,x_1+(1-t)\,x_0$, in cui $x_1$ è il dato, $x_0$ il
rumore e la velocità è $x_1-x_0$
{cite}`wan2025wan,kong2024hunyuanvideo,polyak2024movie`. Ponendo
$t_{\text{libro}}=1-t_{\text{report}}$ e cambiando il segno del bersaglio si
ottiene la stessa regressione. Movie Gen, in più, lascia anche sul dato un
residuo di rumore $\sigma_{\min}=10^{-5}$, e nella convenzione del libro
l’interpolazione e il bersaglio diventano

$$
\mathbf{x}_t=(1-t)\,\mathbf{x}_0+\big(\sigma_{\min}+(1-\sigma_{\min})\,t\big)\,
\boldsymbol{\epsilon},
\qquad
\text{bersaglio }(1-\sigma_{\min})\,\boldsymbol{\epsilon}-\mathbf{x}_0,
$$

e, poiché la logit-normale a media zero è simmetrica, il cambio di verso non ne
modifica la distribuzione.

Movie Gen motiva la scelta del flow matching con il rapporto segnale-rumore
terminale nullo, che i programmi di rumore standard della diffusione non
garantiscono, e con la maggiore robustezza alla scelta del programma di rumore.
Il rapporto nullo conta perché in generazione si parte da rumore puro: un
programma che a $t=1$ conserva un residuo di segnale mostra al modello, durante
l’addestramento, un ingresso che nell’uso non si presenta. CogVideoX arriva alla
stessa condizione per un’altra strada: resta un modello di diffusione e usa la
{doc}`v-prediction e un programma a SNR terminale nullo
</ModelliDiffusione/pochi-passi>` {cite}`yang2025cogvideox`. La $\mathbf{v}$
che dà il nome a quella tecnica non è la velocità lungo una retta, come nel
flow matching, ma una combinazione di rumore e dato definita sul processo di
diffusione; Imagen Video la sceglie perché nel video evita lo spostamento dei
colori nel tempo {cite}`ho2022imagen`.

CogVideoX cura anche il modo in cui estrae il passo di diffusione. I suoi passi
sono discreti, da 1 a $T$. Invece di far estrarre i passi in modo uniforme a
ogni processo del calcolo distribuito, CogVideoX divide l’intervallo in tanti
sottointervalli quanti sono i processi, e ciascun processo estrae dal proprio.
In questo modo i passi di un batch coprono l’intervallo in modo più uniforme, e
la perdita oscilla meno {cite}`yang2025cogvideox`.

Stable Video Diffusion non usa il flow matching. Quando passa a una risoluzione
maggiore, sposta verso valori più alti la distribuzione dei livelli di rumore
usati in addestramento, e trova che questo spostamento è essenziale per
l’affinamento ad alta risoluzione {cite}`blattmann2023stable`. Nel flow
matching lo spostamento ha la forma che Esser e colleghi propongono per Stable
Diffusion 3 {cite}`esser2024scaling`:

$$
\tau_s(t)=\frac{s\,t}{1+(s-1)\,t},
\qquad
\frac{\tau_s}{1-\tau_s}=s\,\frac{t}{1-t},
$$

che lascia fermi gli estremi e, per $s>1$, porta ogni $t$ verso 1. Poiché
$t/(1-t)$ è il rapporto fra l’ampiezza del rumore e quella del segnale, il
fattore $s$ moltiplica questo rapporto e divide quindi l’SNR per $s^2$. Gli
autori giustificano lo spostamento con la ridondanza: [a risoluzione alta lo
stesso segnale è ripetuto su più punti vicini, e il rumore che lo copre si
cancella in parte]{.pt-matita}. Per un’immagine costante, la media dei pixel
stima il valore con un errore la cui deviazione standard è $t/(1-t)$ diviso per
la radice del numero di pixel; imponendo che l’errore sia lo stesso a due
risoluzioni si ottiene per $s$ il rapporto fra i lati. Gli stessi autori
avvertono però che un’immagine costante non è realistica, e scelgono il valore
con uno studio di preferenze umane: $s=3$ per le immagini a 1024×1024.

HunyuanVideo usa la stessa $\tau_s$, ma in inferenza e per un’altra ragione
{cite}`kong2024hunyuanvideo`. In inferenza i primi passi, quelli più rumorosi,
decidono la maggior parte dei cambiamenti, e con $s>1$ lo spostamento dedica
loro più passi. Gli autori fissano $s$ empiricamente, e osservano che deve
crescere quando i passi diminuiscono: vale $s=7$ con 50 passi e $s=17$ sotto i
venti.
Nella parte dedicata all’inferenza il suo report pone il rumore a $t=1$, come
il libro e al contrario della propria formula d’addestramento, per cui la
formula si legge senza conversioni.

`````

Il meccanismo della ridondanza si può verificare con un esperimento numerico.
Ci chiediamo quanto rumore serva, a risoluzioni diverse, perché ricostruire la
stessa scena sia ugualmente difficile. La scena è un campo liscio, cioè
un’immagine che cambia lentamente da un punto all’altro (una somma di pochi
coseni), con varianza 1 e lato $m$ di 16, 32, 64 e 128 pixel. Al posto della
rete si usa lo stimatore più semplice, che non impara niente: divide l’immagine
in una griglia di $8\times8$ quadrati, che qualunque sia il lato coprono la
stessa porzione di scena, e in ciascun quadrato sostituisce i pixel con la loro
media. La stima si confronta con la scena attraverso l’errore quadratico medio.

Resta da esprimere il tempo della diffusione come un’intensità di rumore. Il
dato rumoroso è $\mathbf{x}_t=(1-t)\,\mathbf{x}_0+t\,\boldsymbol{\epsilon}$, e
dividerlo per $1-t$ non cambia l’informazione che contiene: si ottiene
$\mathbf{x}_0+\frac{t}{1-t}\,\boldsymbol{\epsilon}$. Rispetto a un segnale di
varianza 1, quindi, il rumore ha deviazione standard $\sigma=t/(1-t)$, e
$t=0{,}5$ corrisponde a $\sigma=1$.

```python
import numpy as np

rng = np.random.default_rng(3)
freq = np.arange(4)                  # coseni a bassa frequenza: segnale liscio

def campo(m, n):
    """n immagini m x m, somma di coseni a bassa frequenza, varianza 1."""
    u = (np.arange(m) + 0.5) / m
    c = np.cos(np.pi * np.outer(freq, u))
    a = rng.normal(size=(n, 4, 4))
    x = np.einsum("nij,iy,jx->nyx", a, c, c)
    return x / x.std()

def errore(x, z, sigma):
    """Errore quadratico dello stimatore a blocchi 8 x 8."""
    n, m, _ = x.shape
    b = m // 8
    media = (x + sigma * z).reshape(n, 8, b, 8, b).mean(axis=(2, 4))
    stima = np.repeat(np.repeat(media, b, axis=1), b, axis=2)
    return float(np.mean((stima - x) ** 2))

dati = {}
for m in (16, 32, 64, 128):
    x = campo(m, 24)
    dati[m] = (x, rng.normal(size=x.shape))

print("lato   errore a sigma = 1")
for m, (x, z) in dati.items():
    print(f"{m:4d}   {errore(x, z, 1.0):.4f}")

bersaglio = errore(*dati[16], 1.0)
print("\nlato   sigma che pareggia   t = 0.5 spostato a")
for m in (32, 64, 128):
    lo, hi = 0.5, 20.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if errore(*dati[m], mid) < bersaglio:
            lo = mid
        else:
            hi = mid
    print(f"{m:4d}   {lo:12.2f}   {lo / (1 + lo):18.3f}")
```

```text
lato   errore a sigma = 1
  16   0.3048
  32   0.1266
  64   0.0789
 128   0.0726

lato   sigma che pareggia   t = 0.5 spostato a
  32           1.96                0.662
  64           4.00                0.800
 128           7.70                0.885
```

A parità di rumore, l’errore scende da 0,30 a 0,07 al crescere della
risoluzione. Per riportarlo al valore che ha con il lato 16, il rumore deve
crescere quasi quanto il lato: la deviazione che pareggia l’errore vale 1,96
con il lato 32, 4,00 con il 64 e 7,70 con il 128, contro rapporti fra i lati di
2, 4 e 8. Lo spostamento $\tau_s$ dei tempi fa proprio questo: moltiplica per
un fattore $s$ il rapporto $t/(1-t)$, cioè la deviazione del rumore. Se $s$ è
uguale al fattore che pareggia l’errore, il punto $t=0{,}5$ si sposta in
$\tau_s(0{,}5)=s/(1+s)$, che con il lato 64 vale 0,800, cioè $\tau_4(0{,}5)$.
In questo campo liscio, dunque, $s$ è circa il rapporto fra i lati. Il segnale,
però, è costruito apposta: l’esperimento mostra il meccanismo della
ridondanza, mentre nei modelli veri i valori di $s$ si scelgono provando.

## Che cosa si dà da vedere al modello: dati, didascalie, tappe

I filtri e le didascalie stabiliscono quale movimento il modello vedrà durante
l’addestramento, mentre l’ordine in cui si presentano i dati determina quanto
costa addestrarlo: un clip lungo e nitido costa molto più di un fotogramma
isolato.

`````{tab} Elementare

Una cineteca ha ricevuto un’enorme quantità di pellicole, e un apprendista
animatore deve imparare il movimento guardandole. Prima di mettergliele davanti
servono tre lavori.

Il primo lavoro è il taglio. Una pellicola intera è un montaggio di molte scene
unite l’una all’altra, mentre l’apprendista deve vederle una alla volta: si
cercano allora i punti di stacco e lì si taglia, e da un solo rotolo escono
molte scene.

Il secondo lavoro è la descrizione. Le didascalie che accompagnano i filmati
veri sono scarne, per cui ogni scena riceve da un narratore automatico un
racconto lungo e dettagliato: chi c’è, dove si trova, come si muove la camera.
Più tardi, quando l’apprendista ormai formato riceve una richiesta, un secondo
narratore la riscrive nello stesso stile, perché lui ha sempre studiato su
racconti lunghi.

Il terzo lavoro è la selezione. Si scartano le scene in cui non si muove
niente, come quelle di una telecamera puntata su un muro, e poi quelle coperte
di scritte, quelle brutte e quelle in cui la descrizione non corrisponde a ciò
che si vede. Quanto essere severi non si decide a occhio. Per ogni criterio si
provano tre severità, cioè si scarta l’ottavo peggiore, il quarto peggiore o la
metà peggiore, e con ciascuna severità si forma un apprendista diverso. Alla
fine [si chiede a delle persone quale dei tre disegna meglio]{.pt-matita}, e la
sua severità è quella giusta.

Resta da stabilire l’ordine delle lezioni. Si comincia dalle fotografie, che
costano poco; si passa poi a clip brevi e piccoli, e quindi a clip lunghi e
nitidi; alla fine viene un ritocco su un gruppo più piccolo di filmati, scelti
fra i migliori. Le tappe esistono perché una scena grande e lunga costa molto,
e finché l’apprendista non sa ancora disegnare quel costo sarebbe sprecato.

Una fotografia è un filmato di un solo fotogramma, quindi rientra nello stesso
esercizio, e anche nelle tappe dedicate ai filmati si lascia qualche
fotografia, in proporzioni diverse da una tappa all’altra. Le fotografie
aiutano, perché i filmati belli sono pochi e chi studia soltanto filmati
finisce per dimenticare come si disegna. Non devono però essere troppe, perché
una fotografia non mostra alcun movimento.

`````

`````{tab} Superiore

**Segmentazione.** Stable Video Diffusion rileva i tagli di montaggio a tre
diverse frequenze di fotogrammi, e in questo modo dalla stessa raccolta ottiene
circa quattro volte più clip. Ogni clip contiene così una sola scena, che è
l’unità su cui ha senso definire la distribuzione {cite}`blattmann2023stable`.

**Didascalie.** Stable Video Diffusion produce per ogni clip tre didascalie
sintetiche: una con CoCa sul fotogramma centrale, una con V-BLIP sull’intero
clip e un riassunto scritto da un modello di linguaggio. CogVideoX descrive
ogni fotogramma con CogVLM e riassume le descrizioni con GPT-4; addestra poi un
Llama 2 su questi riassunti e infine un modello end-to-end, CogVLM2-Caption
{cite}`yang2025cogvideox`. HunyuanVideo scrive la didascalia come un JSON
strutturato (descrizione breve, descrizione densa, sfondo, stile, inquadratura,
luce, atmosfera) {cite}`kong2024hunyuanvideo`. Il meccanismo comune è il
**recaptioning**, cioè la riscrittura delle didascalie: poiché i testi che
accompagnano i dati veri sono poveri, il modello si addestra su descrizioni
dense prodotte da un modello visione-linguaggio, e in inferenza un modello di
linguaggio riscrive il prompt dell’utente nello stesso stile (Movie Gen §3.4.1
{cite}`polyak2024movie`, HunyuanVideo §4.6).

**Filtri.** In Stable Video Diffusion ogni clip riceve una serie di
annotazioni: il flusso ottico, che serve a eliminare le scene statiche; l’OCR,
che serve a eliminare i clip pieni di testo; un punteggio estetico e la
similarità fra testo e immagine, calcolati entrambi con CLIP. Le soglie si
tarano su un sottoinsieme casuale di 9,8
milioni di clip, un’annotazione alla volta: si elimina il 12,5, il 25 o il 50%
peggiore, si addestra un modello su ciò che resta e si confrontano i modelli
con preferenze umane a coppie. Le preferenze sono riassunte in un punteggio
Elo, lo stesso degli scacchi: a ogni confronto il vincitore guadagna punti in
proporzione a quanto era sfavorito, e un punteggio più alto è migliore. In
questo modo, dall’insieme completo LVD, con 577 milioni di clip e 212 anni di
contenuto, si arriva a LVD-F, con 152 milioni.

**Immagini e video insieme.** Video Diffusion Models accoda a ogni video alcune
immagini indipendenti, prese da altri video dello stesso insieme, e maschera
l’attenzione temporale in modo che le immagini non si mescolino né con i
fotogrammi del video né fra loro: per le immagini la matrice d’attenzione
temporale si riduce all’identità, e ciascuna guarda solo sé stessa. Gli autori
interpretano l’effetto come una riduzione della varianza del gradiente,
ottenuta accettando un lieve bias nell’obiettivo video, e quindi come un modo
di far entrare più esempi indipendenti in un batch. Nei loro esperimenti
provano 0, 4 e 8 immagini per video {cite}`ho2022video`.

Nei modelli con il {doc}`VAE 3D
causale </GenerazioneVideo/comprimere-il-tempo>` il primo fotogramma è
codificato da solo, e questo permette di trattare un’immagine come un clip di
un fotogramma. CogVideoX mette anche nello stesso batch video di durate e
risoluzioni diverse. Il motivo è che addestrare il modello su immagini (un
fotogramma) e video di durata fissa fa nascere due modi di generazione
separati, uno per ciascuno dei due numeri di token {cite}`yang2025cogvideox`.

**Tappe.** Stable Video Diffusion procede per stadi: prima le immagini (stadio
I), poi i video (stadio II), infine un affinamento su un piccolo insieme di
video di alta qualità e di risoluzione più alta (stadio III). Wan parte dalle
immagini a 256 px e passa poi a tre stadi congiunti di immagini e video, sempre
con clip di 5 s: prima video a 192 px e 16 fps con immagini a 256 px, poi tutto
a 480 px, infine a 720 px {cite}`wan2025wan`. HunyuanVideo parte da 256 px,
passa a una miscela di 256 e 512 e poi a tre stadi di video (bassa risoluzione
e clip brevi, bassa risoluzione e clip lunghi, alta risoluzione e clip lunghi).
A ogni stadio mescola ai video delle immagini, in proporzioni variabili, sia
perché i video di qualità scarseggiano sia per prevenire l’oblio catastrofico,
cioè la perdita di ciò che il modello sapeva delle immagini
{cite}`kong2024hunyuanvideo`.

`````

Il costo di ogni tappa dipende dalla lunghezza della sequenza, cioè dal numero
di token, le porzioni del latente che il Transformer riceve una per una.
Contiamo i token di un clip di 81 fotogrammi con le formule di Wan
($F'=1+(F-1)/c_t$ fotogrammi latenti, $c_t=4$, $c_s=8$, patch
$1\times2\times2$), a due risoluzioni della stessa famiglia: 1280×720 e
832×480, il formato 480p con cui gira Wan 1.3B {cite}`huang2025self`.

```python
F, c_t, c_s = 81, 4, 8                # fotogrammi, compressione del VAE
patch_h = patch_w = 2                 # patch 1 x 2 x 2

def token(H, W):
    fl = 1 + (F - 1) // c_t           # fotogrammi latenti
    return fl * (H // c_s // patch_h) * (W // c_s // patch_w)

piccolo, grande = token(480, 832), token(720, 1280)
print("token a 832x480  :", piccolo)
print("token a 1280x720 :", grande)
print(f"costo lineare    : x{grande / piccolo:.2f}")
print(f"costo quadratico : x{(grande / piccolo) ** 2:.2f}")

tenuti, iniziali = 152, 577           # milioni di clip: LVD-F e LVD (Stable Video Diffusion)
print(f"\nclip tenuti dai filtri: {tenuti / iniziali:.3f}")
print(f"clip scartati         : {1 - tenuti / iniziali:.3f}")
```

```text
token a 832x480  : 32760
token a 1280x720 : 75600
costo lineare    : x2.31
costo quadratico : x5.33

clip tenuti dai filtri: 0.263
clip scartati         : 0.737
```

Il passaggio da 832×480 a 1280×720 moltiplica i token per 2,31, e per lo
stesso fattore il costo delle parti lineari dello strato; il costo
dell’attenzione, che è quadratico nella lunghezza della sequenza, si moltiplica
per 5,33, il quadrato del fattore precedente. Svolgere le prime tappe a
bassa risoluzione permette quindi di affrontare la parte più costosa solo
quando il modello genera già bene immagini e clip brevi. La {doc}`sezione
sull’attenzione nello spazio e nel tempo </GenerazioneVideo/spazio-e-tempo>`
misura quanto pesi l’attenzione rispetto al resto dello strato. Quanto alla
cura dei dati, i filtri di Stable Video Diffusion conservano una frazione pari
a 0,263 dei clip e ne scartano 0,737, cioè quasi tre su quattro.

## Da un’immagine a un video

Nella generazione da immagine a video la condizione è il primo fotogramma: il
modello riceve una fotografia e genera un clip che comincia da quella. Stable
Video Diffusion addestra due versioni di questo modello, a 14 e a 25
fotogrammi {cite}`blattmann2023stable`. Rispetto alla generazione da testo
cambiano il modo in cui la condizione entra nella rete, la {doc}`guida senza
classificatore </ModelliDiffusione/guida>` e il livello di rumore usato
nell’addestramento.

`````{tab} Elementare

Questa volta la rete non riceve una descrizione ma una fotografia, e il filmato
deve cominciare proprio da quella. La fotografia le arriva in due modi. Il
primo prende il posto della descrizione scritta: è un riassunto della
fotografia, una lista di numeri che dice che cosa contiene, preparata da
un’altra rete che ha imparato ad associare le immagini alle parole. Il secondo
è la fotografia stessa, appena velata di neve, che viene messa accanto a ogni
fotogramma, come un’immagine di riferimento da tenere sott’occhio mentre si
disegna.

Poi c’è la guida. Si interroga la rete due volte, una con la fotografia e una
senza; si parte dalla freccia ottenuta senza fotografia e le si aggiunge la
differenza fra le due frecce, moltiplicata per un numero, detto peso della
guida. Qui il peso va scelto con attenzione: se è troppo piccolo, il filmato si
allontana dalla fotografia; se è troppo grande, i colori diventano troppo
carichi, come in una foto con la saturazione al massimo. La soluzione, trovata
provando, è farlo crescere lungo il filmato: piccolo sul primo fotogramma e
grande sull’ultimo.

Resta da decidere quali punti della strada fra filmato e neve si scelgono più
spesso. Con la fotografia sempre accanto, la rete riceve un aiuto molto forte,
e proprio per questo chi la addestra sposta di nuovo la strada verso la neve:
come per i filmati grandi, ma per un’altra ragione.

`````

`````{tab} Superiore

Stable Video Diffusion introduce l’immagine per due vie. La prima è il suo
embedding CLIP, cioè il vettore che le assegna l’encoder visivo di un
{doc}`modello che allinea immagini e testi
</VisioneLinguaggio/allineare-due-spazi>`; questo vettore prende il posto
della codifica del testo ricevuta dal modello di base. La seconda è l’immagine
stessa: perturbata con un rumore gaussiano di intensità $\sigma$, estratta con
$\log\sigma\sim\mathcal{N}(-3,\,0{,}5^2)$, e codificata con l’encoder di Stable
Diffusion 2.1, si concatena lungo i canali all’ingresso della U-Net, copiata su
tutti i fotogrammi e senza maschere {cite}`blattmann2023stable`. Chiamiamo
$\mathbf{c}_{\text{img}}$ questa condizione, per distinguerla dalla codifica
del testo $\mathbf{c}$. Scritta per la velocità $\mathbf{v}_\theta$, la guida
senza classificatore diventa

$$
\tilde{\mathbf{v}}^{i}=\mathbf{v}_\theta^{i}(\mathbf{x}_t,t,\varnothing)+
w_i\big(\mathbf{v}_\theta^{i}(\mathbf{x}_t,t,\mathbf{c}_{\text{img}})-
\mathbf{v}_\theta^{i}(\mathbf{x}_t,t,\varnothing)\big),
$$

dove l’apice $i$ seleziona, nella velocità predetta per tutto il clip, la parte
che riguarda il fotogramma latente $\mathbf{x}^{i}$ (si tratta quindi di una
velocità, non di un fotogramma), $\varnothing$ indica che la condizione è stata
tolta e $w_i$ è il peso della guida su quel fotogramma. Gli autori osservano
che con un peso unico una guida troppo debole produce un video incoerente con
l’immagine di partenza, mentre una guida troppo forte satura i colori; far
crescere il peso linearmente lungo i fotogrammi, dal più piccolo al più
grande, si è rivelato utile. Nell’affinamento da immagine a video, infine, lo
stesso lavoro sposta di nuovo verso valori più alti la distribuzione del rumore
d’addestramento, e questa volta non per la risoluzione: lo fa perché, scrivono
gli autori, il segnale di condizionamento è molto forte.

`````

## Misurare un video: FVD, VBench e il video fermo

Un generatore si giudica con dei numeri, e per il video due fra le misure più
diffuse sono la *Fréchet Video Distance* (FVD) e le dimensioni di VBench. La
FVD riassume ogni clip in un vettore di numeri e misura quanto l’insieme dei
clip generati sia lontano da quello dei clip veri, come fa il {doc}`FID
</GAN/come-funziona>` per le immagini; ogni dimensione di VBench assegna invece
un punteggio a una singola proprietà dei video generati. Nessuna di queste
misure è sbagliata, ma ciascuna può essere soddisfatta senza che il generatore
faccia ciò che la misura dovrebbe verificare. Il caso più semplice è il video
che non si muove: il suo sfarfallio è nullo, come si è visto con la misura $D$
dell’{doc}`apertura del capitolo </GenerazioneVideo/overview>`.

Un esperimento in una dimensione mette a confronto due di queste misure. La
scena è una striscia di 160 pixel, e il video mostra una macchia che si sposta
di $v$ pixel a ogni fotogramma, per 16 fotogrammi, con un po’ di rumore del
sensore.

La prima misura è la **coerenza**, cioè la similarità coseno media fra
fotogrammi vicini: se si leggono due fotogrammi come vettori di pixel, la loro
similarità vale 1 quando sono proporzionali e scende quando differiscono. È una
versione semplificata della consistenza del soggetto di VBench, che non la
calcola sui pixel ma sulle feature di {doc}`DINO
</VisioneArtificiale/senza-etichette>`, una rete auto-supervisionata che
riassume ogni fotogramma in un vettore. La coerenza si massimizza.

La seconda misura è il **grado di dinamica**, cioè la quota di video in cui la
macchia si sposta di più di mezzo pixel a fotogramma. Nell’esperimento questo
spostamento prende il posto del {doc}`flusso ottico
</VisioneArtificiale/geometria-e-profondita>` che VBench stima fra fotogrammi
vicini. Anche il grado di dinamica si massimizza.

```python
import numpy as np

rng = np.random.default_rng(11)
F, n = 16, 160                        # fotogrammi, pixel della scena 1D
x = np.arange(n)

def video(v, rumore=0.02):
    """Una macchia che si sposta di v pixel a fotogramma, con rumore del sensore."""
    c0 = rng.uniform(10, n - 10 - v * F)
    centri = c0 + v * np.arange(F)
    f = np.exp(-0.5 * ((x[None, :] - centri[:, None]) / 3.0) ** 2)
    return f + rumore * rng.normal(size=f.shape), centri

def coerenza(f):
    """Similarita' coseno media fra fotogrammi vicini (sui pixel, non su DINO)."""
    a, b = f[:-1], f[1:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return cos.mean()

def dinamico(centri, soglia=0.5):
    """Dinamico: la macchia si sposta in media piu' di 'soglia' pixel a fotogramma."""
    return np.abs(np.diff(centri)).mean() > soglia

print("velocita'  coerenza  dinamica")
for v in (0.0, 1.0, 2.0, 3.0):
    prove = [video(v) for _ in range(200)]
    c = np.mean([coerenza(f) for f, _ in prove])
    d = np.mean([dinamico(ce) for _, ce in prove])
    print(f"{v:8.1f}  {c:8.3f}  {d:8.2f}")

# fotogrammi indipendenti: ognuno e' una scena plausibile, fra loro nessun legame
indip = [np.stack([video(0.0)[0][0] for _ in range(F)]) for _ in range(200)]
print(f"\nfotogrammi indipendenti: coerenza {np.mean([coerenza(f) for f in indip]):.3f}")
```

```text
velocita'  coerenza  dinamica
     0.0     0.988      0.00
     1.0     0.961      1.00
     2.0     0.884      1.00
     3.0     0.770      1.00

fotogrammi indipendenti: coerenza 0.070
```

Il video fermo ha la coerenza più alta (0,988) e una dinamica pari a zero. La
coerenza cala man mano che la macchia si muove più velocemente, fino a 0,770
con tre pixel a fotogramma; con i fotogrammi indipendenti, ciascuno plausibile
ma nessuno legato al vicino, scende a 0,070. Ottimizzare la sola coerenza porta
quindi alla scena immobile, e dei due numeri solo il grado di dinamica se ne
accorge.

Resta da vedere come si comporta una distanza fra insiemi di clip. Un secondo
esperimento costruisce due insiemi indipendenti di clip con una macchia in moto
e li confronta fra loro (vero contro vero); poi confronta il primo insieme con
il secondo dopo aver rimescolato in ordine casuale i fotogrammi di ogni clip.
Le feature vengono da due estrattori: il primo vede solo il contenuto (la media
dei fotogrammi), il secondo aggiunge il moto (la differenza media assoluta fra
fotogrammi vicini). La distanza è quella di Fréchet, e più è bassa, meglio è.
L’esperimento si ripete su cinque estrazioni: poiché gli insiemi sono finiti,
anche fra due insiemi veri la distanza non è zero, e cambia da un campione
all’altro.

```python
import numpy as np

rng = np.random.default_rng(5)
F, n = 16, 160
x = np.arange(n)

def clip():
    """Macchia in moto, da 1 a 3 pixel a fotogramma, in un verso o nell'altro."""
    v = rng.uniform(1, 3) * rng.choice([-1, 1])
    c0 = rng.uniform(10, n - 10 - abs(v) * F) + (abs(v) * F if v < 0 else 0)
    centri = c0 + v * np.arange(F)
    f = np.exp(-0.5 * ((x[None, :] - centri[:, None]) / 3.0) ** 2)
    return f + 0.02 * rng.normal(size=f.shape)

def mescola(f):
    """Stessi fotogrammi, ordine temporale casuale."""
    return f[rng.permutation(F)]

def solo_contenuto(f):
    """Che cosa c'e' nel clip, senza l'ordine: media dei fotogrammi, in 8 fasce."""
    return f.mean(0).reshape(8, -1).mean(1)

def con_moto(f):
    """Contenuto, piu' la differenza media assoluta fra fotogrammi vicini."""
    d = np.abs(np.diff(f, axis=0)).mean(0).reshape(8, -1).mean(1)
    return np.concatenate([solo_contenuto(f), d])

def frechet(a, b):
    """Distanza di Frechet fra due gaussiane stimate sui due insiemi di feature."""
    ma, mb = a.mean(0), b.mean(0)
    sa, sb = np.cov(a.T), np.cov(b.T)
    autov = np.linalg.eigvals(sa @ sb).real.clip(min=0)
    return float(((ma - mb) ** 2).sum() + np.trace(sa) + np.trace(sb)
                 - 2 * np.sqrt(autov).sum())

print("        solo contenuto         contenuto+moto")
print("prova  vero/vero  mescolato   vero/vero  mescolato  rapporto")
for prova in range(1, 6):             # cinque estrazioni indipendenti
    vere1 = [clip() for _ in range(600)]
    vere2 = [clip() for _ in range(600)]
    mescolati = [mescola(f) for f in vere2]
    d = []
    for feat in (solo_contenuto, con_moto):
        A = np.array([feat(f) for f in vere1])
        B = np.array([feat(f) for f in vere2])
        C = np.array([feat(f) for f in mescolati])
        d += [frechet(A, B), frechet(A, C)]
    print(f"{prova:5d}  {d[0]:9.5f}  {d[1]:9.5f}   {d[2]:9.5f}  {d[3]:9.5f}"
          f"  {d[3] / d[2]:8.0f}")
```

```text
        solo contenuto         contenuto+moto
prova  vero/vero  mescolato   vero/vero  mescolato  rapporto
    1    0.00033    0.00033     0.00038    0.06455       168
    2    0.00054    0.00054     0.00064    0.06397       101
    3    0.00031    0.00031     0.00038    0.06693       175
    4    0.00030    0.00030     0.00039    0.06380       165
    5    0.00056    0.00056     0.00064    0.06431       101
```

La media dei fotogrammi non dipende dal loro ordine, per cui l’estrattore che
vede solo il contenuto non distingue l’insieme rimescolato dal secondo insieme
vero: in ogni prova le due distanze sono uguali, e il disordine temporale resta
del tutto invisibile. Questo primo estrattore, però, è un caso estremo,
costruito apposta.

Con l’estrattore che vede anche il moto, la distanza dall’insieme rimescolato
sta fra 0,06380 e 0,06693 in tutte e cinque le prove, mentre quella fra due
insiemi veri va da 0,00038 a 0,00064. Il rapporto fra le due distanze cambia
quindi molto da un’estrazione all’altra, da 101 a 175, perché il denominatore
è determinato dal rumore di campionamento; stabile è soltanto l’ordine di
grandezza, il centinaio.

`````{tab} Elementare

Una giuria deve giudicare dei quaderni da sfogliare, quelli in cui il disegno
si muove se fai scorrere le pagine col pollice. Il primo criterio è quanto si
somigliano le pagine vicine: un quaderno con lo stesso disegno su ogni pagina
prende il voto più alto, e più il disegno si muove, meno le pagine vicine si
somigliano e più il voto cala. [Chi punta soltanto sulla somiglianza fra le
pagine finisce per non muovere più il disegno]{.pt-matita}, e per questo serve
un secondo criterio, che misura quanto si muove davvero il disegno: qui il
quaderno fermo prende zero.
In entrambi i casi un voto più alto vuol dire un quaderno migliore.

Un terzo criterio, lo sfarfallio, va nel verso opposto: guarda quanto cambia
una scena che dovrebbe restare ferma, e meno cambia, meglio è (nelle tabelle lo
si rovescia, in modo che anche il suo voto salga quando il quaderno è
migliore).

C’è poi un altro modo di giudicare, che non guarda un quaderno alla volta ma
due scaffali interi: uno di quaderni veri e uno di quaderni disegnati dalla
macchina. Il giudice è una rete addestrata per un altro compito, riconoscere
azioni; per le immagini il FID usa una rete simile, addestrata a riconoscere
oggetti. Alla
rete non si chiede il nome dell’azione: si leggono i numeri con cui, al suo
interno, riassume ogni quaderno. I quaderni di ciascuno scaffale diventano così
una nuvola di punti, come le città su una cartina, ma con molte coordinate
invece di due. Il voto è la distanza fra le due nuvole, e più è bassa, meglio
è.

Il punto debole di questo metodo è il giudice. Se ha imparato soprattutto che
cosa si vede e poco in quale ordine, uno scaffale di quaderni con le pagine
rimescolate gli sembra quasi uguale a uno scaffale di quaderni veri, perché il
contenuto è lo stesso, e la distanza fra le due nuvole resta piccola. Un
giudice che guarda anche come cambia il disegno da una pagina all’altra li
distingue subito.

Il giudice ha anche un limite di vista, perché sfoglia sedici pagine alla
volta. Se il personaggio cambia faccia a poco a poco, fra la pagina dieci e la
pagina cento, ogni gruppo di sedici pagine sembra in ordine, e nessuno contiene
insieme la faccia di prima e quella di dopo.

`````

`````{tab} Superiore

**FVD.** È la distanza di Fréchet fra due gaussiane stimate sulle feature di
una rete convoluzionale 3D, la I3D (*Inflated 3D ConvNet*), addestrata a
riconoscere azioni su Kinetics-400 o -600; le feature si prendono dai logit o
dall’ultimo strato di pooling {cite}`unterthiner2018towards`:

$$
\mathrm{FVD}=\lVert\boldsymbol{\mu}_R-\boldsymbol{\mu}_G\rVert_2^2+
\operatorname{Tr}\!\Big(\boldsymbol{\Sigma}_R+\boldsymbol{\Sigma}_G-
2\big(\boldsymbol{\Sigma}_R\boldsymbol{\Sigma}_G\big)^{1/2}\Big),
$$

dove $R$ indica i clip veri e $G$ quelli generati. È il FID descritto nella
{doc}`sezione su come si misura una GAN </GAN/come-funziona>`
{cite}`heusel2017gans`, calcolato con un estrattore video, e si minimizza. Gli
autori conducono uno studio su larga scala con valutatori umani, in cui la FVD
concorda bene con il giudizio qualitativo, e ammettono che una gaussiana
multivariata è raramente una buona rappresentazione dei dati.

Make-A-Video osserva che il modello di valutazione della FVD si aspetta clip di
16 fotogrammi, troppo corti per l’uso pratico: nelle parole degli autori durano
mezzo secondo, e se ne ricava una frequenza di 32 fotogrammi al secondo
{cite}`singer2023makeavideo`. Se un video più lungo si taglia in clip di 16
fotogrammi consecutivi, un’incoerenza fra istanti più distanti di così, come la
deriva lenta dell’aspetto di un soggetto, non cade dentro nessuno dei clip che
l’estrattore esamina.

**Il contenuto.** Ge e colleghi mostrano che una distorsione spaziale media,
senza alcuna corruzione temporale, dà una FVD di 317,10, mentre una distorsione
spaziale minore accompagnata da una forte incoerenza temporale ne dà 310,52,
cioè un valore migliore. Inoltre, se si scelgono campioni senza movimento, la
FVD si abbassa molto senza che la qualità temporale migliori. La causa è il
classificatore supervisionato che estrae le feature, addestrato su dati
dominati dal contenuto; con feature auto-supervisionate questo bias verso il
contenuto si riduce {cite}`ge2024content`. Si tratta, in forma attenuata, dello
stesso meccanismo dell’estrattore che vede solo il contenuto nell’esperimento
sulla distanza di Fréchet.

**VBench.** Comprende 16 dimensioni organizzate in modo gerarchico e validate
con annotazioni umane; in ciascuna, un punteggio più alto è migliore
{cite}`huang2024vbench`. La consistenza del soggetto si calcola sulle feature
DINO: per ogni fotogramma dal secondo in poi si fa la media fra la sua
similarità con il primo fotogramma e quella con il precedente, e il risultato
si media su tutti questi fotogrammi. Lo sfarfallio parte dalla differenza media
assoluta fra fotogrammi, la $D$ dell’apertura del capitolo, che si calcola su
video di scene statiche e va minimizzata; VBench la riporta come $(255-D)/255$,
con i pixel fra 0 e 255, in modo che anche questa dimensione si massimizzi.

Il grado di dinamica usa il flusso ottico stimato da RAFT: per ogni video, la
media del 5% dei flussi più grandi decide se il video è statico, e il punteggio
è la quota di video non statici. Gli autori dichiarano un compromesso fra le
dimensioni di coerenza temporale e il grado di dinamica, perché una scena quasi
statica può «barare» ottenendo un’alta coerenza. Nel supplemento notano anche
che i modelli che generano video statici hanno un vantaggio ingiusto sulle
altre dimensioni temporali. [Un generatore può dunque soddisfare una metrica
senza avere la qualità che la metrica dovrebbe misurare]{.pt-matita}, e il
grado di dinamica esiste proprio per accorgersene.

`````

Nessuna di queste misure chiede se i video generati rispettino le leggi della
fisica, che è una domanda a parte. La {doc}`sezione sui generatori video e il
dibattito sui world model </WorldModels/simulatori-e-dibattito>` riporta come
la affrontano Kang e colleghi {cite}`kang2024far` e Physics-IQ
{cite}`motamed2025generative`: il realismo visivo e la correttezza fisica si
misurano separatamente, e il primo non permette di prevedere la seconda.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La rete impara una freccia che, in ogni punto della strada fra filmato e
  neve, indica da che parte si va verso la neve. La risposta giusta è la stessa
  lungo tutta la strada e vale per il clip intero, con una sola intensità di
  neve su tutti i fotogrammi. Per generare si parte dalla neve e si cammina
  contro la freccia, fino ad arrivare al filmato.
- I punti di mezzo della strada si scelgono più spesso degli altri. A
  risoluzione più alta la stessa neve fa meno danno, perché molti punti vicini
  dicono la stessa cosa e nella loro media la neve in parte si cancella; per
  questo la strada va spostata verso la neve.
- Il modello impara il movimento che i dati contengono. Per questo i rotoli si
  tagliano in scene, la descrizione scarna si sostituisce con una lunga,
  scritta da un narratore, e si scartano le scene ferme, piene di scritte,
  brutte o descritte male, con una severità che scelgono delle persone.
- L’apprendimento procede per tappe: prima le fotografie, poi i clip piccoli,
  poi quelli lunghi e nitidi, infine un ritocco su un gruppo scelto fra i
  filmati migliori. Le fotografie restano mescolate ai filmati, ma non devono
  essere troppe, perché non mostrano movimento.
- Quando il filmato deve partire da una fotografia, la fotografia prende il
  posto della descrizione e sta accanto a ogni fotogramma; il peso della guida
  cresce dal primo all’ultimo fotogramma.
- Un voto solo si può ingannare: il quaderno fermo vince sulla somiglianza fra
  le pagine e perde sul movimento. Un giudice che bada poco all’ordine delle
  pagine si accorge a fatica che sono state rimescolate, e uno che sfoglia
  sedici pagine alla volta non vede ciò che cambia lentamente lungo tutto il
  quaderno.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Wan, HunyuanVideo e Movie Gen usano come obiettivo il flow matching sul
  latente video. Nella convenzione
  $\mathbf{x}_t=(1-t)\mathbf{x}_0+t\boldsymbol{\epsilon}$ il bersaglio è
  $\boldsymbol{\epsilon}-\mathbf{x}_0$, e si estrae un $t$ per clip da una
  logit-normale; tutti e tre scrivono l'obiettivo nel verso opposto
  ($\mathbf{x}_1$ il dato), mentre CogVideoX resta alla v-prediction con SNR
  terminale nullo. In generazione si integra da $t=1$ a $t=0$, contro la
  velocità appresa.
- Lo spostamento $\tau_s(t)=st/(1+(s-1)t)$ di Stable Diffusion 3 moltiplica
  per $s$ il rapporto rumore-segnale $t/(1-t)$. A risoluzione alta serve più
  rumore, perché i pixel vicini ripetono lo stesso segnale: per un’immagine
  costante $s$ è il rapporto fra i lati, e nel campo liscio dell’esperimento lo
  è approssimativamente. HunyuanVideo usa la stessa $\tau_s$ in inferenza, con
  $s$ che cresce quando i passi diminuiscono.
- La cura dei dati è una pipeline di annotazioni (tagli, tre didascalie, flusso
  ottico, OCR, estetica, CLIP) con soglie tarate su preferenze umane. Il
  recaptioning usa didascalie dense in addestramento e riscrive il prompt in
  inferenza. Il modello si addestra insieme su immagini e video (varianza
  contro bias), per tappe di risoluzione e durata.
- Da immagine a video (Stable Video Diffusion): l’embedding CLIP dell’immagine
  prende il posto del testo, il suo latente rumoroso si concatena lungo i
  canali, il peso della guida $w_i$ cresce linearmente lungo i fotogrammi, e il
  rumore d’addestramento si sposta verso valori più alti perché la condizione è
  forte.
- La FVD è il FID calcolato con un estrattore video, e si minimizza. Coglie
  poco il disordine temporale quando le feature dipendono soprattutto dal
  contenuto, come quelle dell’I3D, e se il video si taglia in clip di 16
  fotogrammi consecutivi non vede le incoerenze a più lungo raggio. In VBench
  ogni dimensione si massimizza, compreso lo sfarfallio, che vi entra
  rovesciato; un video fermo vince sulle dimensioni di coerenza temporale e
  perde sul grado di dinamica.
```

`````

Il flow matching addestra il modello su clip interi, in cui ogni fotogramma
condivide il livello di rumore con gli altri. Un video generato mentre scorre
deve invece vedere soltanto il passato, e imparare a continuare ciò che ha
prodotto da sé. Come ci si arrivi, e fino a che punto il risultato somigli a un
mondo interattivo, lo descrive la {doc}`sezione sul tempo reale
</GenerazioneVideo/generare-mentre-scorre>`.
