---
titolo_ricerca: "Attenzione fattorizzata e attenzione 3D piena per video"
descrizione: "Come si guardano fra loro i token di un video: strati temporali
  innestati in un modello di immagini, attenzione 3D piena con RoPE a tre
  componenti, il suo costo e i due modi in cui entra il testo."
---
# L’attenzione nello spazio e nel tempo

Una persona attraversa l’inquadratura da sinistra a destra. Nel fotogramma $i$
la sua testa occupa un certo punto dell’immagine, e nel fotogramma $i+1$ si
trova un po’ più a destra. Perché il video sia coerente, le due apparizioni
devono mostrare la stessa testa, con la stessa forma e lo stesso colore. Un
generatore di video deve quindi mettere in relazione parti di fotogrammi
diversi che occupano punti diversi dell’immagine.

Il generatore non lavora sui pixel ma sul latente, cioè sulla versione
compressa del video prodotta dall’{doc}`autoencoder
video </GenerazioneVideo/comprimere-il-tempo>`. Il latente è formato da $F'$
fotogrammi latenti, ciascuno suddiviso in $S$ token, per un totale di $N = F'S$
token. Il video nasce dal rumore un passo alla volta, e a ogni passo il
denoiser, la rete che stima come ripulire il latente, elabora questa sequenza
di token. Nei generatori recenti il denoiser è un Transformer di diffusione
come il {doc}`DiT </ModelliDiffusione/diffusion-transformer>`, organizzato in
strati. In ogni strato ciascun token raccoglie informazione da altri token
attraverso l’{doc}`attenzione </Transformers/attenzione>`, e assegna a ciascuno
di essi un peso secondo quanto gli è utile.

In ogni strato bisogna quindi stabilire quali token ciascun token possa
guardare. Da questa scelta dipendono il costo dello strato, la parte di un
modello di immagini già addestrato che si può riutilizzare e il modo in cui la
testa del fotogramma $i+1$ raggiunge quella del fotogramma $i$: direttamente,
oppure per vie indirette. Le soluzioni adottate
sono arrivate in due tempi. L’**attenzione fattorizzata** separa lo
spazio dal tempo: alterna uno strato in cui ogni token guarda solo i token del
proprio fotogramma e uno in cui guarda solo i token che occupano lo stesso
posto negli altri fotogrammi. L’attenzione piena, invece, riunisce tutti i
token in una sola sequenza, in cui ognuno guarda tutti gli altri
({numref}`fig-video-attenzione-fattorizzata-piena`). Resta infine da stabilire
come il testo della richiesta raggiunga il video.

```{figure} ../figures/video-attenzione-fattorizzata-piena.svg
:name: fig-video-attenzione-fattorizzata-piena
:alt: "Tre righe di quattro fotogrammi, ciascuno una griglia di tre per tre token. In ogni riga un token del terzo fotogramma, in alto a sinistra, è in terracotta. Riga A1, strato spaziale: sono in teal i token dello stesso fotogramma. Riga A2, strato temporale: sono in ocra i token nello stesso posto negli altri fotogrammi. Riga B, attenzione piena: sono in teal tutti i token di tutti i fotogrammi. Un riquadro tratteggiato segna il token al centro del secondo fotogramma: nei due strati fattorizzati il token in terracotta non lo guarda direttamente, con l’attenzione piena sì."
:width: 100%

Chi guarda chi in uno strato, cioè in una passata in cui ogni token raccoglie
informazione da altri token. L’attenzione fattorizzata alterna uno strato
spaziale (i token dello stesso fotogramma) e uno temporale (i token nello stesso
posto degli altri fotogrammi); quella piena mette tutti i token nella stessa
sequenza.
```

## Innestare il tempo in un modello di immagini: l’attenzione fattorizzata

Le prime architetture partono da un generatore di immagini già funzionante e
gli aggiungono la dimensione del tempo. *Video Diffusion Models*
{cite}`ho2022video` prende la {doc}`U-Net </ModelliDiffusione/come-funziona>`,
la rete che nei primi modelli di diffusione stima il rumore, e la applica a una
pila di fotogrammi. Le convoluzioni continuano a operare all’interno del
singolo fotogramma. Dopo ogni blocco di attenzione spaziale, in cui si guardano
fra loro i token di uno stesso fotogramma, il modello inserisce un blocco di
**attenzione temporale** (*temporal attention*), in cui ogni token guarda
soltanto i token che occupano il suo stesso posto negli altri fotogrammi. Il
risultato è una U-Net 3D fattorizzata nello spazio e nel tempo, che gli autori
presentano come una scelta già nota nei Transformer per video, adottata per il
suo costo contenuto. Pochi mesi dopo, Make-A-Video giudica del tutto
impraticabile un’attenzione estesa a tutti i token del video, per la memoria
che richiederebbe {cite}`singer2023makeavideo`.

Lo stesso modello si può addestrare anche su immagini singole. A questo scopo
basta fissare all’identità la matrice di attenzione temporale, cioè la tabella
che stabilisce quanto ogni token tenga conto degli altri. In questo modo ogni
fotogramma guarda soltanto sé stesso, nessuna informazione passa da un
fotogramma all’altro, e le immagini possono entrare nell’addestramento insieme
ai video. Come si addestrano insieme i due tipi di dati lo spiega la sezione su
{doc}`come si insegna il movimento </GenerazioneVideo/addestrare-e-misurare>`.

Make-A-Video applica la stessa operazione a un modello da testo a immagine, e
fa in modo che all’inizio la parte aggiunta non abbia alcun effetto.
Nell’attenzione temporale, la
proiezione d’uscita, cioè la matrice che trasforma il risultato prima di
sommarlo a ciò che c’era, è inizializzata a zero {cite}`singer2023makeavideo`.
È lo stesso accorgimento dell’adaLN-zero descritto nella {doc}`sezione su
DiT </ModelliDiffusione/diffusion-transformer>`. All’inizio dell’addestramento
la parte nuova non cambia nulla, e il modello resta quello di immagini: genera
fotogrammi indipendenti, ciascuno fedele al testo ma nessuno coerente con gli
altri. Secondo gli autori, il vantaggio pratico è che il movimento si impara da
video privi di didascalie, mentre l’aspetto e il legame con il testo restano
quelli appresi dalle coppie testo-immagine.

Video LDM {cite}`blattmann2023align` esegue l’innesto su un modello di
diffusione latente di immagini *congelato*, i cui parametri $\theta$ non
vengono più modificati. Fra i suoi strati spaziali inserisce strati temporali,
con parametri propri $\phi$ (attenzione temporale e blocchi residui con
convoluzioni 3D), e addestra soltanto $\phi$. Le uscite dei due tipi di strato
vengono fuse con un coefficiente appreso $\alpha \in [0, 1]$, uno per strato, e
con $\alpha = 1$ si ritrova il modello di immagini. Ciò che il modello di
immagini ha imparato resta quindi intatto. Inoltre gli strati temporali
addestrati su un modello si possono trasferire a versioni affinate dello
stesso modello di immagini, per esempio a una versione personalizzata su un
soggetto.

Imagen Video {cite}`ho2022imagen` è una cascata di sette modelli di
diffusione: uno di base, tre che aumentano la risoluzione dei fotogrammi e tre
che aggiungono fotogrammi intermedi. Il modello di base è fattorizzato nello
spazio e nel tempo, ed è l’unico ad avere l’attenzione temporale. Gli altri
lavorano a risoluzioni e a frequenze di fotogrammi più alte, e per risparmiare
memoria e calcolo usano convoluzioni temporali.

Si può verificare su un tensore casuale che l’innesto lascia intatto il
modello di partenza. Uno strato temporale con la proiezione d’uscita a zero
restituisce l’ingresso, e lo stesso accade con la fusione di Video LDM
quando $\alpha = 1$.

```python
import numpy as np

rng = np.random.default_rng(0)
Fl, S, d = 4, 9, 16
z = rng.normal(size=(Fl, S, d))           # uscita di uno strato spaziale
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))

def con_tempo(z, Wo):
    """Attenzione temporale: i posti spaziali fanno da batch, il tempo da sequenza."""
    q, k, v = ((z @ W).transpose(1, 0, 2) for W in (Wq, Wk, Wv))   # (S, F', d)
    p = np.exp(q @ k.transpose(0, 2, 1) / np.sqrt(d))
    p /= p.sum(-1, keepdims=True)
    return z + (p @ v @ Wo).transpose(1, 0, 2)                     # residuo

def scarto(a, b):
    return np.abs(a - b).max()

zero = np.zeros((d, d))                    # proiezione di uscita inizializzata a zero
print("proiezione a zero, scarto dall'uscita spaziale:", scarto(con_tempo(z, zero), z))

Wo = rng.normal(size=(d, d)) / np.sqrt(d)  # dopo l'addestramento sarebbe diversa
zt = con_tempo(z, Wo)
for alfa in (1.0, 0.5):
    fuso = alfa * z + (1 - alfa) * zt      # fusione di Video LDM
    print(f"alfa = {alfa}: scarto dal modello di immagini = {scarto(fuso, z):.3f}")
print(f"massimo modulo dell'uscita spaziale: {np.abs(z).max():.3f}")
```

```text
proiezione a zero, scarto dall'uscita spaziale: 0.0
alfa = 1.0: scarto dal modello di immagini = 0.000
alfa = 0.5: scarto dal modello di immagini = 2.140
massimo modulo dell'uscita spaziale: 3.899
```

Con la proiezione a zero lo scarto è esattamente nullo, e lo stesso vale con
$\alpha = 1$. Con $\alpha = 0{,}5$, invece, lo strato temporale sposta l’uscita
fino a 2,140, cioè più della metà del valore più grande, in modulo, contenuto
nell'uscita spaziale (3,899). Nell’esempio lo strato ha pesi casuali al posto
di quelli addestrati; nel modello vero è attraverso questo spostamento che
l’addestramento inserisce il movimento, partendo da un modello che sa già
generare immagini.

La fattorizzazione ha però uno svantaggio, che CogVideoX
{cite}`yang2025cogvideox` descrive nella didascalia della sua Fig. 5: la testa
di una persona nel fotogramma $i+1$ non può guardare direttamente la testa nel
fotogramma $i$, e l’informazione visiva passa soltanto in modo implicito,
attraverso altri token dello sfondo. Lo si verifica con un calcolo su un
esempio piccolo: quattro fotogrammi da nove token, un token $q$ nell’angolo
del terzo fotogramma e un token $x$ al centro del secondo.

```python
import numpy as np

Fl, S = 4, 9                       # fotogrammi latenti e token per fotogramma
N = Fl * S
n = np.arange(N)
fotogramma, posto = n // S, n % S   # il token n sta nel fotogramma n // S

spaziale = fotogramma[:, None] == fotogramma[None, :]   # stesso fotogramma
temporale = posto[:, None] == posto[None, :]            # stesso posto
piena = np.ones((N, N), dtype=bool)

print("coppie, attenzione piena:", piena.sum())
print("coppie, spaziale + temporale:", spaziale.sum() + temporale.sum(),
      f"({spaziale.sum()} + {temporale.sum()})")
print(f"rapporto: {piena.sum() / (spaziale.sum() + temporale.sum()):.2f}",
      f"(F'S/(F'+S) = {Fl * S / (Fl + S):.2f})")

# q: fotogramma 2, angolo (posto 0). x: fotogramma 1, centro (posto 4)
q, x = 2 * S + 0, 1 * S + 4
print("q guarda x in uno strato, piena:", piena[q, x])
print("q guarda x in uno strato, spaziale:", spaziale[q, x])
print("q guarda x in uno strato, temporale:", temporale[q, x])
due = (temporale.astype(int) @ spaziale.astype(int)) > 0   # spaziale, poi temporale
print("dopo spaziale e temporale, q riceve da x:", due[q, x])
print("coppie raggiunte dopo i due strati:", due.sum(), "su", N * N)
```

```text
coppie, attenzione piena: 1296
coppie, spaziale + temporale: 468 (324 + 144)
rapporto: 2.77 (F'S/(F'+S) = 2.77)
q guarda x in uno strato, piena: True
q guarda x in uno strato, spaziale: False
q guarda x in uno strato, temporale: False
dopo spaziale e temporale, q riceve da x: True
coppie raggiunte dopo i due strati: 1296 su 1296
```

Le coppie di token messe in relazione dall’attenzione sono 1296 con
l’attenzione piena e 468 con i due strati fattorizzati, e il loro rapporto,
2,77, coincide con $F'S/(F'+S)$. Il token $q$ non guarda $x$ né nello strato
spaziale né in quello temporale. Dopo uno strato spaziale seguito da uno
temporale, però, riceve comunque l’informazione di $x$. Il percorso passa per
un terzo token: quello che occupa lo stesso posto di $q$ nel fotogramma
precedente, e che nello strato spaziale aveva già raccolto $x$. Dopo la coppia
di strati ogni token ha raggiunto ogni altro token (1296 coppie su 1296).

La fattorizzazione, dunque, non impedisce a nessun token di raggiungerne un
altro, ma il collegamento richiede due strati e passa per un intermediario,
che consegna $x$ già mescolato con il resto del suo fotogramma. Secondo gli
autori di CogVideoX, questo passaggio implicito complica l’apprendimento e
rende difficile mantenere coerenti gli oggetti che si spostano molto.

`````{tab} Elementare

Un disegnatore molto bravo a realizzare un disegno singolo riceve una pila di
quattro fogli, i fotogrammi di una scena, con la richiesta di disegnarli come
le immagini di un film. Ogni foglio è diviso in nove tessere, come un mosaico:
le tessere sono i token, i pezzi che la rete legge come se fossero parole. Il
disegnatore sa già lavorare in questo modo. Procede un foglio alla volta, e
ogni tessera guarda le altre otto dello stesso foglio e si adatta a loro. Il
problema è che ogni foglio, preso da solo, riesce bene, ma è diverso dagli
altri: la porta cambia colore, il cappello compare e scompare.

Per rimediare, accanto al disegnatore si siede un collaboratore, che
interviene dopo ogni passata del disegnatore. Il collaboratore prende una
tessera, per esempio quella in alto a sinistra, e guarda soltanto le tessere
nello stesso posto degli altri tre fogli, come fa chi sfoglia un quaderno col
pollice tenendo d’occhio un angolo che deve restare fermo. Le due passate si
alternano per tutto il lavoro, e ciascuna si chiama strato. La passata del
disegnatore, che cura un foglio alla volta, è uno strato di attenzione
spaziale; quella del collaboratore, che cura un posto alla volta attraverso i
fogli, è uno strato di attenzione temporale.

Il primo giorno il collaboratore parla con il volume a zero: ciò che dice
viene moltiplicato per zero prima di essere sommato al lavoro già fatto, e
così il disegnatore continua a produrre i disegni di sempre, belli ma
scollegati fra loro. Il volume sale man mano che il collaboratore impara. Se
nel frattempo anche il disegnatore ha ripreso a studiare, però, i disegni di
partenza non si possono più ritrovare.

In un’altra organizzazione il disegnatore non torna mai a studiare, e fra i
due c’è una manopola che mescola i loro lavori. Girata tutta da una parte, la
manopola restituisce i disegni del disegnatore; poiché lui non è cambiato,
quei disegni si ritrovano identici in qualunque momento. Poterli ritrovare è
importante, perché il disegnatore ha imparato il mestiere su un’enorme
quantità di disegni, e il collaboratore deve aggiungere il movimento senza
fargli perdere ciò che sa fare.

Con le passate alterne ogni tessera consulta 13 tessere invece di 36: le nove
del suo foglio e le quattro del suo posto, una per foglio. In totale le
consultazioni scendono da 1296 a 468. Lo svantaggio riguarda il cappello.
Supponi che stia al centro del secondo foglio e nell’angolo del terzo. La
tessera dell’angolo del terzo foglio, che attraverso i fogli guarda soltanto
gli angoli, non lo vede direttamente. Il cappello le arriva solo perché, nella
passata precedente, la tessera dell’angolo del secondo foglio lo aveva raccolto
dal centro: arriva attraverso un’altra tessera, e mescolato a tutto il
resto del secondo foglio che quella tessera aveva raccolto.

Disegnatore e collaboratore devono quindi imparare a far passare il cappello
per queste vie indirette, e l’impresa è tanto più difficile quanto più il
cappello si sposta. Messi a confronto con un sistema in cui ogni tessera
guarda direttamente tutte le altre, i due, con le passate alterne, imparano
peggio, e a volte il loro apprendimento crolla del tutto.

`````

`````{tab} Superiore

Sia $\mathbf{X} \in \mathbb{R}^{F' \times S \times d}$ il tensore dei token.
Lo strato spaziale tratta ciascun fotogramma
$\mathbf{X}^{i} \in \mathbb{R}^{S \times d}$ come un elemento di un batch,

$$
\mathrm{Attn}_{\text{sp}}(\mathbf{X}^{i}) =
\mathrm{softmax}\!\left(
\frac{\mathbf{X}^{i}\mathbf{W}_Q\,(\mathbf{X}^{i}\mathbf{W}_K)^{\top}}
{\sqrt{d}}\right)\mathbf{X}^{i}\mathbf{W}_V ,
$$

mentre lo strato temporale applica la stessa formula a ogni sequenza
$\mathbf{X}_{:,s} \in \mathbb{R}^{F' \times d}$, formata dai token che occupano
il posto $s$ nei vari fotogrammi. In questo caso l'asse spaziale fa da batch, e
le posizioni lungo il tempo sono codificate in modo relativo. Ciascuno strato
ha pesi propri, e le teste si omettono. In VDM le convoluzioni $3 \times 3$
della U-Net diventano $1 \times 3 \times 3$, cioè agiscono solo nello spazio
{cite}`ho2022video`.

Le coppie query-chiave sono $F'S^2$ nello strato spaziale e $SF'^2$ in quello
temporale, contro le $(F'S)^2$ dell’attenzione piena. Il rapporto fra le
coppie della versione piena e quelle della versione fattorizzata è quindi
$F'S/(F'+S)$, che per $S \gg F'$ vale circa $F'$. Il costo lineare nel numero
di token, cioè quello delle proiezioni e del feed-forward, non diminuisce;
anzi, aumenta, perché la seconda attenzione aggiunge le proprie proiezioni.

Lo strato temporale si somma al suo ingresso come residuo,

$$
\mathbf{X} \leftarrow \mathbf{X} +
\mathrm{Attn}_{\text{t}}(\mathbf{X})\,\mathbf{W}_O ,
$$

e Make-A-Video inizializza $\mathbf{W}_O = \mathbf{0}$
{cite}`singer2023makeavideo`. Ne segue che all’inizio il modello coincide con
quello di immagini applicato a ogni fotogramma, per la stessa ragione per cui
un blocco con l’adaLN-zero parte dall’identità. Nello stesso modello la
convoluzione diventa pseudo-3D: una convoluzione 2D seguita da una 1D
temporale, inizializzata all’identità. La coincidenza con il modello di
immagini vale però soltanto al passo zero, perché in seguito $\mathbf{W}_O$ si
allontana da zero, la convoluzione temporale si allontana dall'identità e
Make-A-Video affina, insieme agli strati nuovi, anche quelli spaziali.

Video LDM, invece, congela i parametri spaziali $\theta$ e fonde le due uscite
nella combinazione $\alpha\,\mathbf{z} + (1-\alpha)\,\mathbf{z}'$, dove
$\mathbf{z}$ è l’uscita dello strato spaziale, $\mathbf{z}'$ quella dello
strato temporale e $\alpha \in [0, 1]$ un coefficiente appreso per ogni strato
{cite}`blattmann2023align`. Poiché $\theta$ resta fisso, $\alpha = 1$
restituisce esattamente il modello di immagini in qualunque momento
dell’addestramento, e non solo all’inizio. La proprietà è importante perché il
modello di partenza contiene ciò che ha appreso dalle coppie testo-immagine, e
l’innesto deve aggiungere il movimento senza disperderlo. Video LDM ne ricava
anche la possibilità di trasferire gli strati temporali a versioni affinate
dello stesso modello di immagini.

Il limite della fattorizzazione sta nel modo in cui accoppia i token: lo strato
temporale mette in relazione soltanto token con lo stesso indice $s$. Se un
oggetto passa dal posto $s$ al posto $s'$ fra il fotogramma $i$ e il fotogramma
$i+1$, nessuno dei due strati, preso da solo, collega le sue due apparizioni.
Il collegamento esiste soltanto dopo la coppia (spaziale, temporale),
attraverso il token $(i, s')$, e arriva già mescolato, perché l’uscita spaziale
di quel token combina i valori di tutti gli $S$ token del fotogramma $i$. Il
calcolo sull’esempio piccolo lo conferma: dopo i due strati le coppie raggiunte
sono 1296 su 1296, ma $q$ non raggiunge $x$ in nessuno dei due strati preso
singolarmente. Nelle ablazioni di CogVideoX, sostituire l’attenzione piena con
quella fattorizzata (2D+1D) produce video nettamente peggiori nelle prime fasi
dell’addestramento, e rende l'addestramento instabile e incline a collassare.
Gli autori suppongono che l’instabilità cresca con la dimensione del modello
{cite}`yang2025cogvideox`.

`````

## Tutti i token in una sola sequenza: l’attenzione 3D piena

I generatori successivi abbandonano la fattorizzazione. Nell’**attenzione 3D
piena** (*3D full attention*) gli $N = F'S$ token del latente video formano
un’unica sequenza, e ogni token guarda tutti gli altri. La adottano CogVideoX
{cite}`yang2025cogvideox`, che mette nella stessa sequenza anche i token del
testo, HunyuanVideo {cite}`kong2024hunyuanvideo`, Wan {cite}`wan2025wan` e
Movie Gen {cite}`polyak2024movie`. Movie Gen, in particolare, parte dal blocco
di Llama 3 e ne sostituisce l’attenzione causale con un’attenzione
bidirezionale piena.

Il latente viene suddiviso in patch da una convoluzione 3D con kernel
$(p_t, p_h, p_w)$. In Wan il kernel è $(1, 2, 2)$, e quindi, con un fattore di
compressione spaziale dell’autoencoder $c_s = 8$, la sequenza contiene
$N = F' \cdot \frac{H}{16} \cdot \frac{W}{16}$ token. Si tratta della
{doc}`patchify di DiT </ModelliDiffusione/diffusion-transformer>`
con una dimensione in più. Le sequenze che si ottengono sono lunghe: Movie Gen
si addestra su sequenze fino a circa 73.000 token di video, che corrispondono
a 16 secondi a 16 fotogrammi al secondo {cite}`polyak2024movie`.

Quando $p_t > 1$, CogVideoX ripete il primo fotogramma all’inizio della
sequenza. In questo modo anche un’immagine, che è formata da un solo
fotogramma, riempie una patch intera lungo il tempo, e si può usare
nell’addestramento insieme ai video.

HunyuanVideo giustifica l’attenzione unificata con tre ragioni: dà risultati
migliori di quella divisa in spazio e tempo, consente di generare immagini e
video con lo stesso modello e permette di riusare le tecniche di accelerazione
sviluppate per i modelli di linguaggio {cite}`kong2024hunyuanvideo`. CogVideoX
motiva la stessa scelta con il successo dell’addestramento a contesto lungo
nei modelli di linguaggio e con l’efficienza di FlashAttention, di cui la
{doc}`sezione su FlashAttention </GPU/flash-attention>` descrive il
meccanismo.

Quando tutti i token stanno nella stessa sequenza, ogni token deve portare con
sé la propria posizione, che ora ha tre coordinate: il fotogramma, la riga e la
colonna. CogVideoX e HunyuanVideo usano una **RoPE a tre componenti** (*3D
RoPE*), che estende la RoPE descritta nella {doc}`sezione sull’architettura del
Transformer </Transformers/architettura>`. I canali di ogni testa di
attenzione, cioè i numeri con cui la testa descrive un token, si dividono in
tre gruppi, e ciascun gruppo viene ruotato secondo una delle tre coordinate. In
HunyuanVideo i 128 canali di una testa si dividono in 16 per il fotogramma, 56
per la riga e 56 per la colonna. Negli stessi mesi un’estensione analoga, per
tempo, altezza e larghezza, compare in Qwen2-VL, un modello di visione e
linguaggio (si veda {doc}`come si innestano gli occhi a un modello di
linguaggio </VisioneLinguaggio/innestare-gli-occhi>`). Movie Gen segue un’altra
strada: somma all’ingresso di ogni strato, e non soltanto del primo, un vettore
di posizione appreso, perché secondo gli autori in questo modo le deformazioni
diminuiscono, soprattutto nel tempo.

```python
import numpy as np

rng = np.random.default_rng(0)
gruppi = (16, 56, 56)                  # canali per fotogramma, riga, colonna
dk = sum(gruppi)                       # 128 canali, la testa di HunyuanVideo

def ruota(v, pos):
    """RoPE a tre componenti: ogni gruppo di canali ruota con la sua coordinata."""
    out, a = [], 0
    for g, p in zip(gruppi, pos):
        ang = p * 10000.0 ** (-np.arange(g // 2) / (g // 2))
        x1, x2 = v[a:a + g:2], v[a + 1:a + g:2]
        r = np.empty(g)
        r[0::2] = x1 * np.cos(ang) - x2 * np.sin(ang)
        r[1::2] = x1 * np.sin(ang) + x2 * np.cos(ang)
        out.append(r)
        a += g
    return np.concatenate(out)

q, k = rng.normal(size=dk), rng.normal(size=dk)
def punteggio(pn, pm):
    return ruota(q, pn) @ ruota(k, pm)

a = punteggio((2, 5, 7), (1, 3, 9))        # differenze (-1, -2, +2)
b = punteggio((10, 0, 20), (9, -2, 22))    # stesse differenze, altre posizioni
c = punteggio((2, 5, 7), (1, 3, 10))       # una differenza cambiata: colonna +3
print(f"stesse differenze, posizioni diverse: {a:.6f} {b:.6f}")
print(f"differenza in colonna cambiata:       {c:.6f}")
print("coppie ruotate per gruppo:", [g // 2 for g in gruppi])
```

```text
stesse differenze, posizioni diverse: 11.196085 11.196085
differenza in colonna cambiata:       14.745137
coppie ruotate per gruppo: [8, 28, 28]
```

Il calcolo conferma che il punteggio fra $\mathbf{q}$ e $\mathbf{k}$ dipende
soltanto dalle tre differenze di posizione. Due coppie di token con le stesse
differenze (un fotogramma indietro, due righe indietro, due colonne avanti),
ma collocate in punti diversi della griglia, hanno infatti lo stesso
punteggio, 11,196085. Basta cambiare una sola differenza, quella di colonna,
perché il punteggio diventi 14,745137. Nei 128 canali di HunyuanVideo i gruppi
ruotano rispettivamente 8, 28 e 28 coppie di canali.

`````{tab} Elementare

Si possono anche staccare le trentasei tessere dei quattro fogli e metterle in
fila su un tavolo lungo, dove ciascuna può guardare tutte le altre. L’angolo
del foglio tre e il centro del foglio due si guardano allora senza
intermediari: ovunque si trovi il cappello, la tessera che deve vederlo lo
vede subito.

Su un tavolo così le tessere rischiano di confondersi in un mucchio, perché
non si sa più da quale foglio provengano. Per questo ogni tessera porta
un’etichetta con tre campi: il numero del foglio, la riga e la colonna. Quando
due tessere si confrontano, però, non leggono i rispettivi indirizzi ma la loro
distanza, campo per campo: di quanti fogli, di quante righe e di quante colonne
sono separate. I campi non sono tutti uguali, e un campo più largo ha più
spazio per scrivere la distanza in quella direzione. In uno dei modelli il
campo del foglio è largo poco più di un quarto di quelli di riga e di colonna,
e chi ha costruito il modello non spiega il perché.

Lo stesso tavolo può accogliere anche una sola fotografia, che è un film di un
solo foglio: le stesse tessere e gli stessi strumenti servono per i due lavori.
Sul tavolo lungo, inoltre, funzionano tutti gli accorgimenti inventati per far
lavorare più in fretta i tavoli di parole, cioè i modelli di linguaggio. Il
tavolo lungo ha però un costo, che cresce con la sua lunghezza: più tessere ci
sono, più confronti servono.

`````

`````{tab} Superiore

La RoPE ruota a coppie i canali di $\mathbf{q}$ e $\mathbf{k}$ di un angolo
proporzionale alla posizione, e di conseguenza il punteggio fra due token
dipende soltanto dalla loro differenza di posizione {cite}`su2024roformer`.
Siano $(i_n, h_n, w_n)$ le tre coordinate del token $n$: il fotogramma, la riga
(la posizione lungo l’altezza) e la colonna (la posizione lungo la larghezza).
La matrice di rotazione relativa è allora diagonale a blocchi, e il punteggio
fra il token $n$ che guarda e il token $m$ guardato vale

$$
\mathbf{q}_n^{\top}\,
\mathrm{diag}\Big(\mathbf{R}_{d_F}(i_m - i_n),\;
\mathbf{R}_{d_H}(h_m - h_n),\;
\mathbf{R}_{d_W}(w_m - w_n)\Big)\,\mathbf{k}_m ,
$$

dove $\mathbf{R}_{d}(\delta)$ è la rotazione a coppie di canali, con le
frequenze della RoPE, di un angolo proporzionale a $\delta$, e
$d_F + d_H + d_W$ è la dimensione di una testa, con ciascun termine pari. Il
punteggio dipende dunque dalle tre distanze e non dalle posizioni assolute. In
HunyuanVideo $d_F = 16$ e $d_H = d_W = 56$ su 128 canali; in CogVideoX le
frazioni sono 2/8, 3/8 e 3/8. Nessuno dei due report motiva la ripartizione.
Ogni coppia di canali ruota con una propria frequenza, e quindi un gruppo più
largo rappresenta la sua coordinata con un numero maggiore di frequenze.
Movie Gen segue l’altra strada: somma agli ingressi di ogni strato un
embedding assoluto, dato dalla somma di tre vettori appresi, uno per
coordinata, e non ruota $\mathbf{q}$ e $\mathbf{k}$.

Con l'attenzione piena il token $q$ dell'esempio guarda direttamente il token
$x$ in un solo strato, qualunque sia la loro distanza in fotogrammi, righe e
colonne. Un’immagine corrisponde al caso $F' = 1$ ed è elaborata dagli stessi
pesi, il che rende possibile l’addestramento congiunto di immagini e video. La
sequenza unica, inoltre, consente di usare i kernel d’attenzione sviluppati per
i modelli di linguaggio. Il costo aggiuntivo sta tutto nel termine $N^2$ dei
punteggi, che nella versione fattorizzata era $F'S^2 + SF'^2$.

`````

## Il costo dell’attenzione piena rispetto al resto dello strato

Nella {doc}`sezione su DiT </ModelliDiffusione/diffusion-transformer>` il
termine quadratico dell’attenzione costava $2N^2 d$ per blocco, contro i
$12Nd^2$ del resto del blocco: un rapporto $N/(6d)$, che con 256 token è
piccolo. Con le sequenze dei video questo rapporto non è più piccolo. Per un
feed-forward di larghezza qualunque, il rapporto fra il costo dell’attenzione
e quello del resto dello strato è

$$
\rho = \frac{N}{2d + d_{\text{ff}}},
$$

dove $N$ è il numero di token, $d$ la larghezza del modello (il numero di
valori che descrivono ogni token) e $d_{\text{ff}}$ la larghezza dello strato
feed-forward. Il rapporto è già semplificato, perché un fattore $2Nd$ è comune
ai due costi. Il numeratore viene dal lavoro che cresce con il numero di coppie
di token, cioè il calcolo dei punteggi e della media pesata dei valori. Il
denominatore viene dal lavoro che ogni token svolge per conto suo, le
proiezioni e il feed-forward. Con $d_{\text{ff}} = 4d$ si ritrova il rapporto
$N/(6d)$ di DiT.

Consideriamo Wan 14B, che ha $d = 5120$ e $d_{\text{ff}} = 13\,824$ (dalla
tabella delle configurazioni nel README di Wan 2.1). Un clip di 81 fotogrammi a
1280×720 diventa una sequenza di 75.600 token, e quindi
$\rho = 75\,600 / (2 \cdot 5120 + 13\,824) = 75\,600 / 24\,064 \approx 3{,}14$.

```python
# Wan 14B (README di Wan 2.1): larghezza d e strato feed-forward dff
d, dff = 5120, 13824
print(f"2d + dff = {2 * d + dff:,}")

def rapporto(N, d, dff):
    attenzione = 2 * N**2 * d                  # Q K^T e prodotto con V
    lineare = 4 * N * d**2 + 2 * N * d * dff   # proiezioni e feed-forward
    return attenzione / lineare

for N in (75_600, 1_000_000):
    r = rapporto(N, d, dff)
    print(f"N = {N:>9,}: attenzione/resto = {r:5.2f}, "
          f"quota dello strato = {r / (1 + r):.1%}")

# con dff = 4d il rapporto e' N/(6d), come nel DiT
print("dff = 4d, N = 75600:", round(rapporto(75_600, d, 4 * d), 2),
      "contro N/(6d) =", round(75_600 / (6 * d), 2))

# la cross-attention di Wan verso 512 token di testo: proiezioni di query e
# uscita sul video, di chiavi e valori sul testo, e i punteggi N x 512
N, Nt = 75_600, 512
croce = 2 * N * d**2 + 2 * Nt * d**2 + 2 * N * Nt * d
r = 2 * N**2 * d / (4 * N * d**2 + 2 * N * d * dff + croce)
print(f"con la cross-attention: attenzione/resto = {r:.2f}, "
      f"quota dello strato = {r / (1 + r):.1%}")

# fattorizzata contro piena sul clip di Wan: 21 fotogrammi latenti, 3600 token
Fl, S = 21, 3600
N = Fl * S
piena, fattorizzata = N**2, Fl * S**2 + S * Fl**2
print(f"coppie: piena {piena:,}, fattorizzata {fattorizzata:,}")
print(f"rapporto {piena / fattorizzata:.1f}, F'S/(F'+S) = {N / (Fl + S):.1f}")

# blocco fattorizzato: un'attenzione spaziale e una temporale (due serie
# di proiezioni, 8 N d^2) e un feed-forward
blocco_piena = 2 * N**2 * d + 4 * N * d**2 + 2 * N * d * dff
punteggi = 2 * N * (S + Fl) * d
blocco_fatt = punteggi + 8 * N * d**2 + 2 * N * d * dff
print(f"fattorizzata: punteggi = {punteggi / blocco_fatt:.1%} del blocco")
print(f"operazioni del blocco, piena / fattorizzata = "
      f"{blocco_piena / blocco_fatt:.2f}")
```

```text
2d + dff = 24,064
N =    75,600: attenzione/resto =  3.14, quota dello strato = 75.9%
N = 1,000,000: attenzione/resto = 41.56, quota dello strato = 97.7%
dff = 4d, N = 75600: 2.46 contro N/(6d) = 2.46
con la cross-attention: attenzione/resto = 2.54, quota dello strato = 71.8%
coppie: piena 5,715,360,000, fattorizzata 273,747,600
rapporto 20.9, F'S/(F'+S) = 20.9
fattorizzata: punteggi = 9.5% del blocco
operazioni del blocco, piena / fattorizzata = 2.63
```

Con 75.600 token l’attenzione costa 3,14 volte il resto dello strato, pari al
75,9% del totale; con un milione di token costa 41,56 volte il resto, pari al
97,7%. Il report di Wan giunge alla stessa conclusione misurando il tempo
anziché contare le operazioni: con un milione di token l’attenzione può
occupare fino al 95% del tempo di addestramento {cite}`wan2025wan`. Con
$d_{\text{ff}} = 4d$ il rapporto sarebbe più basso, 2,46: il feed-forward di
Wan è largo 2,7 volte $d$ e non 4 volte, e per questo, a parità di sequenza,
l’attenzione pesa di più.

Il calcolo trascura la softmax e le normalizzazioni. Trascura anche
l’attenzione con cui, in ogni blocco di Wan, i token del video leggono i 512
token del testo, detta cross-attention: se la si include, il rapporto scende a
2,54 e la quota al 71,8%.

Sul clip di Wan l’attenzione fattorizzata riduce le coppie di un fattore 20,9,
vicino a $F'$, ma le operazioni del blocco soltanto di 2,63 volte. In un
blocco con un’attenzione spaziale, una temporale e un feed-forward, infatti, i
punteggi scendono al 9,5% del lavoro. Il resto non diminuisce, anzi aumenta per
le proiezioni della seconda attenzione, e diventa la parte principale del
calcolo.

Il tempo di calcolo cresce con il quadrato della lunghezza della sequenza, ma
la memoria non è costretta a seguirlo. Kernel come
{doc}`FlashAttention </GPU/flash-attention>` calcolano i punteggi a blocchi,
senza mai scrivere per intero la matrice $N \times N$, e così la memoria delle
attivazioni resta lineare nella lunghezza. Con un milione di token, però,
anche una memoria lineare è troppo grande per una sola GPU. Per questo Wan
divide la sequenza fra più GPU lungo l’asse dei token, con il
{doc}`context parallelism </GPU/parallelismo-distribuito>` {cite}`wan2025wan`.

Per ridurre il termine quadratico si può rinunciare a una parte delle coppie,
oppure cambiare il meccanismo di attenzione. HunyuanVideo 1.5 segue la prima
strada con un’{doc}`attenzione sparsa </Transformers/confronti>`: divide i
token in blocchi tridimensionali, e ogni blocco guarda solo alcuni degli altri,
scelti in base alla vicinanza nello spazio e nel tempo e alla somiglianza fra
query e chiavi. Secondo il report, su un video di 10 secondi a 720p la
generazione diventa così 1,87 volte più rapida rispetto all’attenzione piena
calcolata con FlashAttention-3 {cite}`wu2025hunyuanvideo`. La seconda strada,
un’attenzione il cui costo cresce linearmente con la lunghezza della sequenza,
è l’argomento del {doc}`capitolo sull’attenzione
lineare </AttenzioneLineare/overview>`.

`````{tab} Elementare

Il costo del tavolo lungo si misura contando le strette di mano. Ogni tessera
svolge due compiti. Il primo è stringere la mano a tutte le altre, per
decidere a quali dare ascolto: con $N$ tessere ciascuna stringe $N$ mani, e
quindi le strette sono $N^2$ in tutto. Il secondo è il lavoro al banco, cioè
preparare i propri appunti e poi rielaborarli. Questo lavoro costa lo stesso
per ogni tessera e dipende dalla grandezza del banco, che corrisponde alla
larghezza del modello.

Finché le tessere sono poche prevale il lavoro al banco, e le strette di mano
contano poco. Con le 75.600 tessere di un clip di 81 fotogrammi a 1280×720,
invece, le strette costano 3,14 volte il lavoro al banco, pari al 75,9% del
lavoro di uno strato; con un milione di tessere arrivano a 41,6 volte. Ciò che
conta è il rapporto fra il numero di tessere e la grandezza del banco: un
banco più grande riduce il peso delle strette, un tavolo più lungo lo aumenta.

Con il disegnatore e il collaboratore delle prime architetture, ogni tessera
stringe la mano soltanto alle 3.600 tessere del suo foglio e alle 21 che
occupano il suo posto nei 21 fogli, invece che a tutte le 75.600 del tavolo. In
totale le strette diventano 20,9 volte meno numerose, un numero vicino ai 21
fogli. Il lavoro al banco, però, non diminuisce, anzi aumenta, perché anche il
collaboratore ha un banco suo. Le strette scendono così al 9,5% del lavoro
complessivo di una passata del disegnatore e di una del collaboratore, e il
lavoro totale si riduce di 2,6 volte, non di 21.

`````

`````{tab} Superiore

Contiamo le moltiplicazioni-somme di uno strato. L’attenzione ne richiede
$2N^2 d$ ($\mathbf{Q}\mathbf{K}^{\top}$ e il prodotto con $\mathbf{V}$), le
quattro proiezioni $4Nd^2$ e il feed-forward a due matrici
$2Nd\,d_{\text{ff}}$, quindi

$$
\rho = \frac{2N^2 d}{4Nd^2 + 2Nd\,d_{\text{ff}}}
     = \frac{N}{2d + d_{\text{ff}}},
$$

e la quota dell’attenzione nello strato è $\rho/(1+\rho)$. Con le dimensioni di
Wan 14B la quota vale il 75,9% a $N = 75\,600$ e il 97,7% a $N = 10^6$. Il
report di Wan {cite}`wan2025wan` scrive il costo di uno strato come un termine
in $N d^2$ più uno in $N^2 d$, con coefficiente 4 per il secondo nel passo in
avanti e 8 in quello all’indietro. Poiché ogni moltiplicazione-somma vale due
operazioni in virgola mobile, il termine del passo in avanti corrisponde al
numeratore $2N^2 d$ di $\rho$. Il «fino al 95%» del tempo a $N = 10^6$ indicato
dal report è una conferma dell’ordine di grandezza e non un’uguaglianza: il
tempo dipende dall’efficienza dei kernel, che per l’attenzione è diversa da
quella dei prodotti fra matrici dense. La formula vale per un blocco senza
cross-attention. Con $N_{\text{testo}}$ token di testo in cross-attention il
denominatore diventa $3d + d_{\text{ff}} + N_{\text{testo}}(1 + d/N)$, e per
Wan $\rho$ scende a 2,54.

La fattorizzazione sostituisce $N^2$ con $N(S + F')$ nel termine dei
punteggi, che si riduce quindi di un fattore $F'S/(F'+S) \approx F'$ per
$S \gg F'$; con $F' = 21$ e $S = 3600$ il fattore vale 20,9. In un blocco con
un’attenzione spaziale, una temporale e un feed-forward, però, le proiezioni
raddoppiano, e il rapporto fra le operazioni del blocco pieno e quelle del
blocco fattorizzato è

$$
\frac{2N^2 d + 4Nd^2 + 2Nd\,d_{\text{ff}}}
     {2N(S + F')\,d + 8Nd^2 + 2Nd\,d_{\text{ff}}}
= \frac{N + 2d + d_{\text{ff}}}{S + F' + 4d + d_{\text{ff}}},
$$

che sul clip di Wan vale 2,63. Il guadagno cresce con $N$, ma resta lontano dal
rapporto fra le coppie finché $S + F'$, la somma delle lunghezze delle
sequenze spaziale e temporale, non supera di molto $4d + d_{\text{ff}}$.

Il calcolo delle operazioni non tiene conto della memoria. FlashAttention, che
mantiene la memoria lineare in $N$, riduce il traffico di memoria ma non il
numero di operazioni. Il report di Wan scrive la memoria delle attivazioni come
proporzionale a $LNd$, dove $L$ è il numero di strati, e per il modello da 14B
a $N = 10^6$ la stima supera comunque gli 8 TB {cite}`wan2025wan`. Wan, oltre a
dividere la sequenza fra più GPU, sposta le attivazioni nella memoria della CPU
durante il calcolo: con sequenze così lunghe, il trasferimento delle
attivazioni di uno strato si sovrappone al calcolo di uno, due o tre strati, e
resta così nascosto.

In inferenza lo stesso report descrive una cache di diffusione. Su alcuni
passi, scelti su un insieme di validazione, il modello riusa il risultato
dell’attenzione calcolato a un passo vicino, e calcola la parte incondizionata
della {doc}`guida senza classificatore </ModelliDiffusione/guida>` soltanto a
intervalli di alcuni passi.

`````

## Come entra il testo: cross-attention o flusso unico

Il testo della richiesta arriva al generatore già codificato da un encoder
testuale, sotto forma di una sequenza di token di testo, e per raggiungere i
token del video può seguire due strade.

La prima strada è la **cross-attention**, un’attenzione fra due sequenze
diverse: i token del video forniscono le query, i token del testo le chiavi e i
valori. Ogni token del video stabilisce così quanto peso dare a ciascun token
del testo, mentre il testo non viene mai modificato. Wan {cite}`wan2025wan` e
Movie Gen {cite}`polyak2024movie` hanno uno strato di cross-attention in ogni
blocco, collocato fra la self-attention, cioè l’attenzione dei token del video
fra loro, e il feed-forward.

La seconda strada inserisce i token del testo nella stessa sequenza dei token
del video, come fa l’{doc}`MM-DiT </ModelliDiffusione/diffusion-transformer>`
con le immagini. Testo e video si guardano allora a vicenda, e anche il testo
viene aggiornato strato dopo strato. HunyuanVideo {cite}`kong2024hunyuanvideo`
adotta questa soluzione in due tempi. Nei primi blocchi, detti a **flusso
doppio** (*dual-stream*), testo e video hanno ciascuno i propri pesi, ma
l’attenzione si calcola sulle due sequenze insieme. Nei blocchi successivi,
detti a **flusso unico** (*single-stream*), anche i pesi diventano comuni.
CogVideoX {cite}`yang2025cogvideox` usa pesi comuni fin dal primo blocco.

In tutti questi modelli il passo di diffusione $t$ entra per modulazione, come
nell’adaLN-zero di DiT: una piccola rete, un MLP, trasforma $t$ nelle scale,
negli spostamenti e nelle porte che regolano ogni strato. Wan usa un solo MLP
per tutti i blocchi, invece di uno per blocco. Il costo delle due strade per il
testo e quello delle due scelte per la modulazione si possono calcolare sulle
dimensioni di Wan e di DiT-XL/2.

```python
# coppie di attenzione: il clip di Wan (75.600 token) e 512 token di testo
N, Nt = 75_600, 512
print(f"cross-attention: N x Nt = {N * Nt:,}, "
      f"{N * Nt / N**2:.2%} delle coppie della self-attention")
print(f"flusso unico: (N + Nt)^2 = {(N + Nt)**2:,}, "
      f"{(N + Nt)**2 / N**2 - 1:.2%} di coppie in piu'")

# modulazione dal passo t: uno strato lineare d -> 6d in ogni blocco,
# oppure uno solo condiviso piu' un bias di 6d numeri per blocco
for nome, L, d in (("DiT-XL/2", 28, 1152), ("Wan 1.3B", 30, 1536),
                   ("Wan 14B", 40, 5120)):
    per_blocco = L * 6 * d * d
    condiviso = 6 * d * d + L * 6 * d
    print(f"{nome:9}: un MLP per blocco {per_blocco / 1e9:.2f} miliardi "
          f"di pesi, condiviso {condiviso / 1e6:.1f} milioni")
```

```text
cross-attention: N x Nt = 38,707,200, 0.68% delle coppie della self-attention
flusso unico: (N + Nt)^2 = 5,793,036,544, 1.36% di coppie in piu'
DiT-XL/2 : un MLP per blocco 0.22 miliardi di pesi, condiviso 8.2 milioni
Wan 1.3B : un MLP per blocco 0.42 miliardi di pesi, condiviso 14.4 milioni
Wan 14B  : un MLP per blocco 6.29 miliardi di pesi, condiviso 158.5 milioni
```

Con 512 token di testo contro 75.600 di video, la cross-attention aggiunge lo
0,68% delle coppie della self-attention, e la sequenza comune l’1,36%: la scelta
fra le due strade, quindi, non dipende dal costo. Il costo della modulazione,
invece, è rilevante: nel Wan da 14 miliardi di parametri, un MLP per blocco
richiederebbe 6,29 miliardi di pesi, mentre uno condiviso ne richiede 158,5
milioni.

`````{tab} Elementare

La richiesta scritta del cliente arriva al tavolo già tradotta in una fila di
parole che la rete sa leggere, e può raggiungere le tessere in due modi. Il
primo è appenderla a una bacheca che le tessere consultano a ogni strato: le
tessere guardano la bacheca e si regolano di conseguenza, ma la bacheca non
guarda le tessere e non cambia mai, per quanto lavoro si svolga intorno. Questa
consultazione a senso unico si chiama cross-attention.

Il secondo modo è far sedere le parole della richiesta allo stesso tavolo delle
tessere. Le parole sono poche rispetto alle tessere, e quindi il tavolo si
allunga di poco. Nei primi strati parole e tessere si guardano già a vicenda,
ma ciascun gruppo lavora con i propri strumenti, perché le parole sanno fare
cose che le tessere non sanno fare, e viceversa. In seguito anche gli strumenti
diventano comuni, e per tutti gli strati successivi parole e tessere lavorano
come un gruppo solo. In entrambe le fasi le parole guardano le tessere e ne
vengono modificate: la parola «acquerello» si accorge di che cosa sta
succedendo nel disegno.

In entrambi i modi c’è anche una regia, come nella torre di DiT: una voce
nell'auricolare che a ogni strato comunica a che punto della pulitura si è
arrivati, cioè quanto rumore resta da togliere. Il messaggio viene tradotto
nelle posizioni di sei manopole, tre per lo sguardo fra le tessere e tre per il
lavoro al banco, che regolano con quanta forza arriva il materiale e quanta
parte del lavoro nuovo si aggiunge. In un’organizzazione c’è un traduttore per
ogni strato. In un’altra il traduttore è uno solo per tutti, e ogni strato si
limita ad aggiungere la propria correzione a ciò che il traduttore consegna. La
seconda organizzazione richiede molte meno persone, e conviene impiegare quelle
risparmiate in strati aggiuntivi.

`````

`````{tab} Superiore

Nella cross-attention i token del video $\mathbf{X}$ producono le query, mentre
il testo codificato $\mathbf{c} \in \mathbb{R}^{N_{\text{testo}} \times d}$,
con una riga per ogni token di testo, produce le chiavi e i valori:

$$
\mathbf{X} \leftarrow \mathbf{X} + \mathrm{softmax}\!\left(
\frac{\mathbf{X}\mathbf{W}_Q\,(\mathbf{c}\mathbf{W}_K)^{\top}}{\sqrt{d}}\right)
\mathbf{c}\mathbf{W}_V\,\mathbf{W}_O ,
$$

dove $\mathbf{c}$ resta lo stesso in tutti gli strati. L’informazione procede
quindi in una sola direzione, e il numero dei punteggi è $N \times
N_{\text{testo}}$, cioè lineare in $N$. Wan codifica il testo in 512 token con
umT5, un encoder multilingue e bidirezionale {cite}`wan2025wan`.

Nel flusso doppio di HunyuanVideo ciascuna modalità ha proiezioni, modulazione
e feed-forward propri; secondo il report, in questo modo ognuna impara la
propria modulazione senza interferenze. Nel codice pubblicato, però,
l’attenzione è congiunta, come nell’MM-DiT:

$$
\mathrm{softmax}\!\left(
\frac{[\mathbf{Q}_{\text{vid}};\mathbf{Q}_{\text{txt}}]\,
[\mathbf{K}_{\text{vid}};\mathbf{K}_{\text{txt}}]^{\top}}{\sqrt{d}}
\right)[\mathbf{V}_{\text{vid}};\mathbf{V}_{\text{txt}}],
$$

dove ogni matrice è proiettata con i pesi della propria modalità e
$[\,\cdot\,;\,\cdot\,]$ concatena le righe. Ne segue che anche $\mathbf{c}$
viene aggiornato a ogni blocco. Nel flusso unico anche i pesi sono comuni a
tutta la concatenazione $[\mathbf{X};\mathbf{c}]$. HunyuanVideo ha 20 blocchi a
flusso doppio e 40 a flusso unico, larghezza 3072, feed-forward 12288 e 24
teste da 128 canali {cite}`kong2024hunyuanvideo`. In entrambi i tipi di blocco
il numero dei punteggi è $(N + N_{\text{testo}})^2$, e con le dimensioni di Wan
il testo aggiunge l’1,36% a $N^2$. CogVideoX concatena video e testo con pesi
comuni fin dal primo blocco, e tiene distinte soltanto le layer norm adattive
dei token visivi e di quelli testuali, perché i due spazi possono avere perfino
scale numeriche diverse {cite}`yang2025cogvideox`.

Anche la scelta dell’encoder del testo riguarda l’architettura. Wan ne usa uno
bidirezionale; HunyuanVideo usa invece, al posto di T5, un modello linguistico
multimodale decoder-only, e ne dichiara tre ragioni: l’allineamento fra
immagine e testo che il modello acquisisce con l’addestramento sulle istruzioni
visive, la capacità di descrivere i dettagli e quella di seguire istruzioni di
sistema. Poiché l’attenzione di un decoder è causale, un raffinatore
bidirezionale dei token ne compensa l’effetto. Il token finale di un secondo
encoder del testo, CLIP-Large, entra invece nell'embedding del passo, come
guida globale, e non nella sequenza {cite}`kong2024hunyuanvideo`. Movie Gen
concatena i token di tre encoder: UL2, ByT5 (solo per il testo che deve
comparire scritto nel video) e un MetaCLIP esteso a 256 token. Regola poi la
durata premettendo al prompt la frequenza di campionamento del clip, per
esempio «FPS-16» {cite}`polyak2024movie`.

Per il passo $t$, come in DiT, un MLP predice scala, spostamento e porta di
ciascun sotto-strato, in tutto sei vettori di dimensione $d$. Un MLP per
blocco, cioè uno strato lineare da $d$ a $6d$ in ciascuno degli $L$ blocchi,
richiede $6Ld^2$ pesi: 0,22 miliardi in DiT-XL/2, quasi un terzo dei 675
milioni della rete, 0,42 nel Wan da 1,3 miliardi e 6,29 in quello da 14. In Wan
l'MLP è unico (una SiLU seguita da $\mathrm{Linear}$), e ogni blocco somma alle
sei uscite un proprio bias appreso di $6d$ numeri. Con la condivisione la
modulazione richiede 14,4 milioni di pesi nel modello da 1,3 miliardi e 158,5
milioni in quello da 14, e secondo il report la condivisione toglie circa un
quarto dei parametri: è la quota che si ricava per il modello da 1,3 miliardi,
mentre per quello da 14 gli stessi conti danno circa il 30%.

L’ablazione del report, condotta su un compito da testo a immagine, mostra che
la modulazione per blocco porta il modello da 30 blocchi da 1,3 a 1,7 miliardi
di parametri; la differenza è dell’ordine degli 0,42 miliardi della modulazione
per blocco. A parità di parametri conviene impiegarli per aumentare la
profondità. Con 1,5 miliardi di parametri, 35 blocchi a modulazione condivisa
ottengono una perdita d'addestramento più bassa di quella di 30 blocchi con la
modulazione condivisa solo nella prima metà, e il modello da 1,7 miliardi con
un MLP per blocco non ottiene risultati migliori {cite}`wan2025wan`.

In Wan 2.2 il denoiser si divide in due esperti: uno per i livelli di rumore
alti, che stabilisce l’impostazione generale, e uno per quelli bassi, che
rifinisce i dettagli. Ciascun esperto ha circa 14B parametri, per un totale di
27B, e a ogni passo ne sono attivi 14B {cite}`wan2025wan22`. Si tratta di una
{doc}`mixture of experts </Transformers/mixture-of-experts>` in cui la scelta
dell’esperto dipende dal livello di rumore, tramite una soglia sul rapporto
segnale-rumore, e non dal contenuto del token, a differenza dell’instradamento
dei modelli di linguaggio.

`````

Le due strade per il testo danno risposte diverse a una stessa domanda: se il
testo debba soltanto orientare il video, come nella cross-attention, o debba
anche essere aggiornato dal video strato dopo strato, come nei flussi di
HunyuanVideo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- I primi generatori video aggiungono il tempo a un disegnatore capace di
  disegnare un foglio solo: dopo ogni sua passata, un collaboratore guarda la
  stessa tessera attraverso i fogli, e ogni passata è uno strato. Il
  collaboratore parte con il volume a zero, e quindi all’inizio non cambia
  nulla. Con una manopola, e lasciando il disegnatore com’era, si ritrovano i
  disegni di partenza in qualunque momento.
- Lo svantaggio è che un oggetto che fra due fogli si sposta da una tessera
  all’altra non si vede direttamente: arriva attraverso un’altra tessera,
  mescolato al resto del foglio, e imparare a far passare le cose in questo
  modo è difficile. Per questo si è passati a un tavolo lungo, dove ogni
  tessera guarda tutte le altre.
- Sul tavolo lungo ogni tessera porta un’etichetta con tre campi (foglio, riga
  e colonna), e due tessere si confrontano in base alle loro distanze, non ai
  loro indirizzi.
- Il tavolo lungo ha un costo: con un clip di 81 fotogrammi a 1280×720 le
  strette di mano pesano 3,14 volte il lavoro al banco, e il loro peso cresce
  con la lunghezza del tavolo. Le passate alterne riducono le strette di quasi
  21 volte, ma il lavoro totale soltanto di 2,6 volte.
- La richiesta scritta arriva alle tessere da una bacheca consultata a ogni
  strato, che non cambia mai, oppure da un tavolo condiviso, dove parole e
  tessere si guardano a vicenda e anche le parole vengono modificate.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L’attenzione fattorizzata {cite}`ho2022video` alterna uno strato spaziale (su
  $S$ token, fotogramma per fotogramma) e uno temporale (su $F'$ token, posto
  per posto), con $F'S^2 + SF'^2$ coppie invece di $(F'S)^2$. Se è innestata in
  un modello di immagini con la proiezione d’uscita a zero, all'inizio la rete
  coincide con quel modello {cite}`singer2023makeavideo`. Con gli strati
  spaziali congelati e la fusione $\alpha\mathbf{z} + (1-\alpha)\mathbf{z}'$,
  il valore $\alpha = 1$ restituisce il modello di immagini in qualunque
  momento {cite}`blattmann2023align`.
- Il limite è l’accoppiamento per posto: due token di fotogrammi diversi e di
  posti diversi si raggiungono solo dopo la coppia di strati, attraverso un
  terzo token che li mescola al resto del fotogramma. Nelle ablazioni di
  CogVideoX la versione fattorizzata impara peggio ed è instabile
  {cite}`yang2025cogvideox`.
- L’attenzione 3D piena riunisce gli $N = F'S$ token in un’unica sequenza.
  HunyuanVideo, ad esempio, usa una RoPE a tre componenti (fotogramma, riga,
  colonna) che ruota gruppi di canali separati, in modo che il punteggio
  dipenda solo dalle tre differenze {cite}`kong2024hunyuanvideo`; Movie Gen
  somma invece a ogni strato embedding assoluti appresi.
- Il rapporto fra il costo dell’attenzione e quello del resto dello strato è
  $\rho = N/(2d + d_{\text{ff}})$, che per $d_{\text{ff}} = 4d$ diventa
  $N/(6d)$. Con le dimensioni di Wan 14B, a 75.600 token vale 3,14 (2,54 se si
  conta la cross-attention). L’attenzione fattorizzata riduce le coppie di
  circa $F'$ volte, ma le operazioni del blocco soltanto di 2,63 volte, perché
  il termine lineare resta e anzi cresce.
- Il testo entra per cross-attention (Wan, Movie Gen), a senso unico e con un
  costo lineare in $N$, oppure nella stessa sequenza del video, con
  l'attenzione congiunta fin dal primo blocco: a flusso doppio e poi unico in
  HunyuanVideo, con pesi comuni fin dall'inizio in CogVideoX. Il passo $t$
  entra per modulazione: in Wan un MLP condiviso fra i blocchi, con un bias
  diverso per ogni blocco, toglie circa un quarto dei parametri nel modello da
  1,3 miliardi {cite}`wan2025wan`.
```

`````

Con questi elementi il denoiser è completo: una sequenza di $N$ token in cui
ognuno guarda tutti gli altri, con il testo che entra per cross-attention o
attraverso un flusso comune. Resta da capire come lo si addestra: se ne occupa
la sezione su {doc}`come si insegna il
movimento </GenerazioneVideo/addestrare-e-misurare>`.
