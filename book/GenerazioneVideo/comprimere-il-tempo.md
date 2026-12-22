---
titolo_ricerca: "Autoencoder video: VAE 3D causale e compressione del tempo"
descrizione: "Perché un modello che genera video lavora su un latente compresso
  anche nel tempo: i conti di Wan, la convoluzione causale, il primo
  fotogramma, la cache a blocchi e il compromesso su quanto comprimere
  (LTX-Video)."
---
# Comprimere il tempo: l’autoencoder video

Un generatore di video come Wan produce di solito 81 fotogrammi da 1280×720
pixel. Wan è addestrato su clip a 16 fotogrammi al secondo, una frequenza più
bassa dei 24 del cinema, e a questa frequenza il clip dura circa cinque secondi
{cite}`wan2025wan`. Lavorare direttamente sui pixel è già uno spreco per una
sola immagine, e con il video lo spreco si moltiplica per il numero di
fotogrammi, fino a diventare proibitivo. La soluzione è quella adottata da
{doc}`Stable Diffusion </ModelliDiffusione/stable-diffusion>`: la diffusione,
il procedimento che genera togliendo il rumore un passo alla volta, non lavora
sui pixel ma su un latente, cioè su una versione compressa dell’immagine, molto
più piccola dell’originale. A portare i pixel nel latente e a riportarli
indietro provvede un autoencoder variazionale (VAE), nel quale un encoder
comprime e un decoder ricostruisce {cite}`rombach2022high`. Nel caso del video
il tensore da comprimere ha un asse in più, il tempo, e il VAE deve comprimere
anche quello.

Rispetto al VAE di Stable Diffusion cambiano due cose. La prima è che il
latente ha un asse temporale. Anch’esso è una sequenza di fotogrammi, detti
**fotogrammi latenti** (*latent frames*), più corta della sequenza in pixel, e
ogni fotogramma latente riassume un gruppo di fotogrammi consecutivi. La
seconda è che nei VAE di Wan, HunyuanVideo, CogVideoX e LTX-Video le
convoluzioni lungo il tempo sono causali, cioè guardano soltanto il fotogramma
corrente e quelli precedenti. Di conseguenza un fotogramma latente non dipende
dai fotogrammi che seguono il suo gruppo, a patto che nemmeno gli strati di
normalizzazione mescolino fra loro i fotogrammi.

## Quanti numeri restano: dal clip ai token

Prendiamo come esempio Wan. Il suo VAE riduce di 4 il numero dei fotogrammi e
di 8 ciascun lato dell’immagine; in ogni posizione del latente, al posto dei 3
valori di colore di un pixel, ci sono 16 numeri, detti canali
{cite}`wan2025wan`. Gli 81 fotogrammi diventano così 21 fotogrammi latenti,
perché il primo fotogramma si comprime da solo e gli altri a gruppi di quattro,
e ciascun fotogramma latente è una griglia di 90×160 posizioni. A questo punto
interviene il patchify del
{doc}`Diffusion Transformer </ModelliDiffusione/diffusion-transformer>`, che
raggruppa le posizioni in quadrati di 2×2 e trasforma ciascun quadrato in un
token, cioè in uno dei vettori che il Transformer legge in fila, come le parole
di una frase.

In simboli, il clip ha $F$ fotogrammi di $H \times W$ pixel. Il VAE lo comprime
di un fattore $c_t$ nel tempo e di un fattore $c_s$ in ciascuna dimensione
spaziale, e lo rappresenta con $C$ canali; per Wan $c_t = 4$, $c_s = 8$ e
$C = 16$. Il risultato è una sequenza di $F'$ fotogrammi latenti, ciascuno di
$(H/c_s) \times (W/c_s)$ posizioni. La patch ha lati $p_t$, $p_h$ e $p_w$
rispettivamente nel tempo, in altezza e in larghezza, e in Wan misura
$1 \times 2 \times 2$. Con $p_t = 1$ ogni fotogramma latente produce $S$ token,
e la sequenza che il Transformer elabora ne contiene $N = F'S$. Il codice
svolge il calcolo per Wan e lo ripete per altri due generatori, HunyuanVideo e
Movie Gen.

```python
import math

def conta(F, H, W, ct, cs, C, ph=2, pw=2, primo_a_parte=True):
    """Valori nei pixel, nel latente e token dopo la patch (pt = 1)."""
    if primo_a_parte:
        Fl = 1 + (F - 1) // ct          # primo fotogramma da solo
    else:
        Fl = math.ceil(F / ct)          # gruppi tutti uguali
    pixel = F * H * W * 3
    latente = Fl * (H // cs) * (W // cs) * C
    S = (H // (cs * ph)) * (W // (cs * pw))   # token per fotogramma latente
    return pixel, latente, Fl, S, Fl * S

# Wan: 81 fotogrammi a 1280x720, VAE 4x8x8 con 16 canali, patch 1x2x2
pixel, lat, Fl, S, N = conta(81, 720, 1280, 4, 8, 16)
immagine = 1 * 720 * 1280 * 3
print("immagine 1280x720:", immagine, "valori")
print("clip di 81 fotogrammi:", pixel, "valori")
print("rapporto clip/immagine:", round(pixel / immagine, 1))
print("latente:", Fl, "fotogrammi latenti,", lat, "valori")
print("compressione:", round(pixel / lat, 1), "(senza il +1 sarebbe 48)")
print("token per fotogramma latente S =", S, " token totali N =", N)

# HunyuanVideo: 129 fotogrammi 720x1280, stessi fattori
p, l, Fl, S, N = conta(129, 720, 1280, 4, 8, 16)
print("Hunyuan: F' =", Fl, " S =", S, " N =", N)

# Movie Gen: 256 fotogrammi 768x768, 8x8x8, 16 canali, primo non a parte
p, l, Fl, S, N = conta(256, 768, 768, 8, 8, 16, primo_a_parte=False)
print("Movie Gen: F' =", Fl, " S =", S, " N =", N)
```

```text
immagine 1280x720: 2764800 valori
clip di 81 fotogrammi: 223948800 valori
rapporto clip/immagine: 81.0
latente: 21 fotogrammi latenti, 4838400 valori
compressione: 46.3 (senza il +1 sarebbe 48)
token per fotogramma latente S = 3600  token totali N = 75600
Hunyuan: F' = 33  S = 3600  N = 118800
Movie Gen: F' = 32  S = 2304  N = 73728
```

Un clip di 81 fotogrammi contiene 81 volte i valori di un’immagine, quasi 224
milioni, mentre il latente ne contiene 4.838.400, circa 46 volte meno. Per
capire da dove venga questo fattore basta guardare una sola posizione del
latente. Quella posizione riassume
$c_t \cdot c_s \cdot c_s = 4 \cdot 8 \cdot 8 = 256$ pixel, cioè
$256 \cdot 3 = 768$ valori di colore, con $C = 16$ numeri: il fattore è
$768/16 = 48$. Sull’intero clip il fattore scende a 46,3 perché i fotogrammi
latenti sono $F' = 1 + (F-1)/c_t = 21$ e non $F/c_t = 20{,}25$. Il «+1»
corrisponde al primo fotogramma, che il VAE codifica da solo.

Per la diffusione, però, il numero che conta è un altro: il Transformer lavora
sulla sequenza dei token, e i token sono $N = 75\,600$, cioè 3.600 per
ciascuno dei 21 fotogrammi latenti. La sequenza è dunque ventuno volte più
lunga di quella di una singola immagine alla stessa risoluzione. HunyuanVideo,
con clip di 129 fotogrammi, arriva a 118.800 token. Movie Gen genera clip
ancora più lunghi, ma comprime il tempo di 8 e si ferma a 73.728 token.

`````{tab} Elementare

L’archivista di Stable Diffusion è quello che per ogni quadro scrive una scheda
molto più piccola dell’originale. Questa volta gli arriva un film di 81
fotogrammi. Il suo lavoro è quello di sempre, cioè scrivere schede così
compatte, e insieme così precise, che il copista sappia ridipingere tutto
leggendo soltanto quelle. Il film è fatto di quasi 224 milioni di numeri,
ottantuno volte quelli di una fotografia, e le schede devono contenerne meno di
cinque milioni.

Ogni scheda è una griglia di caselle, e ogni casella riassume con pochi numeri
un quadratino di 8 pixel per lato. Le schede passano poi alla torre, il
Transformer che toglierà il rumore lavorando su di esse. La torre le legge a
tessere di due caselle per lato, e così riceve il film come 75.600 tessere
invece che come milioni di pixel.

La strada più semplice è che l’archivista scriva una scheda per fotogramma,
come ha sempre fatto: ottantuno schede, ciascuna scritta guardando una sola
immagine. Ogni scheda, presa da sola, è ottima: il problema nasce fra una
scheda e la successiva. Il copista ridipinge ogni fotogramma dalla sua scheda,
e un dettaglio come la grana di un muro o il bordo di una foglia può essere
annotato in un modo nella scheda 12 e in un altro nella 13. Né l’archivista né
il copista hanno mai visto insieme due fotogrammi vicini, quindi nessuno dei
due sa che dovrebbero essere coerenti. Quando il film viene proiettato, la
grana del muro sembra brulicare, ed è lo sfarfallio.

Un primo rimedio riguarda soltanto il copista. Lo si manda a scuola a studiare
film invece di fotografie, perché impari a ridipingere i fotogrammi vicini in
modo coerente. Il rimedio funziona, ma le schede restano ottantuno.
[La soluzione completa cambia il lavoro dell’archivista]{.pt-matita}: invece
di una scheda per fotogramma ne scrive una per ogni gruppo di quattro
fotogrammi consecutivi, e su ogni scheda annota sia che cosa contiene la scena
sia come cambia da un fotogramma all’altro del gruppo. Ogni casella copre ora
lo stesso quadratino per quattro fotogrammi di fila, cioè 256 pixel e 768
numeri di colore (rosso, verde e blu per ciascun pixel), e l’archivista li
riassume in 16 numeri, quarantotto volte meno.

Le schede scendono così a ventuno, una per il primo fotogramma, preso da solo,
e una per ciascuno dei venti gruppi che lo seguono. Quando comincia a
lavorare, la torre riceve un film già compresso anche nel tempo. Il copista
legge le schede in ordine e ridipinge un gruppo alla volta, tenendo
sott’occhio i gruppi già dipinti; per questo la grana del muro resta la stessa
da un fotogramma all’altro.

`````

`````{tab} Superiore

Indichiamo con $\mathbf{V} \in \mathbb{R}^{F \times H \times W \times 3}$ il
clip, con $\mathbf{V}_m \in \mathbb{R}^{H \times W \times 3}$ il suo
fotogramma $m$ e con $\mathbf{x}^{i}$, per $i = 1, \dots, F'$, il fotogramma
latente $i$. L’encoder del VAE è la mappa $\mathcal{E}: \mathbb{R}^{F \times H
\times W \times 3} \to \mathbb{R}^{F' \times (H/c_s) \times (W/c_s) \times C}$,
che porta $\mathbf{V}$ nella sequenza $(\mathbf{x}^{1}, \dots,
\mathbf{x}^{F'})$, e il decoder $\mathcal{D}$ ne è un’inversa approssimata. A
meno del primo fotogramma, il fattore di compressione è
$c_t c_s^2 \cdot 3 / C$, che per Wan vale $4 \cdot 64 \cdot 3 / 16 = 48$. Il
valore calcolato sul clip, 46,3, è più basso perché i fotogrammi latenti sono
$F' = 1 + (F-1)/c_t$; si verifica infatti che i 4.838.400 valori del latente
sono $21 \cdot 90 \cdot 160 \cdot 16$.

Per la diffusione, però, la grandezza rilevante è il numero di token
$N = F'S$, con $S = \frac{H}{c_s p_h} \cdot \frac{W}{c_s p_w}$, perché
l’attenzione piena costa $O(N^2)$. A 75.600 token il costo dell’attenzione
supera già quello di tutto il resto dello strato (il calcolo è nella sezione
sull’{doc}`attenzione nello spazio e nel
tempo </GenerazioneVideo/spazio-e-tempo>`).

I parametri degli altri due generatori sono presi dai rispettivi report.
HunyuanVideo ha gli stessi fattori di Wan e arriva a 129 fotogrammi a 1280×720
{cite}`kong2024hunyuanvideo`; la sua patch, $1 \times 2 \times 2$, compare
nella tabella di confronto di LTX-Video {cite}`hacohen2024ltx`. Movie Gen
comprime di 8 su ogni asse, genera fino a 256 fotogrammi a 768×768 con la
stessa patch e non tratta a parte il primo fotogramma. Ne segue che ha
$\lceil F/8 \rceil = 32$ fotogrammi latenti e 73.728 token, il «circa 73K» del
suo report {cite}`polyak2024movie`.

Applicare un VAE di immagini un fotogramma alla volta non basta. Il suo encoder
e il suo decoder, addestrati su immagini singole, non hanno alcuno strato che
scambi informazione fra i fotogrammi, e la loro funzione di perdita non ha
alcun termine che leghi le ricostruzioni di due fotogrammi vicini. Ogni
ricostruzione $\mathcal{D}(\mathcal{E}(\mathbf{V}_m))$ è quindi accettabile
presa da sola, ma i suoi scarti, invisibili sul singolo fotogramma, in sequenza
diventano sfarfallio. Blattmann e colleghi osservano il fenomeno
nell’autoencoder di un modello di diffusione latente addestrato soltanto su
immagini, e lo correggono intervenendo sul solo decoder: vi aggiungono strati
temporali, li affinano su video contro un discriminatore 3D e lasciano
l’encoder invariato {cite}`blattmann2023align`.

[I generatori successivi rendono tridimensionale tutto l’autoencoder, encoder
compreso]{.pt-matita}. HunyuanVideo lo addestra da zero con una perdita che è
la somma pesata dell’errore assoluto di ricostruzione, della distanza
percettiva LPIPS, di un termine avversario e della regolarizzazione KL del
VAE, cioè $\mathcal{L}_1 + 0{,}1\, \mathcal{L}_{\text{LPIPS}} +
0{,}05\,\mathcal{L}_{\text{adv}} + 10^{-6}\, \mathcal{L}_{\text{KL}}$. Per
ricostruire meglio i movimenti rapidi, campiona inoltre i fotogrammi dei clip
di addestramento a un intervallo scelto a caso fra 1 e 8
{cite}`kong2024hunyuanvideo`. Wan, invece, parte da un VAE 2D su immagini, lo
estende a 3D causale e lo affina con un discriminatore 3D {cite}`wan2025wan`.
Nell’ablazione di CogVideoX, che confronta un VAE 2D e uno 3D usando come
misura dello sfarfallio la differenza $L_1$ fra fotogrammi adiacenti, la
scelta cade sul secondo {cite}`yang2025cogvideox`.

`````

## La convoluzione causale e il primo fotogramma

Il VAE 3D, cioè quello che comprime insieme spazio e tempo, diventa adatto sia
alle immagini sia ai video grazie a due scelte. La prima è la **convoluzione
causale** (*causal convolution*) nel tempo. Una convoluzione temporale fa
scorrere lungo l’asse dei fotogrammi un filtro che, in ogni posizione, combina
con pesi appresi il fotogramma corrente e alcuni fotogrammi vicini, come fanno
nello spazio le {doc}`reti convoluzionali </DeepLearning/reti-convoluzionali>`.
La convoluzione si dice causale quando i vicini che il filtro combina sono
soltanto quelli che vengono prima.

MAGVIT-v2 usa la convoluzione causale per codificare immagini e video con lo
stesso modello {cite}`yu2024language`, e CogVideoX, HunyuanVideo, Wan e
LTX-Video la adottano con piccole varianti
{cite}`yang2025cogvideox,kong2024hunyuanvideo,wan2025wan,hacohen2024ltx`. Con
questa convoluzione un fotogramma latente dipende soltanto dai fotogrammi del
proprio gruppo e da quelli che lo precedono. La seconda scelta discende dalla
prima: poiché davanti al primo fotogramma non c’è nulla da guardare, lo si
codifica da solo, e i successivi a gruppi di $c_t$, per cui
$F' = 1 + (F-1)/c_t$.

```{figure} ../figures/video-vae-causale.svg
:name: fig-video-vae-causale
:alt: "Schema dell'encoder di un autoencoder video causale. In alto, una striscia di 81 fotogrammi: il primo è isolato e disegnato in terracotta, i successivi sono raggruppati a quattro a quattro in teal (da 2 a 5, da 6 a 9, da 10 a 13, fino a quello da 78 a 81), con dei puntini al posto dei gruppi intermedi. Sulla destra, fra le due righe, l'etichetta encoder causale in t. In basso, la sequenza dei 21 fotogrammi latenti: una linea terracotta porta il primo fotogramma, da solo, nel primo latente, e da ogni gruppo di quattro fotogrammi una linea teal porta al latente corrispondente. Una freccia sotto i latenti indica che il tempo scorre da sinistra a destra, e la scritta accanto precisa che ogni latente dipende dal proprio gruppo e da ciò che lo precede, mai da ciò che segue. Sotto, il conto: F primo uguale 1 più F meno 1 diviso c t, cioè 1 più 80 diviso 4, uguale 21."
:width: 100%

Gli 81 fotogrammi di un clip di Wan. Il primo, da solo, dà il primo fotogramma
latente; ciascuno dei venti gruppi successivi, di quattro fotogrammi, dà uno dei
venti seguenti, per un totale di 21. Il tempo scorre da sinistra a destra.
```

La {numref}`fig-video-vae-causale` mostra il calcolo per Wan, con 81
fotogrammi in ingresso e 21 fotogrammi latenti in uscita.

`````{tab} Elementare

L’archivista lavora in una sala di proiezione, e il regolamento gli impone di
scrivere ogni scheda soltanto con ciò che è già passato sullo schermo, mai con
ciò che deve ancora arrivare. Una scheda copre quattro fotogrammi, e
l’archivista la scrive appena il quarto è sparito dallo schermo, senza
aspettare il quinto. Per questo una scheda già scritta non cambia più,
qualunque cosa succeda nel film dopo di lei.

Resta il problema dell’inizio. Prima del primo fotogramma c’è solo buio, e la
prima scheda, che come tutte le altre guarda all’indietro, trova un solo
fotogramma vero, preceduto dal nero. In pratica descrive il primo fotogramma
da solo, e i gruppi di quattro cominciano dal secondo. Con 81 fotogrammi i
conti tornano: un fotogramma isolato, poi venti gruppi.
[Un film di uno più un multiplo di quattro fotogrammi dà sempre una scheda in
più dei suoi gruppi]{.pt-matita}: da 81 fotogrammi escono 21 schede, e non le
20,25 di una divisione per quattro.

Una fotografia è un film di un fotogramma solo, e per lei l’archivista scrive
soltanto la prima scheda, identica a quella con cui comincerebbe un film. In
questo modo lo stesso archivista e lo stesso copista lavorano sia sulle
fotografie sia sui film, e le loro schede stanno nello stesso archivio.

Il regolamento ha però due svantaggi. Il primo è che i conti tornano solo per
film di uno più un multiplo di quattro fotogrammi. A un film di otto
fotogrammi ne avanzerebbero in fondo tre, senza un gruppo e senza una scheda,
e per questo i film entrano nell’archivio già tagliati alla misura giusta. Il
secondo svantaggio è che la prima scheda è di natura diversa dalle altre,
perché descrive una fotografia, mentre tutte le altre descrivono quattro
fotogrammi di movimento.

Finché la torre lavora sul film intero, con la prima scheda sempre sott’occhio,
la differenza non ha conseguenze. Ne ha invece quando la torre genera il film
una scheda dopo l’altra, guardando soltanto le ultime, e prosegue così a lungo
che la prima scheda esce dal suo campo visivo. In quel caso il film sfarfalla,
e il rimedio è il tema della {doc}`generazione in tempo
reale </GenerazioneVideo/generare-mentre-scorre>`.

`````

`````{tab} Superiore

**Definizione.** Una convoluzione temporale è causale quando la sua uscita in
ogni istante dipende soltanto dall’ingresso in quell’istante e negli istanti
precedenti. Con un kernel di lunghezza $k_t$ la causalità si ottiene
aggiungendo $k_t - 1$ fotogrammi nulli prima dell’ingresso e nessuno dopo
{cite}`yu2024language`. Consideriamo il modello più semplice, una sola
convoluzione con kernel e passo entrambi uguali a $c_t$. In questo caso il
fotogramma latente $i$, per $i = 1, \dots, F'$, è

$$
\mathbf{x}^{i} = \sum_{j=0}^{c_t - 1} \mathbf{W}_j\,
\mathbf{V}_{(i-1)c_t + 1 - j},
\qquad \mathbf{V}_m = \mathbf{0} \ \text{ per } m \le 0,
$$

dove $\mathbf{W}_j$ sono i pesi del kernel, matrici che agiscono sui canali (la
parte spaziale è omessa). Per $i = 1$ la somma contiene un solo fotogramma
vero, $\mathbf{V}_1$, e $c_t - 1$ zeri; per $i \ge 2$ contiene i fotogrammi da
$(i-2)c_t + 2$ a $(i-1)c_t + 1$. Ne segue che $\mathbf{x}^{i}$ non dipende da
alcun $\mathbf{V}_m$ con $m > (i-1)c_t + 1$. La proprietà si conserva nella
composizione di strati causali, e i VAE reali ne impilano molti. In Wan gli
strati sono convoluzioni causali con kernel 3 e passo 1, mentre il
sottocampionamento temporale ha passo 2 e si ripete due volte, per arrivare a
$c_t = 4$ {cite}`wan2025wan`.

Il numero di uscite è $F' = \lfloor (F-1)/c_t \rfloor + 1$, e tutti i
fotogrammi entrano in un gruppo soltanto se $F \equiv 1 \pmod{c_t}$; in caso
contrario restano fuori gli ultimi $(F-1) \bmod c_t$ fotogrammi. Quando
$F \equiv 1 \pmod{c_t}$ si ha $F' = 1 + (F-1)/c_t$. È la regola di MAGVIT-v2,
secondo la quale un sottocampionamento temporale di passo $c_t$ porta
$1 + c_t$ fotogrammi in 2, $1 + 2c_t$ in 3, e così via {cite}`yu2024language`;
con $F = 81$ e $c_t = 4$ si ottiene $F' = 21$. Anche i report di Wan e di
HunyuanVideo esprimono il latente come una sequenza di $1 + (F-1)/c_t$
fotogrammi, e presuppongono quindi che $F - 1$ sia multiplo di $c_t$
{cite}`wan2025wan,kong2024hunyuanvideo`.

Il primo fotogramma, codificato senza riferimento ad alcun altro fotogramma,
attraversa l’encoder nello stesso modo di un’immagine, che è un video con $F =
1$ e $F' = 1$. Per questa ragione immagini e video condividono lo stesso spazio
latente {cite}`yu2024language`. In Wan il primo fotogramma è compresso solo
nello spazio {cite}`wan2025wan`, e anche in LTX-Video costituisce un fotogramma
latente a parte {cite}`hacohen2024ltx`.

Lo svantaggio di questa scelta è che il primo fotogramma latente ha
statistiche diverse dagli altri, perché codifica una sola immagine senza
compressione temporale. Huang e colleghi osservano che nella generazione in
streaming, quando il primo fotogramma latente esce dalla finestra della KV cache,
questa differenza produce un forte sfarfallio {cite}`huang2025self`. I rimedi
sono descritti nella sezione sulla {doc}`generazione in
tempo reale </GenerazioneVideo/generare-mentre-scorre>`.

Non tutti i VAE video sono causali. Quello di Movie Gen usa convoluzioni
temporali con padding simmetrico e comprime di 8 anche il primo fotogramma.
Ottiene quindi $\lceil F/8 \rceil$ fotogrammi latenti, e il decoder scarta gli
$8 \lceil F/8 \rceil - F$ fotogrammi in eccesso. Anche in Movie Gen
un’immagine è un video di un fotogramma {cite}`polyak2024movie`.

`````

Per vedere la causalità all’opera basta una prova su 9 fotogrammi con
$c_t = 4$. Il filtro della convoluzione temporale guarda 4 fotogrammi alla
volta e avanza di 4 (kernel e passo sono uguali a 4). Il padding, cioè i
fotogrammi nulli aggiunti al bordo, sta soltanto davanti: sono tre, prima del
primo fotogramma. Per ogni latente si cerca poi da quali
fotogrammi dipende, alterando i fotogrammi uno alla volta e controllando se il
latente cambia.

```python
import numpy as np

rng = np.random.default_rng(0)

def conv_causale(x, k, s):
    """Convoluzione temporale causale con kernel k e passo s.
    x ha forma (F, ...): si aggiungono k-1 fotogrammi nulli solo prima."""
    pad = np.zeros((k - 1,) + x.shape[1:])
    xp = np.concatenate([pad, x])
    w = np.arange(1, k + 1, dtype=float)       # pesi fissi, solo per la prova
    n_out = (len(xp) - k) // s + 1
    return np.stack([sum(w[j] * xp[i * s + j] for j in range(k))
                     for i in range(n_out)])

ct = 4
F = 9
x = rng.normal(size=(F, 3))                    # 9 fotogrammi, 3 numeri ciascuno
z = conv_causale(x, k=ct, s=ct)
print("fotogrammi:", F, "-> latenti:", len(z),
      " (1 + 8/4 =", 1 + (F - 1) // ct, ")")

# da quali fotogrammi dipende ogni latente? Si altera un fotogramma alla volta
# (nella stampa i fotogrammi e i latenti sono numerati da 1).
for i in range(len(z)):
    dip = []
    for f in range(F):
        z_alt = conv_causale(x + np.eye(F)[f][:, None], ct, ct)
        if not np.allclose(z_alt[i], z[i]):
            dip.append(f)
    print("latente", i + 1, "dipende dai fotogrammi", [f + 1 for f in dip])

# prova diretta: alterando i fotogrammi dal sesto in poi
# i primi due latenti non cambiano
y = x.copy()
y[5:] += 10.0
zy = conv_causale(y, ct, ct)
print("primi due latenti invariati:", np.array_equal(z[:2], zy[:2]),
      "| terzo cambiato:", not np.array_equal(z[2], zy[2]))

# un'immagine e' un video di un fotogramma
print("F = 1 ->", len(conv_causale(x[:1], ct, ct)), "latente")

# lunghezze che non sono 1 piu' un multiplo di 4: l'ultimo fotogramma coperto
for F2 in (9, 8, 10):
    n = len(conv_causale(rng.normal(size=(F2, 1)), ct, ct))
    print("F =", F2, "-> latenti:", n, " ultimo fotogramma coperto:",
          (n - 1) * ct + 1, "su", F2)
```

```text
fotogrammi: 9 -> latenti: 3  (1 + 8/4 = 3 )
latente 1 dipende dai fotogrammi [1]
latente 2 dipende dai fotogrammi [2, 3, 4, 5]
latente 3 dipende dai fotogrammi [6, 7, 8, 9]
primi due latenti invariati: True | terzo cambiato: True
F = 1 -> 1 latente
F = 9 -> latenti: 3  ultimo fotogramma coperto: 9 su 9
F = 8 -> latenti: 2  ultimo fotogramma coperto: 5 su 8
F = 10 -> latenti: 3  ultimo fotogramma coperto: 9 su 10
```

I 9 fotogrammi danno $1 + 8/4 = 3$ latenti. Il primo latente dipende dal solo
fotogramma 1, il secondo dai fotogrammi da 2 a 5 e il terzo da quelli da 6 a 9.
La prova diretta lo conferma: alterando tutti i fotogrammi successivi al
quinto, i primi due latenti restano identici e il terzo cambia. Una singola
immagine, cioè un video di un fotogramma, produce un solo latente. Infine,
nella convoluzione della prova, le lunghezze che non sono uno più un multiplo
di quattro lasciano fuori l’ultimo tratto del clip. Con 8 fotogrammi l’ultimo
fotogramma coperto è il quinto, e i fotogrammi 6, 7 e 8 non entrano in alcun
latente.

## Video lunghi: la cache delle feature

La causalità ha un secondo vantaggio, che Wan sfrutta per i video lunghi. Il
suo VAE elabora il clip a blocchi, uno dopo l’altro, e da un blocco al
successivo trasmette soltanto la parte di passato che le convoluzioni causali
richiedono, cioè i valori intermedi, o feature, degli ultimi fotogrammi del
blocco precedente. Questi valori formano la **cache delle feature** (*feature
cache*) {cite}`wan2025wan`. Supponiamo che ogni strato sia causale, che le
normalizzazioni non mescolino fotogrammi diversi e che i blocchi siano tagliati
come i gruppi del latente, il primo di un fotogramma e gli altri di quattro.
Allora il risultato calcolato a blocchi coincide con quello calcolato sul clip
intero, e la memoria occupata dalla cache non cresce con la durata del video.
Gli autori ne concludono che l’inferenza resta stabile per video di lunghezza
arbitraria.

Lo scopo è lo stesso della {doc}`KV cache dei modelli di
linguaggio </Transformers/llm>`, cioè non ricalcolare ciò che il passato ha già
determinato. Le due cache differiscono però in ciò che conservano. La KV cache
tiene, per ogni token già generato, i vettori che l’attenzione ha calcolato per
quel token (le sue chiavi e i suoi valori), e quindi cresce con la sequenza; la
cache delle feature tiene soltanto quelle degli ultimi fotogrammi che ogni
kernel vede.

`````{tab} Elementare

Il film è troppo lungo per stare tutto sul tavolo, e arriva diviso in bobine.
L’archivista, poi, non scrive le schede di getto: prima prende un appunto per
ogni fotogramma, guardando quel fotogramma e i due che lo precedono, e solo
dopo compone le schede a partire dagli appunti.

Le bobine passano sul tavolo una alla volta. Prima di cominciarne una nuova,
l’archivista ricopia su un foglietto di riporto gli ultimi due fotogrammi della
bobina precedente, perché servono ai primi appunti della nuova. Grazie al
foglietto, ogni appunto, e quindi ogni scheda, esce identico a quello che
l’archivista avrebbe scritto se il film non fosse mai stato tagliato.

La prima bobina non ha nessuna bobina prima di sé, e il suo foglietto di
riporto contiene due fotogrammi neri, cioè il buio che precede l’inizio del
film. Le bobine, inoltre, sono tagliate come le schede, in modo che ciascuna
ne produca esattamente una. La prima contiene un solo fotogramma, ognuna delle
altre ne contiene quattro. Se una bobina fosse tagliata a metà di un gruppo,
una scheda resterebbe divisa fra due bobine, e il foglietto non basterebbe a
ricomporla.

[Tagliare il film in bobine non cambia nessuna scheda]{.pt-matita}, e sul
tavolo non ci sono mai più di una bobina e due fotogrammi di riporto, per
quanto lungo sia il film. Il metodo funziona perché l’archivista non guarda
avanti. Se potesse vedere anche i fotogrammi della bobina successiva, il
foglietto non basterebbe, perché per scrivere l’ultima scheda di una bobina
servirebbe già la bobina dopo, e il taglio cambierebbe le schede. Per la
stessa ragione l’archivista non può regolare la mano sull’intero film, ad
esempio calcando di più la penna se il film nel complesso è scuro: anche
questo vorrebbe dire dare un’occhiata al finale.

Un archivista che guarda avanti, come quello di Movie Gen, deve rimediare in un
altro modo. Divide il film in bobine di trentadue fotogrammi e scrive le schede
di ciascuna senza guardare le altre. Il copista, poi, ridipinge bobine che si
sovrappongono per sedici fotogrammi, e nella parte in comune le sfuma l'una
nell'altra perché i tagli non si vedano.

`````

`````{tab} Superiore

Wan divide il clip di $F$ fotogrammi in $F' = 1 + (F-1)/4$ blocchi, tanti
quanti i fotogrammi latenti: il primo blocco contiene un solo fotogramma, gli
altri quattro {cite}`wan2025wan`. Una convoluzione causale con kernel 3 e passo
1 richiede, per ogni uscita, il fotogramma corrente e i due precedenti; per
questo, fra un blocco e il successivo, si conservano le feature degli ultimi
due fotogrammi del blocco già elaborato. Per il primo blocco il ruolo della
cache è svolto da due fotogrammi fittizi a zero, cioè dallo stesso padding
della versione su clip intero. Nel sottocampionamento temporale, che ha passo
2, la cache è di un fotogramma.

In generale, uno strato causale con kernel $k_t$ e passo 1 ha bisogno, per ogni
uscita, dei $k_t - 1$ fotogrammi che precedono quello corrente. Con una cache
di questa lunghezza l’uscita calcolata a blocchi coincide con quella calcolata
sul clip intero, e la prova con kernel 3 su nove fotogrammi lo verifica in un
caso particolare. Se la cache ha lunghezza fissa, gli strati di
sottocampionamento impongono una condizione ulteriore: i confini dei blocchi
devono cadere sulla griglia del loro passo, così che ogni blocco produca un
numero intero di uscite, nelle stesse posizioni del calcolo sul clip intero.
I blocchi di Wan rispettano questa condizione per costruzione, poiché ciascuno
produce esattamente un fotogramma latente. [La memoria della cache dipende
quindi dai kernel degli strati e non dalla durata del clip]{.pt-matita}.

Resta una condizione sugli strati di normalizzazione, che non devono mescolare
i fotogrammi. Wan sostituisce tutte le GroupNorm con RMSNorm proprio per
conservare la causalità temporale, ed è questa modifica a rendere possibile la
cache {cite}`wan2025wan`. Il motivo sta nella definizione della GroupNorm, che
su un tensore video calcola media e varianza di ogni gruppo di canali su tutte
le posizioni, fotogrammi compresi. L’uscita su un fotogramma dipenderebbe
quindi anche dai fotogrammi successivi, e con l’elaborazione a blocchi le
statistiche cambierebbero da un blocco all’altro.

Un VAE non causale non ha questa garanzia: se lo si applica a blocchi, vicino
ai confini il risultato è diverso da quello sul clip intero. Movie Gen elabora
i video lunghi in segmenti di 32 fotogrammi (4 fotogrammi latenti).
Nell’encoder accosta i segmenti senza sovrapposizione; nel decoder li
sovrappone per 16 fotogrammi e fonde linearmente i fotogrammi in comune, per
eliminare gli artefatti ai bordi dei segmenti {cite}`polyak2024movie`.

`````

Una prova sul caso più semplice confronta l’uscita calcolata a blocchi con
quella calcolata sul clip intero, con un kernel di lunghezza 3 applicato a 9
fotogrammi divisi in blocchi di 1, 4 e 4.

```python
import numpy as np

rng = np.random.default_rng(1)
w = [0.5, 0.3, 0.2]                       # kernel temporale di lunghezza 3

def passo(finestra):
    """Un valore di uscita da tre fotogrammi, in un ordine fissato."""
    return w[0] * finestra[0] + w[1] * finestra[1] + w[2] * finestra[2]

def tutto_insieme(x):
    xp = [0.0, 0.0] + list(x)             # due fotogrammi nulli solo prima
    return [passo(xp[i:i + 3]) for i in range(len(x))]

def a_blocchi(x, dimensioni):
    cache = [0.0, 0.0]                    # primo blocco: due fotogrammi nulli
    uscita, inizio = [], 0
    for d in dimensioni:                  # un blocco, un fotogramma latente
        blocco = list(x[inizio:inizio + d])
        xp = cache + blocco
        uscita += [passo(xp[i:i + 3]) for i in range(len(blocco))]
        cache = xp[-2:]                   # si conservano gli ultimi due
        inizio += d
    return uscita, cache

F = 9
x = rng.normal(size=F)
dimensioni = [1] + [4] * ((F - 1) // 4)   # 1 + 8/4 = 3 blocchi: 1, 4, 4
print("blocchi:", dimensioni)
a = tutto_insieme(x)
b, cache = a_blocchi(x, dimensioni)
print("uscite identiche:", a == b)
print("fotogrammi tenuti dalla cache:", len(cache), "(contro", F, "del clip)")
```

```text
blocchi: [1, 4, 4]
uscite identiche: True
fotogrammi tenuti dalla cache: 2 (contro 9 del clip)
```

Le due uscite coincidono, e da un blocco al successivo passano soltanto 2
fotogrammi, contro i 9 del clip intero.

## Quanto comprimere: il compromesso fra token e dettagli

Il fattore di compressione totale è il rapporto fra il numero di valori nei
pixel e il numero di valori nel latente, e vale $c_t c_s^2 \cdot 3 / C$. La
tabella raccoglie i fattori dichiarati da CogVideoX {cite}`yang2025cogvideox`,
HunyuanVideo {cite}`kong2024hunyuanvideo`, Wan {cite}`wan2025wan`, Movie Gen
{cite}`polyak2024movie` e LTX-Video {cite}`hacohen2024ltx`.

| VAE | $c_t \times c_s \times c_s$ | $C$ | compressione totale |
|---|---|---|---|
| CogVideoX | $4 \times 8 \times 8$ | 16 | 48 |
| HunyuanVideo | $4 \times 8 \times 8$ | 16 | 48 |
| Wan 2.1 | $4 \times 8 \times 8$ | 16 | 48 |
| Movie Gen | $8 \times 8 \times 8$ | 16 | 96 |
| LTX-Video | $8 \times 32 \times 32$ | 128 | 192 |

LTX-Video comprime quattro volte più di Wan, e ci riesce spostando il patchify
dentro il VAE. Negli altri modelli il VAE ha $c_s = 8$ e il Transformer applica
un patchify di lato 2, per cui ogni token copre 16 pixel per lato. LTX-Video,
invece, comprime già nel VAE 32 pixel per lato e non usa alcun patchify.

La prova calcola, per ogni modello, il fattore di compressione e il numero di
pixel che un token riassume, $c_t c_s^2\, p_t p_h p_w$. Poi confronta
LTX-Video e il VAE di Wan sugli stessi 121 fotogrammi a 768×512.

```python
# (nome, ct, cs, canali, patch p_t, p_h, p_w)
vae = [
    ("HunyuanVideo", 4,  8,  16, 1, 2, 2),
    ("Wan 2.1",     4,  8,  16, 1, 2, 2),
    ("Movie Gen",   8,  8,  16, 1, 2, 2),
    ("LTX-Video",   8, 32, 128, 1, 1, 1),
]
print("modello       fattore  pixel per token")
for nome, ct, cs, C, pt, ph, pw in vae:
    fattore = ct * cs * cs * 3 / C            # valori pixel / valori latente
    pixel_per_token = ct * cs * cs * pt * ph * pw
    print(f"{nome:13s} {fattore:6.0f}  {pixel_per_token:8d}")

# lo stesso clip, 768x512 con 121 fotogrammi: LTX contro il VAE di Wan
F, H, W = 121, 512, 768
Fl_ltx = 1 + (F - 1) // 8
S_ltx = (H // 32) * (W // 32)
Fl_wan = 1 + (F - 1) // 4
S_wan = (H // 16) * (W // 16)                  # VAE 8x8 e patch 2x2
N_ltx, N_wan = Fl_ltx * S_ltx, Fl_wan * S_wan
print("LTX-Video:", Fl_ltx, "latenti x", S_ltx, "=", N_ltx, "token")
print("VAE di Wan:", Fl_wan, "latenti x", S_wan, "=", N_wan, "token")
print("rapporto fra i token:", round(N_wan / N_ltx, 2))
# costo relativo dell'attenzione piena: cresce come N^2
print("rapporto fra i costi di attenzione:", round((N_wan / N_ltx) ** 2))
```

```text
modello       fattore  pixel per token
HunyuanVideo      48      1024
Wan 2.1           48      1024
Movie Gen         96      2048
LTX-Video        192      8192
LTX-Video: 16 latenti x 384 = 6144 token
VAE di Wan: 31 latenti x 1536 = 47616 token
rapporto fra i token: 7.75
rapporto fra i costi di attenzione: 60
```

`````{tab} Elementare

L’archivista prova ora un modo di comprimere ancora di più. Finora ogni
scheda copriva quattro fotogrammi e ogni casella della scheda un quadratino di
8 pixel di lato, e la torre tagliava poi la scheda in tessere da due caselle
per lato, cioè da 16 pixel. Nella versione più compressa ogni
casella è già una tessera, perché copre 32 pixel di lato e otto fotogrammi, e
invece di 16 numeri ne contiene 128. Con l’esercizio l’archivista impara a non
sprecarli, cioè a non scrivere la stessa informazione in due numeri diversi.

Il taglio in tessere che faceva la torre, invece, non eliminava nessuna
ripetizione: una tessera di due caselle per lato contiene gli stessi 64 numeri
che le sue quattro caselle contenevano già, soltanto messi in fila, e se due di
quei numeri dicevano la stessa cosa continuano a dirla.

Con questa compressione un film di 121 fotogrammi a 768×512 diventa sedici
schede da 384 caselle, cioè 6.144 tessere. Con le schede di prima le tessere
sarebbero 47.616, quasi otto volte di più. Poiché nella torre ogni tessera si
confronta con tutte le altre, il numero di confronti diventa circa sessanta
volte più piccolo, più o meno otto per otto.

Il guadagno ha però un rovescio, che ricade sul copista: [una scheda così
compatta non ha posto per la grana del muro o per il bordo di una
foglia]{.pt-matita}, e qualcuno deve inventare quei dettagli minuti. LTX-Video
affida questo compito al copista, che impara a ricevere la scheda quando
contiene ancora un velo di disturbo e a ridipingere il quadro ripulendolo
un'ultima volta, cioè aggiungendo lui stesso i dettagli. Un dettaglio inventato
in questo modo è verosimile ma, poiché sulla scheda non c’era, non è detto che
coincida con quello dell’originale.

C’è poi un limite oltre il quale il lavoro non riesce più, e dove si trovi lo
si scopre soltanto provando. In una prova con caselle da 16 pixel di lato per
otto fotogrammi, archivista e copista hanno faticato a imparare anche con 128
numeri per casella. LTX-Video comprime ancora di più, e ci riesce cambiando il
modo in cui li addestra e lasciando al copista l’ultima pulizia.

`````

`````{tab} Superiore

Il numero di pixel che un token riassume è $c_t c_s^2\, p_t p_h p_w$, e vale
1024 per HunyuanVideo e per Wan, 2048 per Movie Gen e 8192 per LTX-Video, che
raggiunge questo valore senza patchify. Gli autori di LTX-Video ottengono la
compressione $8 \times 32 \times 32$ con 128 canali spostando il patchify
dall’ingresso del Transformer a quello del VAE e introducendo nuove funzioni di
perdita {cite}`hacohen2024ltx`. La ridondanza fra i canali, che gli autori
misurano con una PCA, diminuisce durante l’addestramento; il patchify ingenuo
dei latenti, osservano, non contribuisce invece a ridurla. Né potrebbe farlo,
perché riordina valori già calcolati senza ricalcolarli: una patch
$2 \times 2$ di un latente a 16 canali è un vettore con gli stessi 64 valori
che il latente conteneva già.

Sullo stesso clip di 121 fotogrammi a 768×512, LTX-Video produce
$1 + 120/8 = 16$ fotogrammi latenti da 384 token, 6.144 in tutto, mentre il
VAE di Wan con patch $1 \times 2 \times 2$ ne produce 31 da 1.536 token, cioè
47.616, 7,75 volte di più. Poiché l’attenzione piena costa $O(N^2)$, il suo
termine nel costo complessivo si riduce di circa 60 volte.

[Una compressione così spinta sacrifica i dettagli]{.pt-matita}: a questo
livello quelli fini non stanno più nel latente e vanno generati. Il
decoder di LTX-Video è addestrato a trasformare latenti ancora rumorosi
direttamente in un video $\hat{\mathbf{V}}$ di pixel puliti,
$\hat{\mathbf{V}} = \mathcal{D}(\mathbf{x}_t, t)$. Qui
$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\boldsymbol{\epsilon}$ è il latente
rumoroso e $t$ è compreso fra 0 e 0,2 (LTX-Video usa $t = 1$ per il rumore
puro) {cite}`hacohen2024ltx`. Il decoder esegue così l’ultimo passo di
denoising, e questa soluzione è l’alternativa a un modello di upsampling
separato, come quello da 7 miliardi di parametri di Movie Gen
{cite}`polyak2024movie`.

Il limite oltre il quale la compressione non funziona più si determina
sperimentalmente. L’ablazione di CogVideoX confronta VAE da
$4 \times 8 \times 8$ con 8, 16 e 32 canali, uno da $8 \times 8 \times 8$ con
32 e uno da $8 \times 16 \times 16$ con 128. Gli autori osservano che con la
compressione più spinta la convergenza del modello diventa estremamente
difficile, anche aumentando i canali, e scelgono $4 \times 8 \times 8$ con 16
canali {cite}`yang2025cogvideox`. LTX-Video comprime il doppio di quella
variante in ciascuna dimensione spaziale, con lo stesso numero di canali, e ci
riesce grazie al patchify spostato nel VAE, alle nuove funzioni di perdita e al
decoder che genera i dettagli.

`````

Le versioni successive di due di queste famiglie, Wan 2.2 nella variante
TI2V-5B e HunyuanVideo 1.5, proseguono nella stessa direzione: il loro VAE
comprime di 16 in ciascuna dimensione spaziale, il doppio di Wan 2.1
{cite}`wan2025wan22,wu2025hunyuanvideo`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Prima di far lavorare la torre su un film bisogna comprimerlo: invece di una
  scheda per fotogramma, l’archivista ne scrive una per ogni gruppo di quattro
  fotogrammi, e 81 fotogrammi diventano ventuno schede, poi 75.600 tessere.
  Con una scheda per fotogramma la grana del muro sfarfalla, perché nessuno ha
  mai visto insieme due fotogrammi vicini.
- L’archivista scrive ogni scheda soltanto con ciò che è già passato sullo
  schermo, mai con ciò che arriva dopo. La prima scheda descrive il primo
  fotogramma da solo: per questo una fotografia si tratta come un film di un
  fotogramma, e i conti tornano per film di uno più un multiplo di quattro
  fotogrammi. La prima scheda, però, descrive una fotografia e non un
  movimento, e quando la torre genera il film a pezzi e la perde di vista, il
  film sfarfalla.
- Con un foglietto di riporto di due fotogrammi, un film lungo si elabora a
  bobine senza che nessuna scheda cambi, e sul tavolo non c’è mai più di una
  bobina. Il metodo funziona perché l’archivista non guarda avanti e le bobine
  sono tagliate come le schede.
- Comprimere ancora di più, fino a caselle da 32 pixel per otto fotogrammi,
  riduce le tessere di quasi otto volte e i confronti fra tessere di circa
  sessanta, ma lascia al copista il compito di inventare i dettagli minuti.
  Oltre un certo punto, per archivista e copista imparare diventa troppo
  difficile.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un VAE 3D porta il clip $F \times H \times W \times 3$ in un latente di $F'$
  fotogrammi di forma $(H/c_s) \times (W/c_s) \times C$; per Wan 81 fotogrammi
  a 1280×720 diventano 21 fotogrammi latenti e, con patch $1 \times 2 \times
  2$, $N = 75\,600$ token {cite}`wan2025wan`. Un VAE di immagini applicato un
  fotogramma alla volta produce sfarfallio, perché né gli strati né la perdita
  legano fotogrammi vicini {cite}`blattmann2023align`.
- La convoluzione temporale causale, con $k_t - 1$ fotogrammi nulli aggiunti
  solo davanti, fa dipendere il latente $i$ soltanto dai fotogrammi fino a
  $(i-1)c_t + 1$. Il primo fotogramma si codifica da solo, e
  $F' = 1 + (F-1)/c_t$ quando $F \equiv 1 \pmod{c_t}$ {cite}`yu2024language`.
  Immagini e video condividono lo stesso spazio latente, e il primo
  fotogramma latente ha statistiche diverse dagli altri
  {cite}`huang2025self`. Il VAE di Movie Gen, che non è causale, usa un
  padding simmetrico e $\lceil F/8 \rceil$ fotogrammi latenti
  {cite}`polyak2024movie`.
- Grazie alla causalità il VAE elabora il clip a blocchi, conservando per ogni
  strato una cache delle feature dei fotogrammi che il kernel vede (i $k_t - 1$
  precedenti, in uno strato di passo 1). Il risultato è identico a quello sul
  clip intero, purché i confini dei blocchi cadano sulla griglia del passo
  degli strati di sottocampionamento e le normalizzazioni non mescolino il
  tempo (RMSNorm al posto della GroupNorm in Wan) {cite}`wan2025wan`.
- Il fattore di compressione totale è $c_t c_s^2 \cdot 3 / C$ (48 per Wan, 96
  per Movie Gen, 192 per LTX-Video). LTX-Video sposta il patchify nel VAE,
  arriva a 8192 pixel per token e fa eseguire al decoder l’ultimo passo di
  denoising {cite}`hacohen2024ltx`. Una compressione spinta sacrifica i
  dettagli e, oltre un certo punto, compromette la convergenza.
```

`````

Il clip di 81 fotogrammi è diventato una sequenza di 75.600 token, e ciascun
token porta l’informazione dei fotogrammi del proprio gruppo e di quelli
precedenti, mai di quelli successivi. Come questi token si scambino
informazione, e quanto costi questo scambio quando sono decine di migliaia, è
il tema dell’{doc}`attenzione nello spazio e nel
tempo </GenerazioneVideo/spazio-e-tempo>`.
