---
titolo_ricerca: "Generare video con l’AI: dal fotogramma alla sequenza"
descrizione: "Come si genera un video: la taglia di un clip, perché non basta
  una pila di immagini, che cosa tiene insieme i fotogrammi e il percorso del
  capitolo, dalla compressione al suono."
---
# Generare video

```{image} ../figures/aperture/generazione-video.png
:class: pt-apertura only-light
:width: 100%
:alt: Una striscia di pellicola con quattro fotogrammi, e in ciascuno la sagoma di un cavallo al trotto in un momento diverso della falcata.
```

```{image} ../figures/aperture/generazione-video-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una striscia di pellicola con quattro fotogrammi, e in ciascuno la sagoma di un cavallo al trotto in un momento diverso della falcata.
```

Una mattina di giugno del 1878, nella tenuta di Palo Alto, in California, il
fotografo Eadweard Muybridge allinea dodici fotocamere dentro un capanno
imbiancato a calce, a bordo pista. Dall’altra parte c’è un fondale bianco
inclinato, e attraverso la pista corrono dodici fili, uno per ogni fotocamera.
Arriva un trottatore che tira un calesse leggero a due ruote, il sulky: quando
una ruota passa sopra un filo, chiude un circuito elettrico e fa scattare la
fotocamera collegata. La serie dei dodici scatti dura meno di mezzo secondo, e
in venti minuti Muybridge sviluppa le lastre e le mostra agli ospiti, fra i
quali ci sono anche dei giornalisti.

All’epoca gli appassionati di cavalli discutevano una questione precisa: al
trotto o al galoppo, c’è un istante in cui tutti e quattro gli zoccoli sono
sollevati da terra? Leland Stanford, il proprietario della tenuta, sosteneva di
sì, e nel 1872 aveva chiesto a Muybridge di risolvere la questione. L’occhio non
riesce a cogliere un istante così breve, ma una fotografia istantanea può
fissarlo. La risposta, infatti, si trova nelle lastre: nelle sequenze del
trottatore Abe Edgington, verso la metà di ogni falcata, tutti e quattro gli
zoccoli si staccano insieme dal terreno {cite}`leslie2001man`. Secondo la
leggenda, Stanford avrebbe anche scommesso venticinquemila dollari sull’esito,
ma quasi tutti gli storici seri che hanno cercato traccia della scommessa
concludono che non ci fu {cite}`leslie2001man`.

Per rispondere alla domanda di Stanford bastava una sola lastra, quella giusta.
La falcata intera, invece, non sta in nessuna lastra presa da sola: sta nella
fila, nell’ordine delle pose e nella distanza che le separa. Dodici
fotografie scattate a intervalli ravvicinati sono già un video di dodici
fotogrammi; se le si mescola, restano dodici pose vere, ma la corsa non si vede
più. Una {doc}`rete neurale </RetiNeurali/overview>` che genera video, cioè un
programma che ha imparato da molti esempi a produrne di nuovi, compie il
lavoro inverso: non osserva la fila, la produce, e le sue pose devono essere
coerenti fra loro come quelle di Muybridge.

In questo capitolo vediamo come si costruisce una rete capace di farlo. Si
parte dalla dimensione del problema e dal modo di ridurla con un autoencoder,
la rete che comprime i dati in una forma compatta, detta latente, e poi li
ricostruisce. La {doc}`sezione su Stable Diffusion
</ModelliDiffusione/stable-diffusion>` lo usa per le immagini; per il video
l’autoencoder {doc}`comprime il tempo oltre che lo spazio
</GenerazioneVideo/comprimere-il-tempo>`.
Segue {doc}`l’attenzione nello spazio e nel tempo
</GenerazioneVideo/spazio-e-tempo>`,
che mette in relazione ogni porzione del video con le altre, sia nello stesso
fotogramma sia da un fotogramma all’altro. Vengono poi il modo di
{doc}`addestrare un generatore e misurarne il movimento
</GenerazioneVideo/addestrare-e-misurare>`
e la generazione {doc}`mentre il video scorre
</GenerazioneVideo/generare-mentre-scorre>`,
in tempo reale, fino a produrre mondi in cui si può giocare; infine il
{doc}`suono che accompagna le immagini
</GenerazioneVideo/il-suono-delle-immagini>`.

## Un video è un tensore

Per una rete neurale un video è un tensore, cioè una tabella di numeri con più
indici. Il video contiene $F$ fotogrammi (*frame*), campionati a una frequenza
fissa che si misura in fotogrammi al secondo (*fps*), e la sua durata è $F$
diviso per questa frequenza. Ogni fotogramma è una griglia di $H \times W$
pixel, e ogni pixel ha tre canali di colore. In simboli si scrive $\mathbf{V}
\in \mathbb{R}^{F \times H \times W \times 3}$, che si legge «$\mathbf{V}$ è
fatto di numeri reali disposti lungo quattro assi, lunghi $F$, $H$, $W$ e 3».
Il fotogramma $m$ è la fetta $\mathbf{V}_m$ del tensore, di forma $H \times W
\times 3$, e un’immagine è il caso particolare $F = 1$. La
{numref}`fig-video-pila-di-fotogrammi` mostra questa struttura.

```{figure} ../figures/video-pila-di-fotogrammi.svg
:name: fig-video-pila-di-fotogrammi
:alt: Una fila di fotogrammi, il primo, il secondo, il terzo e l’ultimo, con puntini di sospensione fra il terzo e l’ultimo. Una pallina in terracotta parte da terra a sinistra, sale spostandosi verso destra e nell’ultimo fotogramma è di nuovo a terra, a destra, come in un rimbalzo. Sotto ogni fotogramma il suo nome, una fetta del tensore V: V con indice 1 sotto il fotogramma 1, poi V con indice 2 e V con indice 3, e V con indice F sotto il fotogramma F. Sul primo fotogramma una freccia orizzontale indica la larghezza W e una verticale l’altezza H, in pixel. Sotto la fila, una freccia in teal indica l’asse del tempo, con F fotogrammi a frequenza fissa. In basso, i 3 canali di colore di ogni pixel, il numero di valori di un fotogramma, H per W per 3, e la forma del tensore V, F per H per W per 3.
:width: 95%

Un video come tensore: $F$ fotogrammi $\mathbf{V}_1, \dots, \mathbf{V}_F$ di
$H \times W$ pixel, tre canali di colore per pixel, allineati lungo l’asse del
tempo.
```

Un generatore di video deve produrre tutti i $3FHW$ valori del tensore. Per
avere un’idea di quanti siano, contiamoli in un clip di cinque secondi a 24 fps
con una risoluzione comune, 1280×720.

```python
# Un video come tensore F x H x W x 3, contato in valori.
secondi, fps = 5, 24
F, H, W = secondi * fps, 720, 1280

per_fotogramma = H * W * 3
per_video = F * per_fotogramma
gib = per_video * 4 / 2**30          # un valore in float32 occupa 4 byte

print(f"fotogrammi F: {F}")
print(f"valori in un fotogramma: {per_fotogramma}")
print(f"valori in {secondi} s di video: {per_video}")
print(f"memoria in float32: {gib:.2f} GiB")
print(f"valori in un minuto: {60 * fps * per_fotogramma}")
print(f"pixel di un clip 1280x768 da 128 fotogrammi: {128 * 1280 * 768}")
```

```text
fotogrammi F: 120
valori in un fotogramma: 2764800
valori in 5 s di video: 331776000
memoria in float32: 1.24 GiB
valori in un minuto: 3981312000
pixel di un clip 1280x768 da 128 fotogrammi: 125829120
```

Cinque secondi di video sono 331.776.000 valori, cioè 120 volte i valori di
un’immagine con la stessa risoluzione, perché tanti sono i fotogrammi. In
float32, il formato in cui ogni numero occupa 4 byte, questi valori richiedono
1,24 GiB di memoria (un GiB vale $2^{30}$ byte, poco più di un miliardo). Tanta
memoria serve soltanto a conservarli, prima ancora che una rete ne elabori uno
solo. Il numero dei valori cresce in proporzione alla durata: un minuto con la
stessa risoluzione e la stessa frequenza contiene quasi quattro miliardi di
valori. Un minuto è proprio la durata di video che, secondo i suoi autori, il
modello più grande descritto nel report su Sora è in grado di generare
{cite}`brooks2024video`.

Anche altri modelli pubblicati lavorano su quantità di questo ordine: l’uscita
finale di Imagen Video, 128 fotogrammi di 1280×768, contiene circa 126 milioni
di pixel, cioè circa 377 milioni di valori {cite}`ho2022imagen`. I video reali
hanno centinaia o migliaia di fotogrammi, e per limitare il calcolo uno dei
primi modelli di diffusione per video si addestrava su una piccola parte di
ciascun video, per esempio 16 fotogrammi alla volta {cite}`ho2022video`.

Per ridurre la quantità di valori, Sora comprime il tensore in un latente, che
poi divide in tessere estese anche nel tempo: ciascuna tessera copre una
piccola zona dell’immagine per qualche fotogramma consecutivo
{cite}`brooks2024video`. Sono le *spacetime
patches* già descritte nella {doc}`sezione sul Diffusion Transformer
</ModelliDiffusione/diffusion-transformer>`. Ogni tessera diventa un token,
l’unità che il modello elabora come una parola in una frase.

La dimensione, però, è solo metà del problema. L’altra metà è che i fotogrammi
di un video devono essere coerenti fra loro, e questa proprietà si descrive con
il linguaggio della probabilità. Un modello generativo, come la rete che genera
video, descrive una distribuzione di probabilità: dice quali dati sono
plausibili, e in che misura. Per un video la distribuzione si può considerare a
due livelli. La distribuzione di un fotogramma preso da solo si chiama
**marginale**, $p(\mathbf{V}_m)$, e dice quali immagini sono plausibili in quel
punto del video. La **distribuzione congiunta**
$p(\mathbf{V}_1, \dots, \mathbf{V}_F)$ assegna invece una probabilità a ogni
sequenza di fotogrammi considerata per intero, e dice quindi anche quali
successioni di fotogrammi sono plausibili. [La coerenza fra i fotogrammi è una
proprietà della congiunta, e le marginali, che considerano un fotogramma alla
volta, non la vedono]{.pt-matita}.

`````{tab} Elementare

Una fotografia digitale è una griglia di puntini, i pixel, e ogni puntino è
descritto da tre numeri: quanto rosso, quanto verde e quanto blu contiene. Se
Muybridge scattasse oggi le sue dodici lastre con una fotocamera digitale,
otterrebbe dodici griglie di questo tipo, cioè dodici volte i numeri di una
fotografia sola. Un video di cinque secondi a 24 fotogrammi al secondo è una
fila di centoventi griglie, ciascuna con 720 righe di 1280 puntini: in tutto
più di trecento milioni di numeri, che diventano il doppio se il video dura
dieci secondi.

Ora fai un esperimento. Prendi un grande archivio di fotografie di
cavalli al galoppo, scattate in giorni diversi, a cavalli diversi e su piste
diverse, ed estrai dodici lastre a caso. Ogni lastra, presa da sola, è una
fotografia del tutto credibile. Messe in fila, però, le dodici lastre non
mostrano nessuna falcata: la zampa che in una lastra è a terra, nella
successiva è già in aria dall’altra parte del corpo, e a metà corsa il mantello
cambia colore. In termini di probabilità si dice che la fila ha le marginali
giuste, perché ogni lastra presa da sola è plausibile, e la congiunta
sbagliata, perché la fila nel suo insieme non lo è.

La fila di Muybridge, invece, funziona perché ogni lastra dipende da quelle che
la precedono. A partire da una certa posa, nell’istante successivo il cavallo
può trovarsi solo in pochissime pose, tutte vicine a quella. Se devi indovinare
la lastra numero otto e hai visto le prime sette, sai già moltissimo; se non le
hai viste, sai soltanto che mostrerà un cavallo in corsa.

L’aiuto che danno le lastre precedenti si può misurare contando le domande a
risposta sì o no, come nella {doc}`sezione sulla teoria dell’informazione
</Matematica/teoria-informazione>`. Supponiamo che le pose possibili siano 64.
Se non hai visto niente, ti servono sei domande per trovare quella giusta,
perché ogni domanda dimezza le possibilità e $2^6 = 64$. Se invece le lastre
precedenti lasciano possibili soltanto quattro pose, ne bastano due. Ogni
lastra dopo la prima fa risparmiare quattro domande, cioè quattro bit, e
sulle undici lastre il risparmio totale è di 44 bit: è questa somma a misurare
quanto la fila sia coerente.

Il difetto della fila estratta dall’archivio non si corregge migliorando le
fotografie. Anche se fossero tutte perfette, in una fila composta estraendo le
lastre una per una, senza guardare le altre, le lastre precedenti non
aiuterebbero mai a indovinare la successiva: servirebbero sempre sei domande, e
il risparmio totale sarebbe zero. Per questo in un video non basta che ogni
fotogramma sia bello.

`````

`````{tab} Superiore

**Definizione (video).** Un video è un punto di $\mathbb{R}^{3FHW}$, uno spazio
la cui dimensione cresce linearmente con la durata. Un modello generativo
descrive la distribuzione congiunta dei fotogrammi,
$p(\mathbf{V}_{1:F}) = p(\mathbf{V}_1, \dots, \mathbf{V}_F)$. La marginale del
fotogramma $m$ si ottiene integrando la congiunta rispetto a tutti gli altri
fotogrammi,

$$
p(\mathbf{V}_m) = \int p(\mathbf{V}_{1:F})\, \mathrm{d}\mathbf{V}_{\setminus m},
$$

dove $\mathbf{V}_{\setminus m}$ indica i fotogrammi diversi da $m$.

Il prodotto delle marginali è una distribuzione che ha le stesse marginali della
congiunta, ma in generale una congiunta diversa. Le due distribuzioni
coincidono se e solo se i fotogrammi sono indipendenti. Lo scarto fra le due si
misura con la multi-informazione, detta anche correlazione totale (*total
correlation*, da cui la sigla TC), che la {doc}`sezione sulla diffusione
discreta </ModelliDiffusione/diffusione-discreta>` usa per i simboli scoperti
insieme:

$$
\mathrm{TC}(\mathbf{V}_{1:F})
= D_{\mathrm{KL}}\!\left(p(\mathbf{V}_{1:F}) \,\Big\|\, \prod_{m=1}^{F} p(\mathbf{V}_m)\right)
= \sum_{m=2}^{F} I\!\left(\mathbf{V}_m;\, \mathbf{V}_{<m}\right),
$$

dove $\mathbf{V}_{1:F}$ è la sequenza dei fotogrammi da $1$ a $F$,
$\mathbf{V}_{<m}$ indica i fotogrammi che precedono il fotogramma $m$,
$D_{\mathrm{KL}}$ è la divergenza di Kullback–Leibler e $I$ è l’informazione
mutua della {doc}`sezione sulla teoria dell’informazione
</Matematica/teoria-informazione>`.
La seconda uguaglianza segue dalla regola della catena,

$$
p(\mathbf{V}_{1:F}) = \prod_{m=1}^{F} p\!\left(\mathbf{V}_m \mid \mathbf{V}_{<m}\right):
$$

il logaritmo del rapporto fra la congiunta e il prodotto delle marginali diventa
la somma dei termini
$\log \bigl[p(\mathbf{V}_m \mid \mathbf{V}_{<m}) / p(\mathbf{V}_m)\bigr]$, e il
valore atteso di ciascun termine sotto $p$ è, per definizione,
$I(\mathbf{V}_m; \mathbf{V}_{<m})$. Il termine con $m = 1$ manca perché il
primo fotogramma non ha un passato. Ogni addendo misura quanta informazione il
passato fornisce sul fotogramma $m$: si tratta dell’informazione fra un
fotogramma e l’intero suo passato, non fra coppie di fotogrammi, e per $F = 2$
la somma si riduce all’informazione mutua fra i due. L’identità vale per
qualunque ordinamento dei fotogrammi. Entrambi i membri possono valere
$+\infty$, come quando un fotogramma è una funzione deterministica dei
precedenti.

Il caso in cui la coerenza si perde è il generatore di immagini chiamato $F$
volte: i fotogrammi sono indipendenti, e la multi-informazione vale zero anche
se ogni marginale è esatta. Il video che ne esce è incoerente per
costruzione, qualunque sia la qualità dei singoli fotogrammi.

`````

## Perché non basta generare immagini una per una

La prima idea, la più immediata, è prendere un generatore di immagini, come
quello della {doc}`sezione su Stable Diffusion
</ModelliDiffusione/stable-diffusion>`,
e chiamarlo $F$ volte. Ogni chiamata produce un fotogramma dalla marginale
$p(\mathbf{V}_m)$ senza sapere niente delle altre chiamate, cioè estrae un
campione indipendente. Poiché le probabilità di estrazioni indipendenti
si moltiplicano, il video così ottenuto proviene dal prodotto delle
marginali, $\prod_{m} p(\mathbf{V}_m)$, dove il simbolo $\prod$ indica il
prodotto come $\sum$ indica la somma. Ogni fotogramma ha la distribuzione
giusta, ma [i fotogrammi sono coerenti fra loro solo per caso]{.pt-matita}. Gli
autori di Video LDM trasformano un generatore di immagini in un generatore di
video, e scrivono che il generatore di immagini, chiamato un fotogramma alla
volta, fallisce perché non ha consapevolezza temporale (*the model has no
temporal awareness*) {cite}`blattmann2023align`.

Lo stesso lavoro individua una seconda causa di instabilità: l’autoencoder del
modello di immagini di partenza (come quello di Stable Diffusion), cioè la rete
che comprime ogni fotogramma in un latente e poi lo riporta in pixel. Poiché è
stato addestrato solo su immagini, l’autoencoder tratta ogni fotogramma
separatamente, e così introduce piccole incoerenze fra un fotogramma e il
successivo. L’occhio le percepisce come un tremolio, che prende il nome di
**sfarfallio** (*flickering*). Queste incoerenze compaiono anche quando
l’autoencoder comprime e ricostruisce una sequenza già coerente
{cite}`blattmann2023align`. Il difetto si trova dunque in due punti, nel
generatore e nell’autoencoder, e il rimedio dovrà intervenire su entrambi.

Lo sfarfallio si misura in modo semplice con la differenza media assoluta fra
fotogrammi adiacenti. VBench, un insieme di misure per valutare i generatori di
video, la calcola su scene statiche. Una misura dello stesso tipo, la
differenza $L_1$ fra fotogrammi adiacenti, compare anche nell’articolo sul
generatore CogVideoX {cite}`huang2024vbench,yang2025cogvideox`. Con i simboli
del tensore, la differenza media assoluta si scrive

$$
D = \frac{1}{(F-1)\,3HW} \sum_{m=1}^{F-1} \bigl\lVert \mathbf{V}_{m+1}-\mathbf{V}_m \bigr\rVert_1 ,
$$

dove $\mathbf{V}_m$ è il fotogramma $m$ e $\lVert \cdot \rVert_1$ somma i
valori assoluti delle differenze, pixel per pixel e canale per canale. La
divisione per $(F-1)\,3HW$ trasforma la somma in una media sulle $F-1$ coppie
di fotogrammi adiacenti e sui $3HW$ valori di ciascuna coppia.

Per esempio, consideriamo una riga di tre pixel con un solo canale (tre valori
per fotogramma, invece di $3HW$), che passa da $(0, 1, 0)$ a $(0, 0, 1)$:
un punto luminoso si è spostato di un pixel. Le differenze in valore assoluto
sono 0, 1 e 1, e $D = 2/3 \approx 0{,}67$. Se il secondo fotogramma
ripetesse il primo, tutte le differenze sarebbero nulle e $D$ varrebbe 0.

Per vedere la differenza fra marginali e congiunta basta una scena in una sola
dimensione. Il fotogramma è una riga di $W = 64$ pixel con un solo canale,
chiusa ad anello: dopo l’ultimo pixel viene di nuovo il primo, e un oggetto che
esce da destra rientra da sinistra. Sulla riga c’è un picco luminoso largo
qualche pixel, con il profilo a campana di una gaussiana di deviazione standard
3 pixel, e la sua posizione cambia da un fotogramma all’altro.

Confrontiamo tre sorgenti di video, che scelgono la posizione del picco in tre
modi diversi. Nella prima le posizioni sono indipendenti a ogni fotogramma;
nella seconda seguono una traiettoria che parte da un punto a caso e avanza di
un pixel per fotogramma; nella terza il picco resta fermo in un punto scelto a
caso. In tutte e tre le sorgenti, un fotogramma guardato da solo ha il picco in
un punto qualunque della riga, con la stessa probabilità ovunque (una
distribuzione uniforme): le marginali sono le stesse, mentre le
congiunte sono diverse. Da ciascuna sorgente si estraggono 2000 video di
$F = 16$ fotogrammi.

```python
import numpy as np

rng = np.random.default_rng(0)
# W pixel per riga, F fotogrammi, SIGMA deviazione standard del picco,
# PASSO pixel di spostamento per fotogramma
W, F, SIGMA, PASSO = 64, 16, 3.0, 1.0
asse = np.arange(W)

def fotogramma(pos):
    d = np.abs(asse - pos)
    d = np.minimum(d, W - d)                    # distanza sul cerchio
    return np.exp(-0.5 * (d / SIGMA) ** 2)

def video(posizioni):
    return np.stack([fotogramma(p) for p in posizioni])

n_video = 2000
# indipendente: ogni fotogramma ha la sua posizione a caso
indipendenti = np.array([video(rng.uniform(0, W, F)) for _ in range(n_video)])
# un secondo campione della stessa sorgente: misura il rumore della stima
altri = np.array([video(rng.uniform(0, W, F)) for _ in range(n_video)])
# coerente: parte da un punto a caso e avanza di PASSO a ogni fotogramma
coerenti = np.array([video((rng.uniform(0, W) + PASSO * np.arange(F)) % W)
                     for _ in range(n_video)])
# fermo: la stessa posizione a caso in tutti i fotogrammi
fermi = np.array([video(np.full(F, rng.uniform(0, W)))
                  for _ in range(n_video)])

def sfarfallio(v):
    # differenza media assoluta fra fotogrammi adiacenti, pixel per pixel
    return np.abs(np.diff(v, axis=1)).mean()

m = 7   # un fotogramma qualsiasi: l'ottavo, perche' Python conta da zero
for nome, v in [("altri indip.", altri), ("coerente", coerenti), ("fermo", fermi)]:
    scarto = np.abs(v[:, m].mean(axis=0) - indipendenti[:, m].mean(axis=0)).max()
    print(f"{nome:12} scarto massimo della media al fotogramma {m + 1}: {scarto:.3f}")
# il caso da solo: 200 confronti fra due campioni della stessa sorgente,
# ciascuno di n_video fotogrammi con il picco in un punto a caso
def media_a_caso():
    return fotogramma(rng.uniform(0, W, (n_video, 1))).mean(axis=0)
massimi = [np.abs(media_a_caso() - media_a_caso()).max() for _ in range(200)]
print(f"stessa sorgente, 200 confronti: mediana {np.median(massimi):.3f}, "
      f"massimo {np.max(massimi):.3f}")
for nome, v in [("indipendente", indipendenti), ("coerente", coerenti), ("fermo", fermi)]:
    print(f"sfarfallio {nome:12}: {sfarfallio(v):.4f}")
```

```text
altri indip. scarto massimo della media al fotogramma 8: 0.011
coerente     scarto massimo della media al fotogramma 8: 0.018
fermo        scarto massimo della media al fotogramma 8: 0.011
stessa sorgente, 200 confronti: mediana 0.017, massimo 0.035
sfarfallio indipendente: 0.2004
sfarfallio coerente    : 0.0311
sfarfallio fermo       : 0.0000
```

La media per pixel di un singolo fotogramma non distingue le tre sorgenti. Per
verificarlo si prende il fotogramma 8 e si calcola, per ogni pixel, la media
sui 2000 video di una sorgente; poi la si confronta con la media della
sorgente a posizioni indipendenti, nel pixel in cui le due medie differiscono
di più. Lo scarto è 0,018 per la traiettoria e 0,011 per il picco fermo.

Per giudicare se questi scarti sono grandi bisogna confrontarli con quelli
dovuti al caso. Due campioni della stessa sorgente, che hanno la stessa
distribuzione, differiscono già di 0,011, e su 200 confronti di questo tipo lo
scarto ha una mediana di 0,017 e arriva fino a 0,035. Anche gli scarti della
traiettoria e del picco fermo hanno dunque la grandezza di quelli dovuti al
caso, e sono soltanto il rumore della stima.

Lo sfarfallio, invece, separa le tre sorgenti: vale 0,2004 per le posizioni
indipendenti, 0,0311 per la traiettoria e zero per il picco fermo. Per la
traiettoria non arriva a zero perché il picco si sposta di un pixel a ogni
fotogramma: su una scena in movimento la differenza fra fotogrammi adiacenti
comprende anche il movimento, ed è per questo che VBench calcola lo
sfarfallio su scene statiche.

`````{tab} Elementare

Hai a disposizione un disegnatore velocissimo: se gli chiedi «una palla in una
stanza», in un secondo ti consegna un disegno bellissimo. Gliene chiedi
centoventi, uno per pagina, e li rileghi in un quaderno da sfogliare. Ogni
pagina, presa da sola, è un disegno impeccabile, ma quando sfogli il quaderno
vedi un pasticcio: la palla salta da un angolo all’altro, e la luce della
stanza cambia da una pagina alla successiva. Il disegnatore non ha sbagliato
nessun disegno: non sapeva che le pagine facessero parte dello stesso quaderno.

Guardando i disegni uno per uno, il difetto non si vede. Mescola le pagine di
questo quaderno con quelle di un secondo quaderno fatto bene, in cui la palla
rimbalza piano da una pagina alla successiva, e guardale una alla volta: di
nessuna pagina sai dire da quale quaderno provenga. La differenza si vede solo
sfogliando, e si può contare: da una pagina alla successiva guardi quanto
cambia ciascun puntino, e poi fai la media su tutto il quaderno. Questa media è
lo sfarfallio. Nel quaderno fatto bene non è zero, perché la palla si muove, ma
è piccola; in quello del disegnatore velocissimo è più di sei volte tanto.

Nella pratica i disegnatori evitano questo difetto con il tavolo luminoso, un
vetro illuminato da sotto: la pagina nuova si disegna sopra la precedente, che
si vede in trasparenza. Al disegnatore velocissimo si insegna lo stesso gesto,
senza fargli disimparare a disegnare, e così disegna ogni pagina con le vicine
in trasparenza invece che a occhi chiusi.

Come in {doc}`Stable Diffusion </ModelliDiffusione/stable-diffusion>`, il
disegnatore lavora su una scheda compatta, e la pagina finita la ridipinge un
copista, la seconda metà dell’autoencoder, leggendo soltanto la scheda. Se il
copista ridipinge ogni pagina senza guardare le vicine, aggiunge un tremolio
anche quando le schede sono coerenti fra loro, e per questo anche lui deve
lavorare sul tavolo luminoso.

Questo modo di contare va però usato con cautela. Un terzo quaderno, in cui la
stessa pagina è copiata centoventi volte, ha sfarfallio zero, eppure non è un
film: un conteggio che registra soltanto i cambiamenti premia proprio un
quaderno fermo. Per questo si usa su quaderni in cui non dovrebbe
muoversi niente, dove ogni cambiamento è un tremolio; per giudicare un film
bisogna controllare anche che qualcosa si muova.

`````

`````{tab} Superiore

Poiché la chiamata $m$ del generatore campiona dalla marginale
$p(\mathbf{V}_m)$ indipendentemente dalle altre, il video ha distribuzione
$\prod_{m} p(\mathbf{V}_m)$. Ogni marginale è esatta, e una misura che valuta i
fotogrammi uno per uno, come il FID della
{doc}`sezione sull’addestramento avversario </GAN/come-funziona>`, non rileva il
difetto. Lo sfarfallio $D$ dipende invece dalle distribuzioni congiunte delle
coppie di fotogrammi adiacenti, $p(\mathbf{V}_m, \mathbf{V}_{m+1})$, e due
sorgenti con le stesse marginali possono avere valori di $D$ molto diversi. Le
tre sorgenti della scena unidimensionale hanno per costruzione le stesse
marginali, e nel fotogramma 8 hanno la stessa media per pixel entro il rumore
della stima su 2000 video; i loro valori di $D$ sono invece 0,2004, 0,0311
e 0.

Il rimedio consiste nel modellare la congiunta. Video LDM intercala strati
temporali agli strati spaziali di un modello di immagini congelato e addestra
soltanto i nuovi strati. Aggiunge poi strati temporali anche al decoder
dell’autoencoder e lo affina su video con un discriminatore temporale, mentre
l’encoder resta invariato {cite}`blattmann2023align`. La
{doc}`sezione sull’attenzione nello spazio e nel tempo
</GenerazioneVideo/spazio-e-tempo>`
descrive la famiglia degli strati temporali.

Lo sfarfallio $D$ ha però un limite: non è una misura della qualità. Un video
fermo ha $D = 0$, ed è la soluzione banale; su una scena in moto, invece, $D$
comprende il moto, e il valore della traiettoria, 0,0311, è dovuto interamente
allo spostamento del picco. Per questo VBench calcola lo sfarfallio solo su
scene statiche, e lo affianca a un grado di dinamica (*dynamic degree*) che
premia i video in cui qualcosa si muove {cite}`huang2024vbench`. Il compromesso
fra le due misure torna nella {doc}`sezione su addestrare e misurare
</GenerazioneVideo/addestrare-e-misurare>`.

`````

## Due difficoltà: la taglia e la dipendenza

Il conteggio dei valori e la scena del picco che si sposta mostrano due
difficoltà distinte. La prima riguarda la dimensione: pochi secondi di video
contengono centinaia di milioni di valori. La seconda riguarda la dipendenza:
i fotogrammi vanno campionati insieme, dalla distribuzione congiunta, e un
generatore di immagini non sa farlo. Le due difficoltà si aggravano a vicenda,
perché il rimedio naturale alla seconda ha un costo che cresce rapidamente con
la prima. Il modo più diretto di cogliere la dipendenza è infatti lasciare che
ogni porzione del video guardi tutte le altre. È ciò che fa
l’{doc}`attenzione </Transformers/attenzione>`, il meccanismo con cui un
Transformer (l’architettura dei modelli linguistici, e del DiT) confronta ogni
token di una sequenza con tutti gli altri. Con l’attenzione piena i confronti
sono tanti quante le coppie di token, e quindi crescono con il quadrato del
numero di token. Poiché a sua volta il numero di token cresce in proporzione
alla durata, raddoppiare la durata quadruplica il costo dell’attenzione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un video è una fila di fotografie, i fotogrammi, e ogni fotografia è una
  griglia di puntini colorati. Cinque secondi a 24 fotogrammi al secondo sono
  centoventi fotografie, cioè centoventi volte i numeri di una fotografia sola:
  in 1280×720, più di trecento milioni di numeri.
- In un video non basta che ogni fotogramma sia bello (le marginali giuste):
  i fotogrammi devono anche essere coerenti fra loro (la congiunta giusta).
  Dodici fotografie perfette di cavalli diversi non mostrano una falcata,
  mentre le dodici lastre di Muybridge sì, perché la falcata sta nella fila.
- Quanto la fila sia coerente si misura sommando, lastra per lastra, le
  domande a risposta sì o no che le lastre precedenti fanno risparmiare: per
  una fila composta estraendo le lastre una per una da un archivio la somma
  è zero.
- Chi disegna ogni pagina di un quaderno senza guardare le altre ottiene
  pagine impeccabili e un quaderno che sfarfalla. Lo sfarfallio è quanto
  cambia in media ogni puntino fra una pagina e la successiva, e si misura
  sfogliando.
- Il rimedio è disegnare ogni pagina guardando quelle vicine, come permette il
  tavolo luminoso. Lo stesso vale per il copista che ridipinge le pagine dalle
  schede: se lavora senza guardare le vicine, aggiunge il suo tremolio.
- Contare i cambiamenti premia un quaderno fermo: sfarfallio zero non vuol
  dire un bel film.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un video è un tensore
  $\mathbf{V} \in \mathbb{R}^{F \times H \times W \times 3}$ di $3FHW$ valori,
  un numero che cresce linearmente con la durata: 331.776.000 per cinque
  secondi a 24 fps in 1280×720, che in float32 occupano 1,24 GiB.
- Generare un video vuol dire campionare la congiunta
  $p(\mathbf{V}_{1:F}) = \prod_m p(\mathbf{V}_m \mid \mathbf{V}_{<m})$, non
  il prodotto delle marginali. La divergenza di Kullback–Leibler fra le due è
  la multi-informazione, $\sum_m I(\mathbf{V}_m; \mathbf{V}_{<m})$, che vale
  zero per un generatore di immagini chiamato $F$ volte.
- Lo sfarfallio $D$, la differenza media assoluta fra fotogrammi
  adiacenti, dipende dalle congiunte delle coppie adiacenti. Per un picco che
  si sposta su una riga di 64 pixel, a parità di marginali, vale 0,2004 con
  posizioni indipendenti, 0,0311 con una traiettoria e 0 con un picco fermo.
- Il difetto ha due cause, il generatore e l’autoencoder
  {cite}`blattmann2023align`. Il rimedio di Video LDM consiste nell’addestrare
  strati temporali inseriti in un modello di immagini congelato e
  nell’affinare il decoder.
- $D$ non misura la qualità: un video fermo ha $D = 0$, e su una scena in moto
  $D$ comprende anche il moto. Per questo VBench lo calcola su scene statiche
  e lo affianca a un grado di dinamica {cite}`huang2024vbench`.
```

`````

Il conteggio dei valori, più di trecento milioni per cinque secondi, indica da
dove cominciare. I generatori di video recenti lavorano su una versione
compressa di quei numeri, e la compressione deve ridurne la quantità senza
perdere ciò che lega i fotogrammi nel tempo. Come ci riesca lo spiega la
{doc}`sezione sul comprimere il tempo
</GenerazioneVideo/comprimere-il-tempo>`.
