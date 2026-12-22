---
titolo_ricerca: "ACE-Step e DiffRhythm: diffusione latente per canzoni intere"
descrizione: "La canzone come un unico latente rifatto tutto insieme a ogni
  passo: autoencoder sul mel o sull'onda, DiT con attenzione lineare e
  cross-attention, allineamento delle rappresentazioni con REPA, variazioni,
  repaint e FlowEdit."
---
# Tutta la canzone insieme: la diffusione su un latente

Nella {doc}`sezione sulla canzone come linguaggio
</GenerazioneMusica/la-canzone-come-linguaggio>` una canzone si genera come una
frase, un token dopo l'altro (un token è uno dei simboli con cui un
{doc}`codec </Audio/codec-neurali>` rappresenta il suono), e ogni token si può
produrre solo dopo quello che lo precede. Così lavora YuE {cite}`yuan2025yue`,
che collega il testo alla musica scrivendo, prima di ogni sezione della
canzone, i versi che vi si cantano. Lo svantaggio è che i passi si eseguono in
sequenza: per tre minuti di musica sono migliaia.

La diffusione segue la strada opposta. L'intera canzone è rappresentata da un
solo blocco di numeri, il latente $\mathbf{x}$, cioè una versione compressa del
suono che un autoencoder sa riconvertire in suono. All'inizio il latente è puro
rumore; a ogni passo una rete, che vede nello stesso momento l'inizio e la fine
della canzone, lo rielabora per intero, su tutta la sua lunghezza. Il numero di
passi non dipende dalla durata: lo stabilisce il campionatore, la procedura che
trasforma il rumore nella canzone un passo dopo l'altro. DiffRhythm ne usa 32
{cite}`ning2025diffrhythm`, mentre per ACE-Step v1 gli autori documentano due
impostazioni, da 27 e da 60 passi {cite}`gong2025acestep`.

```python
# Quanti passi in fila servono per tre minuti di canzone.
D = 180            # durata in secondi

# strada a token: un passo per token, in fila
yue = D * 50 * 2           # YuE: primo codebook a 50 Hz, due token per frame
n, q = D * 50, 4           # MusicGen: frame a 50 Hz, q livelli del codec
musicgen = n + q - 1       # schema a ritardo: n + q - 1 passi

# diffusione: ogni passo rifa tutta la canzone
passi = {"DiffRhythm": 32, "ACE-Step v1, 27 passi": 27, "ACE-Step v1, 60 passi": 60}

print(f"YuE, voce e accompagnamento   {yue:>6} passi in fila")
print(f"MusicGen, schema a ritardo    {musicgen:>6} passi in fila")
for nome, p in passi.items():
    print(f"{nome:<29} {p:>6} passi, ciascuno su tutta la canzone")
```

```text
YuE, voce e accompagnamento    18000 passi in fila
MusicGen, schema a ritardo      9003 passi in fila
DiffRhythm                        32 passi, ciascuno su tutta la canzone
ACE-Step v1, 27 passi             27 passi, ciascuno su tutta la canzone
ACE-Step v1, 60 passi             60 passi, ciascuno su tutta la canzone
```

Il confronto riguarda il numero di passi eseguiti in sequenza, non la quantità
di calcolo. Un passo di diffusione elabora tutto il latente insieme, e richiede
molto più calcolo di un passo della generazione a token, che riusa
quanto ha già calcolato per i token precedenti (la
{doc}`KV cache </Transformers/llm>`). Ciò che cambia davvero è il modo in cui
la canzone prende forma durante l'attesa. Nella generazione a token la canzone
nasce da sinistra a destra, e ogni pezzo è nitido e definitivo appena scritto.
Nella diffusione, invece, l'intera canzone esiste fin dal primo passo come una
macchia sfocata, che a ogni passo diventa più nitida su tutta la sua lunghezza.
La {numref}`fig-musica-tutta-insieme` mette i due procedimenti uno sopra
l'altro, scanditi dallo stesso orologio.

```{figure} ../figures/musica-tutta-insieme.svg
:name: fig-musica-tutta-insieme
:alt: Due righe una sopra l'altra, sullo stesso asse del tempo della canzone, divisa in ventiquattro pezzi. Nella riga in alto, la strada a token, la canzone nasce da sinistra a destra un pezzo alla volta: ogni pezzo compare nitido e definitivo, e servono ventiquattro passi in fila. Nella riga in basso, la diffusione, la canzone intera esiste fin dal primo passo come una macchia sfocata su tutta la durata, e in otto passi diventa nitida dappertutto insieme. Le due righe seguono lo stesso orologio e finiscono nello stesso istante, ma sopra i passi sono ventiquattro e sotto sono otto, ciascuno su tutta la canzone. Alla fine le due righe sono entrambe nitide.
:width: 95%

Sullo stesso asse del tempo della canzone, la strada a token la scrive un pezzo
alla volta, un passo per pezzo, mentre la diffusione la tiene intera fin dal
primo passo e la rende nitida dappertutto insieme (ventiquattro pezzi e otto
passi sono numeri scelti per il disegno).
```

Resta da stabilire in quale istante cade ciascuna sillaba del testo. Nella
generazione a token aiuta l'ordine dei passi: quando scrive un token, il
modello ha già davanti ciò che ha cantato fin lì, e nel testo può cercare le
parole che vengono dopo. Anche i frame del latente sono in ordine di tempo, ma
la diffusione li rielabora tutti insieme: non c'è un punto a cui il canto sia
arrivato, e la posizione di ogni sillaba va ricavata per un'altra via.
DiffRhythm e ACE-Step v1 risolvono il problema in modo diverso: DiffRhythm
chiede questa informazione all'utente, frase per frase, mentre ACE-Step v1 la
fa imparare alla rete con una cross-attention, che durante l'addestramento è
sostenuta da un allineamento delle rappresentazioni.

## Il latente: comprimere la canzone e poi rifarla

ACE-Step v1 {cite}`gong2025acestep` è un modello di diffusione che lavora su
una versione compressa del mel-spettrogramma. Le condizioni, cioè le
informazioni che guidano la generazione, arrivano da tre encoder, reti che
trasformano ciascuna il proprio ingresso in una sequenza di vettori: uno per la
descrizione dello stile (tag separati da virgole, come «pop, voce femminile»,
oppure una didascalia in prosa), uno per il testo della canzone e uno per una
voce di riferimento, che si riduce a un vettore solo. Le tre uscite si mettono
in fila, una dopo l'altra, e il {doc}`transformer di
diffusione </ModelliDiffusione/diffusion-transformer>` (DiT) le legge con la
cross-attention, un’{doc}`attenzione
</Transformers/attenzione>` in cui il latente pone le domande e le condizioni
forniscono le risposte ({numref}`fig-musica-ace-step`).

```{figure} ../figures/musica-ace-step.svg
:name: fig-musica-ace-step
:alt: "Schema di ACE-Step v1. In alto a sinistra tre encoder: il testo della canzone, con un encoder che si addestra; lo stile, descritto a parole con tag o con una frase, con un encoder congelato; e, facoltativa, una voce da imitare di dieci secondi, ridotta a un solo vettore. Le tre uscite si mettono in fila, nell'ordine voce, stile, testo, e il DiT le legge in ogni blocco con la cross-attention. Al centro un latente rumoroso di 8 canali per 16 righe per n frame entra nel DiT, 24 blocchi in cui ogni frame guarda tutti gli altri con un'attenzione lineare, legge le condizioni con la cross-attention e viene rielaborato da solo da una rete feed-forward; in ogni blocco entra anche il passo t della diffusione. Il DiT rifà tutto il latente a ogni passo, per 27 o 60 passi, e produce un latente pulito, che il decoder dell'autoencoder riporta al mel-spettrogramma a 128 bande e un vocoder all'onda a 44,1 kHz. In basso a sinistra, in tratteggio e solo in addestramento, lo stato dell'ottavo blocco del DiT passa per una proiezione e un'interpolazione nel tempo ed è confrontato con le rappresentazioni di due encoder calcolate sulla canzone pulita, MERT per la musica e mHuBERT per il parlato: è l'allineamento REPA."
:width: 100%

ACE-Step v1: tre encoder, con le uscite messe in fila, il DiT che rifà il
latente a ogni passo, il decoder del Music-DCAE e il vocoder. In tratteggio
l'allineamento con MERT e mHuBERT, che esiste solo in addestramento.
```

Una canzone stereo di $D$ secondi, campionata a $f_s = 44{,}1$ kHz, è fatta di
$2 f_s D$ numeri: per quattro minuti sono ventuno milioni, e il DiT non li vede
mai. ACE-Step li riduce in due fasi: prima calcola il {doc}`mel-spettrogramma
</Audio/dal-suono-alle-feature>` di ciascun canale, con 128 bande e un frame
(una colonna del mel, cioè un istante) ogni 512 campioni, poi comprime il mel
con un autoencoder, la {doc}`strozzatura che comprime e ricostruisce
</ModelliLatenti/comprimere-e-ricostruire>`. Gli autori lo chiamano
**Music-DCAE**: è il DC-AE (*Deep Compression AutoEncoder*), un autoencoder a
forte compressione nato per le immagini e adattato alla musica. Nel percorso
inverso il decoder dell'autoencoder ricostruisce il mel, e un {doc}`vocoder
</SpeechRecognition/sintesi-vocale>` lo riconverte in onda. DiffRhythm, al
contrario, non passa dal mel: comprime direttamente l'onda con l'autoencoder
variazionale (VAE) di Stable Audio 2, che è monodimensionale, cioè lavora lungo
il solo asse del tempo {cite}`evans2024long,ning2025diffrhythm`.

```python
# Dai numeri dell'onda ai numeri che il DiT vede, per quattro minuti.
D, fs = 240, 44100

onda = 2 * fs * D                  # stereo
mel_fps = fs / 512                 # frame del mel al secondo (hop 512)
mel = 2 * 128 * mel_fps * D        # due canali, 128 bande

lat_fps = fs / 512 / 8             # ACE-Step v1: tempo / 8
v1 = 8 * 16 * lat_fps * D          # 8 canali, 128 bande / 8 = 16 righe
dr_fps = fs / 2048                 # DiffRhythm: fattore 2048 nel tempo
dr = 64 * dr_fps * D               # 64 canali

print(f"onda stereo a 44100 Hz   {onda:>9.0f} numeri")
print(f"mel, due canali          {mel:>9.0f}   {onda/mel:.0f}x meno dell'onda")
print(f"latente ACE-Step v1      {v1:>9.0f}   {onda/v1:.0f}x meno dell'onda, {mel/v1:.0f}x meno del mel")
print(f"latente DiffRhythm       {dr:>9.0f}   {onda/dr:.0f}x meno dell'onda")
print(f"frame del latente v1     {lat_fps*D:>9.0f}   uno ogni {1000/lat_fps:.1f} ms")
print(f"frame del latente DiffR. {dr_fps*D:>9.0f}   uno ogni {1000/dr_fps:.1f} ms")
```

```text
onda stereo a 44100 Hz    21168000 numeri
mel, due canali            5292000   4x meno dell'onda
latente ACE-Step v1         330750   64x meno dell'onda, 16x meno del mel
latente DiffRhythm          330750   64x meno dell'onda
frame del latente v1          2584   uno ogni 92.9 ms
frame del latente DiffR.      5168   uno ogni 46.4 ms
```

ACE-Step comprime il mel di otto volte su due assi, DiffRhythm comprime l'onda
di 2048 volte nel tempo: le due strade sono diverse, ma arrivano allo stesso
numero di valori, 330.750 per quattro minuti. Il DiT di ACE-Step legge il
latente come una sequenza di 2584 token, uno per frame.

`````{tab} Elementare

Una canzone di quattro minuti si può guardare come una fotografia del suono, il
mel: il tempo scorre in orizzontale, e in verticale si legge quanto forte suona
ogni altezza, dalla più grave alla più acuta. Una canzone stereo ha due
fotografie, una per orecchio. Sono molto lunghe, anche se contengono già
quattro volte meno numeri della registrazione. La diffusione, però, parte da
una nebbia e la toglie un poco alla volta. Il restauratore che fa questo
lavoro, la rete chiamata DiT, dovrebbe ripassare le due fotografie quadratino
per quadratino, decine di volte di seguito. Per questo, prima di tutto, le
fotografie si rimpiccioliscono e si chiudono in una busta, che è il latente.

Rimpicciolendo si perde qualcosa, e per sapere quanto si poteva rimpicciolire
gli autori hanno fatto delle prove. Hanno cominciato riducendo la fotografia di
trentadue volte per lato, ma la canzone che se ne ricavava era troppo rovinata
per essere usata. Con una riduzione di otto volte per lato la fotografia
resta leggibile. Ogni quadratino della copia riassume in otto numeri un blocco
di otto per otto quadratini dell'originale, mentre nelle due fotografie quel
blocco conteneva centoventotto numeri. Nella busta finisce così
[una canzone sessantaquattro volte più leggera della
registrazione]{.pt-matita}: quattro volte per il passaggio dalla registrazione
alla fotografia, sedici per il passaggio dalla fotografia alla busta.

Chi apre la busta, il decoder, deve ricostruire le fotografie a grandezza
naturale, e lo ha imparato in due fasi. Prima si è esercitato soltanto a
copiare. Poi ha lavorato sotto gli occhi di tre critici severi, ciascuno con il
compito di scoprire se la copia era un falso; in questa seconda fase chi chiude
le buste, l'encoder, non cambiava più il suo modo di farlo. Resta l'ultimo
passaggio, dalla fotografia al suono vero, e lo compie il vocoder, preso in
prestito da un altro progetto: è un lettore universale di fotografie del suono,
che legge la fotografia di un orecchio e poi quella dell'altro.

DiffRhythm ha scelto un'altra strada: non passa dalla fotografia e
rimpicciolisce direttamente la registrazione. Per quattro minuti la sua busta
contiene esattamente tanti numeri quanti quella di ACE-Step. Quale delle due
strade convenga resta una questione aperta. Gli autori di ACE-Step raccontano
che nelle loro prove la strada diretta lasciava disturbi acuti nelle voci
generate, forse per il modo in cui l'avevano inserita nel loro addestramento,
e ammettono che le loro buste non si riaprono meglio di quelle dirette. Il
suono ricostruito può soltanto indovinare ciò che la fotografia non contiene,
e infatti la qualità della fotografia e quella del vocoder compaiono fra i
limiti che gli autori dichiarano.

`````

`````{tab} Superiore

Nella configurazione pubblicata il mel ha 128 bande fra 40 Hz e 16 kHz, una
finestra di 2048 campioni e uno spostamento (*hop*) di 512, e si calcola
separatamente per ciascuno dei due canali. Il Music-DCAE segue l'architettura
di DC-AE {cite}`chen2025deep`: è un autoencoder bidimensionale che riduce di un
fattore 8 sia il tempo sia la frequenza (nella configurazione detta f8c8, con 8
canali). Trasforma un mel $2 \times 128 \times n_{\text{mel}}$, con
$n_{\text{mel}} = f_s D / 512$ frame, in un latente
$\mathbf{x} \in \mathbb{R}^{8 \times 16 \times n}$, con $n = rD$ e
$r = f_s / (512 \cdot 8) \approx 10{,}77$ Hz. Lo stadio più profondo
dell'encoder e del decoder è un blocco con attenzione lineare
{cite}`cai2023efficientvit`.

Gli autori motivano il fattore di compressione: una prima configurazione con
compressione 32 su entrambi gli assi (f32c32, 32 canali) produceva un degrado
della qualità giudicato inaccettabile, e si è ripiegato su 8. L'addestramento
si svolge in due fasi: prima la perdita è il solo errore quadratico sul mel;
poi l'encoder viene congelato e il decoder si addestra con l'errore quadratico
più una perdita avversaria, con tre discriminatori. Il mel ricostruito passa al
vocoder universale per la musica di Fish Audio {cite}`liao2024fish`, che il
codice applica ai due canali uno alla volta. Fra i limiti il report parla di un
vocoder monofonico a 32 kHz, mentre la configurazione pubblicata è a 44,1 kHz.

DiffRhythm usa un VAE sull'onda, con latente
$\mathbf{x} \in \mathbb{R}^{64 \times n}$ e un fattore di compressione 2048 nel
tempo, quindi $r = f_s/2048 \approx 21{,}5$ Hz. Gli autori riaddestrano il
decoder perché ricostruisca il file senza perdita anche quando l'audio dato
all'encoder è compresso in MP3, cosa che in addestramento accade con
probabilità $2/3$. Il rapporto fra il numero di valori dell'onda stereo e
quello del latente è lo stesso per le due strade,

$$
\frac{2 f_s D}{8 \cdot 16 \cdot f_s D / 4096}
= \frac{2 f_s D}{64 \cdot f_s D / 2048} = 64 ,
$$

e per ACE-Step si scompone in un fattore 4, dovuto al passaggio al mel, e in un
fattore 16, dovuto all'autoencoder.

Nella ricostruzione il confronto fra le due rappresentazioni non favorisce il
mel: il report ammette che il Music-DCAE non supera il limite di ricostruzione
dei VAE monodimensionali (Tabella 1 del report). La scelta del mel si fonda
quindi non su una misura, ma su un'osservazione degli autori: con varianti
monodimensionali simili a quelle di Stable Audio e di DiffRhythm, le voci
generate presentavano artefatti persistenti ad alta frequenza, che gli autori
stessi attribuiscono, senza esserne certi, a un'integrazione poco riuscita con
la loro procedura di addestramento. [La qualità dell'audio è limitata da due
scelte a monte, il mel e il vocoder]{.pt-matita}, e questo è il primo dei
limiti che il report dichiara.

`````

## Attenzione lineare sul tempo, testo per cross-attention

A ogni passo ogni frame del latente deve tenere conto di tutti gli altri frame,
perché l'attacco del ritornello dipende da come è finita la strofa, e deve
anche leggere il testo. ACE-Step v1 svolge i due compiti con due meccanismi
diversi. Fra i frame usa un’{doc}`attenzione lineare
</AttenzioneLineare/dalla-softmax-alla-ricorrenza>`, che invece di confrontare
i frame a due a due li riassume in una tabella di dimensione fissa; il suo
costo cresce quindi con la durata della canzone, e non con il quadrato della
durata. Per le condizioni usa la cross-attention ordinaria, con la softmax.
Il blocco del DiT viene da Sana {cite}`xie2024sana`, un transformer di
diffusione nato per le immagini ad alta risoluzione.

DiffRhythm ha un DiT più piccolo (sedici strati di larghezza 2048 con trentadue
teste, per 1,1 miliardi di parametri) e non usa la cross-attention
{cite}`ning2025diffrhythm`. Lo stile e il passo temporale vengono sommati in un
unico vettore globale, che si ripete su ogni frame e si concatena lungo i
canali con i fonemi del testo e con il latente rumoroso; il DiT legge poi il
tutto come un solo ingresso. Gli autori dichiarano di non aver ottenuto un
canto intelligibile né con la cross-attention, né con la concatenazione diretta
usata dai sistemi di sintesi vocale che citano. In questi sistemi il testo
intero sta all'inizio, allungato con simboli di riempimento fino alla lunghezza
del latente, senza alcuna indicazione di tempo.

Il rimedio adottato conserva la stessa concatenazione lungo i canali e cambia
soltanto la posizione dei fonemi, che vengono collocati nel tempo. Per ogni
frase $g$ si annota l'istante d'inizio $\tau_g$ (in secondi), e i fonemi
$\mathbf{p}_g$ della frase, $L_g$ in tutto, si scrivono in una sequenza
$\tilde{\boldsymbol{\ell}}$ lunga quanto il latente:

$$
\nu_g = \lfloor \tau_g\, r \rfloor,
\qquad
\tilde{\boldsymbol{\ell}}[\nu_g : \nu_g + L_g] = \mathbf{p}_g,
$$

dove $\nu_g$ è il frame in cui la frase comincia (i frame si contano da 0), $r$
è la frequenza dei frame del latente, e
$\tilde{\boldsymbol{\ell}}[\nu_g : \nu_g + L_g]$ indica gli $L_g$ posti a
partire da $\nu_g$; tutti gli altri posti contengono un simbolo di riempimento.
La sequenza $\tilde{\boldsymbol{\ell}}$ è il testo della canzone disteso
sui frame.

Una frase di venti fonemi, ad esempio, occupa venti frame, circa un secondo, a
partire dal suo inizio, e i frame che restano fino alla frase successiva
contengono il riempimento: la durata dei singoli fonemi non è scritta da
nessuna parte. Durante la generazione servono perciò i tempi d'inizio delle
frasi, come in un testo sincronizzato per il karaoke. Senza questo allineamento
l'intelligibilità crolla e peggiora anche la qualità del suono, mentre la
struttura musicale di base si conserva (Tabella 2 dell'articolo). La formula
non dice che cosa succeda quando una frase ha più fonemi dei frame che mancano
all'inizio della successiva; nel codice pubblicato, in quel caso, la frase
successiva slitta in avanti fino alla fine della precedente.

ACE-Step v1 non riceve i tempi delle frasi: la cross-attention di ogni blocco
consulta l'intera sequenza delle condizioni, e la rete deve scoprire da sé in
quale istante cade ciascuna sillaba.

```python
# Costo dell'attenzione in un blocco del DiT: moltiplicazioni-somme per testa.
n, dk = 2584, 128                  # frame del latente (4 minuti), larghezza di una testa

softmax = 2 * n * n * dk           # QK^T poi A V: n x n punteggi
lineare = 2 * n * dk * dk          # stato S = somma v phi(k)^T, poi lettura
print(f"coppie di istanti (n x n)   {n*n:>11}")
print(f"auto-attenzione softmax     {softmax:>11}")
print(f"auto-attenzione lineare     {lineare:>11}   rapporto n/dk = {n/dk:.1f}")

# la cross-attention resta softmax: n istanti guardano nc token di condizione
for nc in (64, 512, 1 + 256 + 4096):   # l'ultimo e' il tetto: parlante, tag, testo
    cross = 2 * n * nc * dk
    print(f"cross-attention, nc = {nc:>4} {cross:>11}   {cross/softmax:.2f} volte la softmax su n")
```

```text
coppie di istanti (n x n)       6677056
auto-attenzione softmax      1709326336
auto-attenzione lineare        84672512   rapporto n/dk = 20.2
cross-attention, nc =   64    42336256   0.02 volte la softmax su n
cross-attention, nc =  512   338690048   0.20 volte la softmax su n
cross-attention, nc = 4353  2879526912   1.68 volte la softmax su n
```

`````{tab} Elementare

A ogni passo il restauratore ripulisce tutta la canzone insieme, e al suo
interno lavora come un'orchestra di quasi duemilaseicento musicisti: uno per
ogni istante della canzone, cioè uno ogni decimo di secondo. Tanti ne servono
per quattro minuti, la durata della canzone più lunga su cui l'orchestra si è
esercitata. Prima di suonare, ciascun musicista ascolta gli altri, perché
l'attacco del ritornello deve sapere come è finita la strofa: questo ascolto si
chiama attenzione. Se ognuno ascoltasse uno per uno tutti i colleghi, in sala
si farebbero quasi sette milioni di ascolti, e con una canzone lunga il doppio
gli ascolti diventerebbero quattro volte tanti.

Il DiT evita gli ascolti a coppie grazie a una lavagna. Ogni musicista porta
due cartellini, uno da oratore e uno d'ascolto, scritti con numeri mai
negativi: i numeri che sarebbero negativi diventano zero. Con due soli
musicisti e cartellini di due numeri il procedimento si vede per intero. Il
contributo di Anna, quello che ha da far sentire, è un 10, e il suo
cartellino da oratore dice 3 e 0; il contributo di Bruno è un 20, e il suo
cartellino da oratore dice 1 e 2. La lavagna ha una colonna per ciascun numero
dei cartellini. Anna scrive il suo 10 moltiplicato per 3 nella prima colonna e
moltiplicato per 0 nella seconda; Bruno scrive il suo 20 moltiplicato per 1
nella prima e per 2 nella seconda. Ogni colonna somma ciò che riceve: 50 nella
prima, 40 nella seconda. Su un secondo foglio si sommano i soli cartellini da
oratore, e si ottengono 4 e 2.

Chi ascolta legge la lavagna allo stesso modo, con il proprio cartellino
d'ascolto. Con 1 e 0 guarda soltanto la prima colonna: trova 50 sulla lavagna e
4 sul foglio, e 50 diviso 4 fa 12,5. È la media fra 10 e 20 in cui Anna
conta tre volte Bruno. Con 0 e 1 guarda la seconda colonna: 40 diviso 2 fa 20,
e sente soltanto Bruno. Con 1 e 1 li sente alla pari, e trova 15. Il
cartellino d'ascolto stabilisce quanto pesa ciascun collega senza che nessuno
abbia ascoltato nessun altro a coppie, e il risultato è sempre una media. Per
questo i cartellini non possono contenere numeri negativi: in una media ogni
voce conta con un peso positivo o nullo. Nella sala vera ciascun musicista ha
da far sentire centoventotto numeri, e anche i cartellini ne hanno
centoventotto; la lavagna ha quindi centoventotto righe per centoventotto
colonne, ma il procedimento è lo stesso. Questa lavagna è l'attenzione lineare.

Ogni scrittura e ogni lettura richiedono più lavoro di un singolo ascolto,
perché toccano tutta la lavagna, ma se ne fanno tante quanti sono i
musicisti, non quante sono le loro coppie. Con quasi duemilaseicento musicisti
il lavoro diventa così una ventina di volte più piccolo: quasi duemilaseicento
diviso i centoventotto numeri di una riga della lavagna. La lavagna, però,
resta della stessa grandezza qualunque sia la durata della canzone, e [quello
che vi si accumula si impasta]{.pt-matita}; inoltre, con meno di centoventotto
musicisti il guadagno sparisce.

Le parole non stanno in sala ma sul leggio, dove ci sono tre fogli attaccati
in fila: un foglietto con l'impronta della voce da imitare, se c'è,
le indicazioni di stile e il testo cantato. Il leggio non si riassume su una
lavagna: ogni musicista lo legge riga per riga e sceglie quanta attenzione dare
a ciascuna riga, e questa lettura si chiama cross-attention. Finché il leggio
ha meno righe di quanti sono i musicisti, leggerlo richiede meno lavoro
dell'ascolto a coppie che la lavagna ha sostituito; con un testo lunghissimo,
invece, può richiederne di più.

`````

`````{tab} Superiore

Il blocco riprende il Linear DiT di Sana {cite}`xie2024sana`, e il tempo $t$
della diffusione entra modulando la normalizzazione con l'adaLN-single di
PixArt-$\alpha$ {cite}`chen2023pixart`. A differenza di {doc}`adaLN-zero
</ModelliDiffusione/diffusion-transformer>`, che calcola la modulazione in ogni
blocco, l'adaLN-single la calcola una volta per tutti i blocchi, e ciascun
blocco vi somma soltanto una piccola tabella di parametri propri. Il report
presenta l'adaLN-single come una modifica a Sana, ma nel codice pubblicato il
blocco di Sana la usa già. Rispetto a Sana cambiano due cose. La rete
feed-forward usa convoluzioni monodimensionali invece che bidimensionali,
perché dopo il patchify il latente è una sequenza nel tempo; inoltre la
posizione entra con la {doc}`RoPE </Transformers/architettura>`, mentre Sana,
alla risoluzione di base, fa a meno di qualunque codifica di posizione. Le
dimensioni sono 24 blocchi, larghezza 2560, venti teste di larghezza
$d_k = 128$ e una patch di $16 \times 1$: ogni token comprende tutte le sedici
righe di frequenza di un frame, e c'è quindi un token per frame.

Il report fissa a 2584 frame, cioè a quattro minuti, la lunghezza massima delle
sequenze di latente usate in addestramento (Tabella 4). La RoPE è configurata
fino a 32.768 posizioni, e in generazione il codice accetta anche durate
maggiori; soltanto l'extend, la funzione che allunga una canzone, lavora su una
finestra di al più 240 secondi. Oltre i quattro minuti, però, la rete lavora
su sequenze più lunghe di tutte quelle viste in addestramento. La model card
avverte che oltre i cinque minuti la coerenza della struttura può perdersi, ma
non dice come abbia fissato questa soglia.

L'auto-attenzione di ogni blocco è lineare, e non ha maschera perché ogni frame
del latente vede tutti gli altri. La mappa di caratteristiche è
$\phi(\mathbf{x}) = \max(0, \mathbf{x})$, la ReLU di Sana (nel
{doc}`trucco del kernel </AttenzioneLineare/dalla-softmax-alla-ricorrenza>`
compare $\operatorname{elu} + 1$), applicata a query e chiavi dopo la
rotazione della RoPE. Con questa mappa l'uscita della testa nell'istante $i$ è

$$
\mathbf{o}_i = \frac{\mathbf{S}\,\phi(\mathbf{q}_i)}{\mathbf{z}^\top \phi(\mathbf{q}_i)},
\qquad
\mathbf{S} = \sum_{j=0}^{n-1} \mathbf{v}_j\,\phi(\mathbf{k}_j)^\top,
\qquad
\mathbf{z} = \sum_{j=0}^{n-1} \phi(\mathbf{k}_j),
$$

dove $\mathbf{q}_i, \mathbf{k}_j \in \mathbb{R}^{d_k}$ sono la query e la
chiave, già ruotate dalla RoPE, $\mathbf{v}_j \in \mathbb{R}^{d_k}$ è il
valore, e gli istanti $i$ e $j$ sono frame del latente, contati da 0. Poiché
non c'è maschera, $\mathbf{S}$ e $\mathbf{z}$ si calcolano una sola volta per
testa, e tutti gli istanti li leggono. Il costo scende da $O(n^2 d_k)$ a
$O(n\, d_k^2)$, e il cambio conviene se $n > d_k$: qui $n/d_k \approx 20$.

Con la ReLU i pesi $\phi(\mathbf{q}_i)^\top \phi(\mathbf{k}_j)$ non sono mai
negativi, e l'uscita è una media pesata dei valori. Il denominatore,
però, si annulla quando le componenti positive di $\phi(\mathbf{q}_i)$ cadono
tutte dove $\mathbf{z}$ è nullo, ad esempio quando la query non ha componenti
positive; per evitarlo, il codice gli somma una costante di $10^{-15}$. Lo
stato ha dimensione $d_k \times d_k$ per testa, qualunque sia $n$: è il
{doc}`limite dell'accumulo </AttenzioneLineare/dalla-softmax-alla-ricorrenza>`.

La ReLU agisce dopo la rotazione, e non commuta con essa. Siano $\mathbf{q}$ e
$\mathbf{k}$ la query e la chiave prima della RoPE e $\mathbf{R}_i$ la
rotazione della posizione $i$: il peso $\phi(\mathbf{R}_i\mathbf{q})^\top
\phi(\mathbf{R}_j\mathbf{k})$ non si riduce a $\mathbf{q}^\top
\mathbf{R}_{j-i}\,\mathbf{k}$, e dipende dalle due posizioni separatamente. La
proprietà per cui, con la RoPE, l'attenzione vede soltanto la distanza fra due
posizioni vale per il prodotto scalare dei due vettori ruotati, e qui viene
meno; l'informazione sulla posizione arriva comunque ai pesi. Due token bastano
a verificare entrambe le affermazioni: che la lettura di $\mathbf{S}$ e
$\mathbf{z}$ dia la media pesata calcolata a coppie, e che con la ReLU dopo la
rotazione il peso cambi con la posizione, a distanza fissa.

```python
import numpy as np

# 1) Due token, chiavi e query di due numeri gia' passate dalla ReLU.
v = np.array([10.0, 20.0])                    # i valori dei due token
phi_k = np.array([[3.0, 0.0], [1.0, 2.0]])    # phi(k_0), phi(k_1)
S = v @ phi_k                                 # stato: somma di v_j phi(k_j)
z = phi_k.sum(axis=0)                         # normalizzatore: somma di phi(k_j)
print("stato S:", S, "  normalizzatore z:", z)
for phi_q in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0]):
    phi_q = np.array(phi_q)
    lettura = (S @ phi_q) / (z @ phi_q)       # una sola lettura per query
    pesi = phi_k @ phi_q                      # i pesi delle coppie, per confronto
    media = pesi @ v / pesi.sum()
    print(f"phi(q) = {phi_q}: lettura {lettura:5.2f}, "
          f"media pesata a coppie {media:5.2f}, pesi {pesi}")

# 2) RoPE e poi ReLU: il peso dipende ancora dalla sola distanza?
def ruota(x, pos, base=1e6):                  # rope_theta di ACE-Step v1
    ang = pos * base ** (-np.arange(0, len(x), 2) / len(x))
    c, s = np.cos(ang), np.sin(ang)
    y = x.copy()
    y[0::2] = c * x[0::2] - s * x[1::2]
    y[1::2] = s * x[0::2] + c * x[1::2]
    return y

rng = np.random.default_rng(4)
q, k = rng.standard_normal(8), rng.standard_normal(8)
relu = lambda x: np.maximum(0, x)
print("posizioni   senza ReLU   ReLU dopo la rotazione")
for i in (0, 10, 100):
    j = i + 3                                 # sempre la stessa distanza
    nudo = ruota(q, i) @ ruota(k, j)
    con_relu = relu(ruota(q, i)) @ relu(ruota(k, j))
    print(f"{i:>3} e {j:>3}   {nudo:10.4f}   {con_relu:10.4f}")
```

```text
stato S: [50. 40.]   normalizzatore z: [4. 2.]
phi(q) = [1. 0.]: lettura 12.50, media pesata a coppie 12.50, pesi [3. 1.]
phi(q) = [0. 1.]: lettura 20.00, media pesata a coppie 20.00, pesi [0. 2.]
phi(q) = [1. 1.]: lettura 15.00, media pesata a coppie 15.00, pesi [3. 3.]
posizioni   senza ReLU   ReLU dopo la rotazione
  0 e   3       1.0021       1.5249
 10 e  13       1.0021       2.0940
100 e 103       1.0021       0.3297
```

La lettura dello stato coincide con la media pesata calcolata a coppie, i cui
pesi $\phi(\mathbf{q})^\top \phi(\mathbf{k}_j)$ sono stampati accanto. A
distanza fissa, tre frame, il prodotto scalare dei due vettori ruotati vale
1,0021 in ogni posizione, mentre con la ReLU applicata dopo la rotazione il
peso passa da 1,5249 a 2,0940 e poi a 0,3297.

La cross-attention resta softmax, nella forma
$\operatorname{softmax}(\mathbf{Q}\mathbf{K}_c^\top /
\sqrt{d_k})\,\mathbf{V}_c$ con chiavi e valori proiettati dalla matrice delle
condizioni $\mathbf{C} = \mathbf{C}_{\text{parl}} \oplus
\mathbf{C}_{\text{tag}} \oplus \mathbf{C}_{\text{testo}}$, che concatena le tre
sequenze una dopo l'altra e ha $n_c$ righe, una per token (il parlante ne
occupa una). Il suo costo è $O(n\, n_c\, d_k)$: lineare in $n$ a $n_c$ fisso,
ma non trascurabile. Finché il testo è più corto del latente, la
cross-attention costa meno dell'auto-attenzione softmax che la versione lineare
ha sostituito (0,20 volte a 512 token), mentre al limite massimo dichiarato per
l'addestramento (4096 token di testo più 256 di tag e il token del parlante) ne
costa 1,68 volte. Il calcolo è fatto sul limite massimo, non su una canzone
vera.

L'encoder dello stile è umT5 {cite}`chung2023unimax`, congelato, e produce
vettori di 768 dimensioni; il report scrive mT5-base, ma il riferimento che
cita è UniMax, e i file del modello sono quelli di umT5. L'encoder dei testi ha
l'architettura di quello di SongGen {cite}`liu2025songgen` e viene addestrato;
usa il tokenizzatore XTTS VoiceBPE e tratta le scritture non latine (cinese,
giapponese, coreano) attraverso una conversione da grafema a fonema. La voce di
riferimento è un vettore di 512 numeri, ricavato da 10 secondi di voce separata
dall'accompagnamento; in addestramento è soggetta a un dropout del 50%, e nella
messa a punto finale è tolta del tutto. Questa scelta peggiora la clonazione
precisa della voce, ma affida più controllo alla descrizione testuale. Il file
dei pesi del DiT conta 3,31 miliardi di parametri, di cui 87,8 milioni
appartengono a proiettori che servono solo in addestramento; il report e il
nome del repository indicano 3,5.

`````

Poiché ogni passo di diffusione rielabora tutto il latente, il tempo di
generazione dovrebbe crescere con il numero dei passi. Il documento che
accompagna i pesi pubblicati di ACE-Step v1, la *model card*, dichiara la
velocità delle due impostazioni da 27 e 60 passi su tre schede grafiche,
misurata in secondi di canzone prodotti per ogni secondo di calcolo: una
velocità di 12, ad esempio, vuol dire dodici secondi di canzone in un secondo.
Se tutto il tempo dipendesse dai passi, la velocità a 27 passi sarebbe $60/27
\approx 2{,}22$ volte quella a 60. Se si scrive il tempo come somma di una
parte fissa e di una parte proporzionale ai passi, le due velocità dichiarate
bastano a determinare le due parti.

```python
# Velocita' dichiarate nella model card di ACE-Step v1: secondi di audio
# prodotti per secondo di calcolo (RTF, piu' alto e' piu' veloce).
rtf = {"A100": (27.27, 12.27), "RTX 4090": (34.48, 15.63), "RTX 3090": (12.76, 6.48)}

print(f"rapporto fra i passi, 60 / 27: {60 / 27:.2f}")
print("scheda    rapporto fra   parte fissa, ms   frazione del tempo")
print("          le velocita'   per s di audio    coi passi, a 27")
for scheda, (r27, r60) in rtf.items():
    # tempo per secondo di audio = parte fissa + parte per passo * passi:
    # due velocita' fissano i due coefficienti, ma non controllano il modello
    per_passo = (1 / r60 - 1 / r27) / (60 - 27)
    fissa = 1 / r27 - 27 * per_passo      # secondi di calcolo per secondo di audio
    quota = 27 * per_passo * r27          # frazione del tempo che va coi passi
    print(f"{scheda:<9} {r27 / r60:12.2f}   {1000 * fissa:+15.2f}   {quota:17.0%}")
```

```text
rapporto fra i passi, 60 / 27: 2.22
scheda    rapporto fra   parte fissa, ms   frazione del tempo
          le velocita'   per s di audio    coi passi, a 27
A100              2.22             -0.01                100%
RTX 4090          2.21             +0.38                 99%
RTX 3090          1.97            +16.23                 79%
```

I numeri sono dichiarati dagli autori, misurati ciascuno sulla propria scheda
grafica, e servono soltanto a stimare la proporzione. Due velocità determinano
una retta, ma non permettono di controllare che il tempo stia davvero su una
retta, come mostra la parte fissa dell'A100. Questa risulta appena negativa,
cosa impossibile per un tempo, e vuol dire soltanto che è nulla entro gli
arrotondamenti delle cifre dichiarate. Letti in questo modo, i numeri dicono
che sull'A100 e sulla RTX 4090 quasi tutto il tempo dipende dai passi, cioè
dalle valutazioni del DiT. Sulla RTX 3090 la stessa lettura dà una parte fissa
di sedici millesimi di secondo per ogni secondo di canzone, e circa quattro
quinti del tempo legati ai passi. Si tratta di un'inferenza, che vale se il
tempo è davvero una parte fissa più una parte per passo.

## Allineare le rappresentazioni: tenere il testo in rotta

La cross-attention offre alla rete la possibilità di leggere il testo, ma non
la obbliga a farlo. Gli autori descrivono così il rischio: i modelli di
diffusione tendono a imparare prima le strutture ampie, che cambiano
lentamente, come la melodia e la forma del brano, e solo dopo i dettagli fini,
come le sfumature della voce. Senza un riferimento semantico forte, la rete
potrebbe concentrarsi troppo presto sui dettagli vocali e produrre testi non
allineati o omessi. Il rimedio è un termine aggiuntivo nella perdita,
l'allineamento delle rappresentazioni (*representation alignment*), o **REPA**
{cite}`yu2025representation`: uno strato intermedio del DiT, che vede
l'ingresso rumoroso, deve riprodurre, attraverso una piccola rete, le
rappresentazioni calcolate sul dato pulito da un encoder auto-supervisionato,
cioè addestrato senza etichette.

In ACE-Step, secondo il report, lo strato è l'ottavo su 24, e gli encoder
auto-supervisionati sono due, uno per la musica e uno per la voce.
MERT {cite}`li2024mert` è un modello per la musica della famiglia di
{doc}`HuBERT </Audio/rappresentazioni-auto-supervisionate>`, addestrato a
predire le parti mascherate dell'ingresso; mHuBERT-147 {cite}`boito2024mhubert`
è un HuBERT addestrato sul parlato di 147 lingue. Il primo mantiene la rete
attenta alla musica, il secondo alle parole. Gli autori dichiarano che REPA è
utile: senza REPA l'allineamento si degrada, e toglierlo soltanto nella messa a
punto peggiora il risultato. Il report, però, non stampa la tabella del
confronto con e senza REPA.

`````{tab} Elementare

Il restauratore parte da una nebbia e la toglie, passo dopo passo, fino a
ricavarne una canzone. Secondo chi l'ha costruito, ha un difetto da
principiante: impara per prime le cose ampie, la linea della melodia e la forma
del brano, e poi rischia di fissarsi troppo presto sui dettagli. Prima di
sapere con certezza che cosa si sta cantando, si mette a rifinire il timbro di
una vocale, e il risultato è una canzone nitida in cui la strofa dice altro, o
salta una parola.

Per tenerlo sulla strada giusta, mentre si esercita, gli si mettono accanto due
ascoltatori esperti: uno ha passato la vita ad ascoltare musica, l'altro ad
ascoltare parole pronunciate in centoquarantasette lingue. Gli ascoltatori
sentono la canzone vera, senza nebbia, e per ogni istante sanno scrivere che
cosa vi sta succedendo. Il restauratore, invece, ha davanti la canzone ancora
nella nebbia. Ogni volta che la ripulisce sale una torre di ventiquattro piani,
e verso un terzo della salita si ferma e annota che cosa sta capendo, istante
per istante; gli ascoltatori guardano i suoi appunti e dicono quanto somigliano
ai propri.

Gli ascoltatori prendono appunti ciascuno al proprio ritmo, settantacinque e
cinquanta al secondo, mentre il restauratore ne prende undici al secondo. Per
questo i suoi appunti passano prima da un traduttore, che li riscrive nella
lingua di ciascun ascoltatore, e poi si stirano fino a combaciare con il ritmo
dell'uno e dell'altro. Il voto degli ascoltatori è una distanza: vale zero se
gli appunti dicono la stessa cosa, anche se sono scritti più in grande o più in
piccolo, e cresce via via che dicono cose più diverse. Questo voto si somma al
giudizio sul lavoro principale del restauratore, che è togliere la nebbia, e
all'inizio conta altrettanto.

Verso la fine della messa a punto l'ascoltatore delle parole abbassa la voce a
un centesimo, perché a forza di dare retta alle parole il restauratore
rischiava di spegnere gli strumenti. Gli ascoltatori danno soltanto un voto e
non scrivono la canzone, e li si chiama solo mentre il restauratore si
esercita: quando la canzone si genera, non ci sono più. Gli autori sostengono
che senza di loro il restauratore perdeva l'allineamento con il testo.

`````

`````{tab} Superiore

Adottiamo la convenzione del libro, con
$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\boldsymbol{\epsilon}$ e $t = 1$ per
il rumore puro. In questa convenzione la perdita di
{doc}`flow matching </ModelliDiffusione/flow-matching>` è

$$
\mathcal{L}_{\text{FM}} = \mathbb{E}\,\big\lVert
\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{C}) - \mathbf{u} \big\rVert_2^2 ,
\qquad
\mathbf{u} = \boldsymbol{\epsilon} - \mathbf{x}_0 ,
$$

dove $\mathbf{v}_\theta$ è la rete, $\mathbf{u}$ il campo bersaglio e
$\mathbf{C}$ la matrice delle condizioni. Il report scrive la perdita in
un'altra forma: la rete predice la velocità, da questa si ricava una stima del
dato, $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\,\mathbf{v}_\theta$, e l'errore si
misura sul dato. Sostituendo $\mathbf{x}_t$ si trova
$\hat{\mathbf{x}}_0 - \mathbf{x}_0 = -t\,(\mathbf{v}_\theta - \mathbf{u})$; ne
segue che la perdita del report è la stessa perdita sulla velocità, pesata con
$t^2$, che dà poco peso agli istanti vicini al dato pulito e peso pieno al
rumore puro. Il passaggio vale per qualunque uscita della rete; il report non
lo scrive, e lo si verifica numericamente su dati casuali. In queste formule
$t$ è il coefficiente del rumore, che il report chiama $\sigma_t$; in
addestramento lo si estrae da una logit-normale (media 0, deviazione 1) e lo si
sposta verso il rumore con $t \mapsto 3t/(1+2t)$.

Sia $\mathbf{H} \in \mathbb{R}^{n \times 2560}$ lo stato all'uscita di un
blocco intermedio, l'ottavo su 24 secondo il report (il codice lo prende dopo
il blocco di indice 8 contando da zero, cioè dopo il nono). Per
$s \in \{\text{MERT}, \text{mHuBERT}\}$ sia
$\mathbf{Y}_s \in \mathbb{R}^{n_s \times d_s}$ la matrice delle
caratteristiche dell'onda pulita, con righe $\mathbf{y}_{s,i}$. Per i due
encoder $d_s$ vale rispettivamente 1024 e 768, i frame sono 75 e 50 al secondo,
e l'audio entra mono, ricampionato a 24 e 16 kHz. Un proiettore $P_s$ (un MLP
di tre strati con SiLU) porta ogni riga di $\mathbf{H}$ a $d_s$ dimensioni, e
un'interpolazione lineare nel tempo porta le $n$ righe a $n_s$; siano
$\hat{\mathbf{y}}_{s,i}$ le righe del risultato. La perdita di allineamento e
la perdita complessiva sono

$$
\mathcal{L}_{\text{SSL}} = \frac{1}{2} \sum_{s}
\frac{1}{n_s} \sum_{i=0}^{n_s - 1}
\Big( 1 - \cos\big(\mathbf{y}_{s,i},\, \hat{\mathbf{y}}_{s,i}\big) \Big),
\qquad
\mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda_{\text{SSL}}\, \mathcal{L}_{\text{SSL}} ,
$$

dove il coseno è il prodotto scalare dei due vettori diviso per il prodotto
delle loro norme, e quindi non dipende dalla loro lunghezza.

Il peso è $\lambda_{\text{SSL}} = 1$, e la sola componente di mHuBERT scende a
$0{,}01$ negli ultimi 100.000 passi di messa a punto, per non sopprimere gli
strumenti. Il report stampa la formula come media dei soli coseni, senza
l’«uno meno»; minimizzata come perdita, quella forma allontanerebbe le
rappresentazioni invece di avvicinarle. La frase che la introduce, però, parla
di $1 - \cos$, e anche il codice usa $1 - \cos$. Vale quindi la forma con
l’«uno meno», che, con il coseno come similarità, differisce dalla perdita del
REPA originale (l'opposto della similarità media, eq. 8 di
{cite}`yu2025representation`) solo per la costante additiva 1. I proiettori
(87,8 milioni di parametri) servono solo in addestramento.

Due calcoli su dati casuali verificano l'identità fra la perdita sul dato e
quella sulla velocità pesata con $t^2$, e mostrano come si comporta $1 - \cos$
quando gli stati del DiT, undici al secondo, vengono portati con
un'interpolazione lineare alla frequenza dei frame di MERT.

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) La perdita del report, scritta sul dato pulito, e' la perdita sulla
#    velocita' pesata per t^2 (t = coefficiente del rumore).
x0 = rng.standard_normal((6, 40))        # dato pulito
eps = rng.standard_normal((6, 40))       # rumore
t = rng.uniform(0.05, 0.95, size=(6, 1))
v = rng.standard_normal((6, 40))         # una "predizione" qualunque della rete

xt = (1 - t) * x0 + t * eps              # convenzione del libro
u = eps - x0                             # bersaglio: la velocita'
x0_pred = xt - t * v                     # come nel report: v * (-t) + xt

perdita_dato = ((x0_pred - x0) ** 2).sum(axis=1)
perdita_vel = (t[:, 0] ** 2) * ((v - u) ** 2).sum(axis=1)
print("le due perdite coincidono:", np.allclose(perdita_dato, perdita_vel))

# 2) La perdita REPA: 1 - coseno, dopo aver portato gli stati del DiT
#    alla frequenza dei frame di MERT (interpolazione lineare).
r_dit, r_mert, finestra = 10.77, 75, 5.0     # frame al secondo; secondi
n_dit, n_mert = round(r_dit * finestra), round(r_mert * finestra)
print("frame del DiT e di MERT nella stessa finestra:", n_dit, n_mert)

tt = np.linspace(0, 1, n_mert)
y = np.stack([np.sin(2 * np.pi * f * tt + p)
              for f, p in [(1, 0.0), (2, 1.0), (3, 2.0), (1.5, 0.5)]], axis=1)

def porta_alla_frequenza(h, n_out):
    xs = np.linspace(0, 1, len(h))
    xo = np.linspace(0, 1, n_out)
    return np.stack([np.interp(xo, xs, h[:, c]) for c in range(h.shape[1])], axis=1)

def uno_meno_coseno(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (1 - (a * b).sum(axis=1)).mean()

h_buono = porta_alla_frequenza(y[np.linspace(0, n_mert - 1, n_dit).astype(int)], n_mert)
h_a_caso = porta_alla_frequenza(rng.standard_normal((n_dit, 4)), n_mert)
print(f"1 - coseno, stati coerenti     {uno_meno_coseno(h_buono, y):.4f}")
print(f"1 - coseno, stati a caso       {uno_meno_coseno(h_a_caso, y):.4f}")
print(f"solo il coseno, coerenti       {1 - uno_meno_coseno(h_buono, y):.4f}")
```

```text
le due perdite coincidono: True
frame del DiT e di MERT nella stessa finestra: 54 375
1 - coseno, stati coerenti     0.0002
1 - coseno, stati a caso       0.9690
solo il coseno, coerenti       0.9998
```

Con stati coerenti la distanza $1 - \cos$ è quasi zero, con stati a caso è
vicina a uno; la media dei soli coseni, la forma stampata nel report, vale
invece 0,9998 sugli stati coerenti, e andrebbe massimizzata. Il segnale
di prova cambia lentamente, con poche oscillazioni in cinque secondi, e
l'interpolazione da undici a settantacinque frame al secondo lo ricostruisce
quasi per intero: un dettaglio più rapido di un frame del DiT, interpolando,
non si recupera.

`````

## Modificare senza rigenerare: variazioni, repaint, FlowEdit

Un modello di {doc}`flow matching </ModelliDiffusione/flow-matching>` trasforma
il rumore nella canzone percorrendo al contrario, passo dopo passo, la
direzione che la rete indica in ogni punto, cioè la velocità
$\mathbf{v}_\theta$, che punta verso il rumore: in termini tecnici, integra
all'indietro un'equazione differenziale. Il procedimento offre quindi tre punti
in cui intervenire: il rumore di partenza, il latente a ogni passo e la
velocità stessa. ACE-Step v1 ne ricava tre funzioni di modifica
{cite}`gong2025acestep`. Le **variazioni** cambiano il rumore di partenza; il
**repaint** impone a ogni passo la parte di canzone che si vuole conservare; la
modifica del testo con **FlowEdit** {cite}`kulikov2025flowedit` cambia le
parole cantate e lascia invariati melodia, voce e accompagnamento.

`````{tab} Elementare

La canzone nasce da una nebbia, e la forma della nebbia decide come sarà. Se
riparti dalla stessa nebbia e il restauratore non ne aggiunge di nuova lungo la
strada, ottieni la stessa canzone. Per averne una variante mescoli la nebbia di
partenza con un'altra, regolando la miscela con una manopola che compie un
quarto di giro: a un estremo c'è soltanto la nebbia vecchia, all'altro soltanto
quella nuova. La miscela, però, non si fa nel modo più ovvio. A metà corsa
verrebbe da versare metà dell'una e metà dell'altra; ma le due nebbie sono
indipendenti, e dove una si addensa l'altra spesso si dirada. Se le si mescola
a metà, i loro grumi si compensano in parte, e la nebbia diventa più rada di
entrambe, diversa da tutte quelle che il restauratore ha visto mentre imparava.
La manopola, invece, prende un po’ di più di ciascuna: a metà corsa sette
decimi dell'una e sette decimi dell'altra, quanto basta perché la nebbia resti
spessa come prima. Nello spessore, infatti, contano i quadrati delle parti:
sette decimi per sette decimi fa quarantanove centesimi, e due volte
quarantanove centesimi fa quasi uno. Girando la manopola cambia così soltanto
quanto la nebbia nuova somiglia alla vecchia.

Per rifare un solo pezzo, segni sulla canzone il tratto da rifare e tieni da
parte l'originale. Poi annebbi tutta la canzone, tanto più quanto più vuoi
cambiare quel tratto: la manopola è la stessa delle varianti. Da lì il
restauratore ripulisce come al solito, tutta la canzone insieme. Dopo ogni suo
passo, però, fuori dal tratto segnato tu cancelli quello che ha fatto e rimetti
l'originale, annebbiato quanto lo è in quel momento tutto il resto e sempre con
la stessa nebbia. Dentro il tratto il lavoro resta suo: lì inventa, e vede
quello che sta intorno. Alla fine, fuori dal tratto, c'è l'originale com'era.

In questo procedimento nessuno misura quanto il risultato si allontani da ciò
che si vuole, per correggerlo passo dopo passo come fa la
{doc}`guida con una misura </ModelliDiffusione/guida>`: la parte conosciuta si
rimette al suo posto, senza nessuna correzione. Allungare una canzone è lo
stesso procedimento, con il tratto segnato oltre la fine o prima dell'inizio,
dove non c'è un originale da rimettere. Il restauratore, però, non si è mai
esercitato in questo modo, e la parte rimessa a ogni passo non sa niente di
quella che lui sta inventando: per questo le giunzioni possono sentirsi.

Per cambiare una parola del testo senza toccare melodia e voce non si cerca la
nebbia da cui la canzone sarebbe nata: si parte dalla canzone com'è, e se ne fa
una copia da ritoccare un poco alla volta. A ogni passo l'originale e la
copia si annebbiano allo stesso modo, con la stessa nebbia fresca. Poi si
chiedono al restauratore due cose: in quale direzione ripulirebbe l'originale
annebbiato, con il testo vecchio, e in quale direzione ripulirebbe la copia
annebbiata, con il testo nuovo. Dove le due risposte coincidono, e per una
parola cambiata dovrebbero coincidere quasi dappertutto (nella melodia, nella
voce, negli strumenti), la differenza è zero e la copia resta ferma. Dove
differiscono, sulle sillabe da cambiare, la copia si sposta di quel tanto,
nella direzione che il testo nuovo richiede in più rispetto al vecchio. In
questo modo la copia si allontana dall'originale soltanto dove cambiano le
parole. Poiché la nebbia è nuova a ogni passo, si possono provare più nebbie e
fare la media delle differenze. Il procedimento è pensato per piccoli ritocchi:
per una riscrittura ampia se ne fanno diversi, uno dopo l'altro.

`````

`````{tab} Superiore

**Variazioni.** Con i campionatori deterministici della pipeline (Eulero e
Heun) l'integrazione è quella di un'ODE, quindi lo stesso rumore di partenza
$\boldsymbol{\epsilon}^{\text{src}}$ produce sempre la stessa canzone. Il
campionatore stocastico che la pipeline offre accanto a questi (`pingpong`)
aggiunge rumore nuovo a ogni passo, e in quel caso il rumore di partenza, da
solo, non determina il risultato. Per variare la canzone, il
rumore di partenza diventa

$$
\boldsymbol{\epsilon}' = \cos\gamma\,\boldsymbol{\epsilon}^{\text{src}} +
\sin\gamma\,\boldsymbol{\epsilon}^{\text{nuovo}},
\qquad \gamma = \eta\,\frac{\pi}{2},
$$

dove $\boldsymbol{\epsilon}^{\text{nuovo}}$ è un rumore indipendente e $\eta
\in [0, 1]$ è la forza della variazione (nel codice `retake_variance`). Poiché
le due gaussiane standard sono indipendenti, componente per componente si ha
$\operatorname{Var}(\boldsymbol{\epsilon}') = \cos^2\gamma + \sin^2\gamma = 1$,
e la correlazione con $\boldsymbol{\epsilon}^{\text{src}}$ è $\cos\gamma$: con
$\eta = 0$ si riottiene la canzone, con $\eta = 1$ se ne sceglie un'altra. La
media pesata $(1-\eta)\,\boldsymbol{\epsilon}^{\text{src}} +
\eta\,\boldsymbol{\epsilon}^{\text{nuovo}}$ ha varianza $(1-\eta)^2 + \eta^2$,
che per $\eta = 1/2$ vale $1/2$: un rumore troppo piccolo, fuori da ciò che la
rete ha visto in addestramento. La forma con seno e coseno è quella con cui
TrigFlow interpola fra dato e rumore, $\cos\gamma\,\mathbf{x}_0 +
\sin\gamma\,\boldsymbol{\epsilon}$ con $\gamma \in [0, \pi/2]$
{cite}`lu2025simplifying`.

```python
import numpy as np

rng = np.random.default_rng(7)
n = 200_000                          # numeri estratti per ogni rumore
eps_src = rng.standard_normal(n)     # il rumore con cui e' nata la canzone
eps_nuovo = rng.standard_normal(n)   # un rumore nuovo

print("forza  cos   sin   varianza  correlazione  varianza della media pesata")
for eta in (0.2, 0.5, 0.8):
    angolo = eta * np.pi / 2
    nuovo = np.cos(angolo) * eps_src + np.sin(angolo) * eps_nuovo
    ingenuo = (1 - eta) * eps_src + eta * eps_nuovo
    corr = np.corrcoef(eps_src, nuovo)[0, 1]
    print(f"{eta:5.1f}  {np.cos(angolo):.3f} {np.sin(angolo):.3f}"
          f"  {nuovo.var():8.3f}  {corr:12.3f}  {ingenuo.var():27.3f}")
```

```text
forza  cos   sin   varianza  correlazione  varianza della media pesata
  0.2  0.951 0.309     0.998         0.951                        0.679
  0.5  0.707 0.707     0.997         0.707                        0.498
  0.8  0.309 0.951     0.997         0.309                        0.678
```

Con seno e coseno la varianza resta pari a uno per ogni forza, e la
correlazione con il rumore di partenza vale $\cos\gamma$ (0,951, 0,707,
0,309), mentre con la media pesata la varianza scende, e a metà strada vale
la metà. In quel punto i due pesi valgono entrambi
$\cos(\pi/4) = \sin(\pi/4) \approx 0{,}707$.

**Repaint.** Si fissa una maschera sui frame del latente, che cadono uno ogni
92,9 ms. Siano $\mathbf{x}^{\text{src}}_0$ il latente della canzone da
ritoccare e $\boldsymbol{\epsilon}$ un rumore estratto una volta sola e tenuto
fisso per tutta la traiettoria (nel codice, dentro la maschera, è il rumore
$\boldsymbol{\epsilon}'$ delle variazioni). Con forza $\eta$ e $N$ passi, il
codice salta i primi $\lfloor N(1-\eta) \rfloor$ passi e parte da
$\mathbf{x}^{\text{src}}_t = (1-t)\,\mathbf{x}^{\text{src}}_0 +
t\,\boldsymbol{\epsilon}$, al livello di rumore di quel passo: con $\eta = 1$
riparte dal rumore puro, con $\eta$ piccolo da un originale con poco rumore. A
ogni passo, dopo il passo di Eulero, il latente fuori dalla maschera si
sostituisce con $\mathbf{x}^{\text{src}}_t$ al livello di rumore a cui il passo
è arrivato, sempre con lo stesso $\boldsymbol{\epsilon}$; dentro la maschera la
rete genera, vedendo il contesto. A $t = 0$, fuori dalla maschera, resta
l'originale.

Questo non è l'inpainting {doc}`per guida </ModelliDiffusione/guida>`: in
quello si deriva una misura rispetto alla stima del dato pulito e si spinge il
campione con il gradiente, mentre qui non ci sono né misura né gradiente, e la
parte nota viene imposta invece che inseguita. Lo schema è quello di RePaint
{cite}`lugmayr2022repaint`, salvo il rumore, che RePaint estrae di nuovo a ogni
passo e che qui resta fisso. Lo stesso lavoro ne ha descritto il difetto sulle
immagini: la parte nota si rimette senza tener conto di quella generata, e il
bordo non si armonizza mai del tutto, perché a ogni passo il problema si
ripresenta. Per attenuarlo, RePaint riporta più volte il campione indietro, con
rumore nuovo, e lo rigenera prima di avanzare; la pipeline di ACE-Step non lo
fa. L’**extend** è lo stesso meccanismo, con la maschera oltre i bordi del
brano. Né il repaint né l'extend sono addestrati con maschere (il report, sotto
il nome «extend», raggruppa la continuazione e l'inpainting, e scrive che
nessuno dei due è integrato nativamente nell'addestramento), e la model card
segnala transizioni innaturali nelle giunzioni di entrambi.

**FlowEdit.** Senza invertire il campionamento, cioè senza cercare il rumore da
cui la canzone sorgente sarebbe nata, si integra un'ODE che porta direttamente
da $\mathbf{x}^{\text{src}}_0$ alla canzone con il testo nuovo. Con
$\mathbf{x}^{\text{src}}_t = (1-t)\,\mathbf{x}^{\text{src}}_0 +
t\,\boldsymbol{\epsilon}$ e $\mathbf{x}^{\text{tar}}_t =
\mathbf{x}^{\text{FE}}_t + \mathbf{x}^{\text{src}}_t -
\mathbf{x}^{\text{src}}_0$, la traiettoria $\mathbf{x}^{\text{FE}}$ parte da
$\mathbf{x}^{\text{FE}}_1 = \mathbf{x}^{\text{src}}_0$ e si muove, mentre $t$
scende, secondo la differenza media fra le due velocità,

$$
\frac{d\mathbf{x}^{\text{FE}}_t}{dt} = \mathbb{E}_{\boldsymbol{\epsilon}}\Big[
\mathbf{v}_\theta\big(\mathbf{x}^{\text{tar}}_t, t,
\mathbf{C}_{\text{nuovo}}\big) -
\mathbf{v}_\theta\big(\mathbf{x}^{\text{src}}_t, t,
\mathbf{C}_{\text{vecchio}}\big)
\Big],
$$

dove $\mathbf{C}_{\text{vecchio}}$ e $\mathbf{C}_{\text{nuovo}}$ sono le
condizioni con il testo vecchio e con quello nuovo. Il valore atteso si stima a
ogni passo con una o poche estrazioni nuove di $\boldsymbol{\epsilon}$ (nel
codice di ACE-Step, per impostazione predefinita, una sola), e il punto
d'arrivo $\mathbf{x}^{\text{FE}}_0$ è la canzone modificata. Il report dichiara
il metodo ottimizzato per piccoli segmenti; per modifiche ampie si concatenano
più ritocchi successivi.

Il report descrive anche altre funzioni costruite sullo stesso modello. Due
sono adattatori {doc}`LoRA </Transformers/post-training>`: Lyric2Vocal,
addestrato sulla sola voce, e Text2Sample, addestrato su campioni strumentali.
Altri due sono adattatori {doc}`ControlNet
</ModelliDiffusione/stable-diffusion>`, StemGen e Singing2Accompaniment, che
nel rilascio della v1 non sono pubblicati.

`````

Fra i limiti, gli autori dichiarano per primo quello della qualità, vincolata
dall'autoencoder sul mel e dal vocoder. Anche l'aderenza allo stile e al testo
si può ancora migliorare, e a volte l'esito della generazione dipende dal caso:
per ottenere i risultati migliori possono servire più tentativi. La model card
aggiunge altre avvertenze: oltre i cinque minuti, cioè un minuto oltre la
lunghezza massima vista in addestramento, la coerenza della struttura può
perdersi; il canto è grossolano e povero di sfumature; le prestazioni cambiano
da una lingua all'altra.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una canzone si genera tutta insieme: la busta, cioè il latente, parte come
  una nebbia, e a ogni passo il restauratore la rielabora per intero, in 27 o
  60 passi per ACE-Step v1 e in 32 per DiffRhythm, qualunque sia la durata.
- La busta è sessantaquattro volte più leggera della registrazione, e il suono
  ricostruito può soltanto indovinare ciò che la busta non contiene.
- I musicisti, uno per istante, non si ascoltano a coppie: scrivono su una
  lavagna comune e la leggono ciascuno con il proprio cartellino, e sulla
  lavagna i dettagli si impastano. Il testo sta su un leggio, che ogni
  musicista legge per intero.
- Due ascoltatori esperti, uno di musica e uno di parole, secondo gli autori
  mantengono il restauratore attento alla musica e al testo; li si chiama
  soltanto durante l'addestramento.
- Si può variare la canzone (mescolando la nebbia di partenza con un'altra,
  senza farla diradare), rifarne un pezzo (rimettendo a ogni passo, fuori dal
  tratto da rifare, l'originale annebbiato) e cambiare una parola (spostando la
  copia soltanto dove il testo nuovo richiede una direzione diversa da quella
  del vecchio). Il restauratore non si è mai esercitato con una parte imposta,
  e per questo le giunzioni possono sentirsi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il latente ha 330.750 valori per quattro minuti, sia per il mel compresso di
  ACE-Step v1 ($8 \times 16 \times n$, $r \approx 10{,}77$ Hz) sia per il VAE
  sull'onda di DiffRhythm ($64 \times n$, $r \approx 21{,}5$ Hz). Il passaggio
  per il mel è un limite dichiarato dagli autori.
- L'auto-attenzione di ACE-Step v1 è lineare, con $\phi = \max(0, \cdot)$
  applicata dopo la RoPE (che così non produce più pesi dipendenti dalla sola
  distanza) e costo $O(n\,d_k^2)$; la cross-attention verso le condizioni
  resta softmax, come in Sana, con costo $O(n\,n_c\,d_k)$. Le sequenze di
  addestramento arrivano a 2584 frame, quattro minuti. DiffRhythm scrive
  i fonemi della frase $g$ a partire dal frame
  $\nu_g = \lfloor \tau_g r \rfloor$.
- $\mathcal{L} = \mathcal{L}_{\text{FM}} +
  \lambda_{\text{SSL}}\mathcal{L}_{\text{SSL}}$, dove
  $\mathcal{L}_{\text{SSL}}$ è la media della distanza $1 - \cos$ fra lo stato
  di un blocco intermedio, proiettato e interpolato, e le caratteristiche di
  MERT e mHuBERT. Verso la fine della messa a punto il peso di mHuBERT scende
  a 0,01.
- Le variazioni usano $\boldsymbol{\epsilon}' =
  \cos\gamma\,\boldsymbol{\epsilon}^{\text{src}} +
  \sin\gamma\,\boldsymbol{\epsilon}^{\text{nuovo}}$, con $\gamma = \eta\pi/2$
  e varianza 1. Il repaint parte dall'originale rumoroso e sostituisce la
  parte nota a ogni passo, con un rumore fisso e senza gradiente, come RePaint
  ma senza ricampionare, e non è addestrato con maschere. FlowEdit muove il
  campione secondo la differenza media di due velocità.
```
`````

In nessuna delle due strade un modello decide in anticipo dove cadrà ciascuna
sillaba: DiffRhythm si fa indicare dall'utente almeno l'istante in cui comincia
ogni frase, mentre ACE-Step v1 scopre la posizione delle sillabe durante la
generazione. In seguito il gruppo di ACE-Step ha spostato questa decisione
prima della diffusione, affidandola a un modello di linguaggio
{cite}`gong2026acestep`: è la strada del
{doc}`progetto che viene prima del suono
</GenerazioneMusica/prima-il-progetto>`.
