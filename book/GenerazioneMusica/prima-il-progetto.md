---
titolo_ricerca: "ACE-Step 1.5: pianificare una canzone prima di generarla"
descrizione: "Un modello di linguaggio scrive lo schizzo di una canzone e un
  transformer di diffusione lo rende in suono: distillazione a otto passi,
  rinforzo, come si misura una canzone e che cosa resta aperto."
---
# Prima il progetto, poi il suono

Chi scrive una canzone, di solito, prima di prendere la chitarra prende un
foglio. Ci annota lo schema (strofa, ritornello, seconda strofa, ritornello,
ponte, ritornello finale), il tempo, a volte la tonalità, e a margine le parole
di cui è già sicuro. Nessuna nota è ancora stata suonata, e la seconda strofa
può essere vuota. Eppure da quel foglio così scarno dipendono
le cose che nessuna rifinitura successiva può recuperare: che il
ritornello arrivi al momento giusto, che la canzone duri quanto doveva durare,
che a metà non ricominci da capo.

Il testo di una canzone non dice in quale istante cade ciascuna sillaba, e
ogni sistema ha risolto il problema a modo suo. In Vocaloid e in DiffSinger la
partitura stabilisce la posizione di ogni sillaba ({doc}`la voce che canta
</GenerazioneMusica/la-voce-che-canta>`). In Jukebox la impara un meccanismo di
attenzione, mentre in YuE la determina la struttura, sezione per sezione
({doc}`la canzone come
linguaggio </GenerazioneMusica/la-canzone-come-linguaggio>`). DiffRhythm colloca
i fonemi di ogni frase nel frame in cui la frase comincia ({doc}`tutta la
canzone insieme </GenerazioneMusica/tutta-la-canzone-insieme>`). ACE-Step 1.5
{cite}`gong2026acestep` risponde in un altro modo, preparando un progetto in
anticipo. Un {doc}`modello di linguaggio </Transformers/llm>`, lo stesso tipo di
rete che in un chatbot scrive una parola dopo l'altra, stende lo schizzo della
canzone. Poi un {doc}`transformer di diffusione
</ModelliDiffusione/diffusion-transformer>` ne ricava il suono: è una pila di
strati di attenzione che parte dal rumore e lo rimuove da tutta la canzone
insieme.

I due modelli hanno compiti diversi. Il **pianificatore** lavora su pochissima
informazione e la produce in fila, un elemento dopo l'altro; il **renderer**
lavora su moltissima informazione e tratta tutta la canzone insieme.
Cominciamo dal renderer, la parte che cambia di più rispetto alla prima versione
di ACE-Step; passiamo poi al pianificatore e alle tecniche che rendono il
sistema veloce e fedele alla richiesta, la distillazione e il rinforzo;
chiudiamo con il modo in cui si misura una canzone e con ciò che nessuna misura
garantisce ancora.

## Il renderer cambia pelle: dal mel all'onda

Nella prima versione di ACE-Step, quella descritta nella sezione sulla
{doc}`diffusione su tutta la canzone
</GenerazioneMusica/tutta-la-canzone-insieme>`, il transformer di diffusione
lavorava su un mel-spettrogramma compresso, una rappresentazione del
suono in cui il tempo scorre in orizzontale e le altezze stanno in verticale.
Un vocoder, una rete dedicata a questo compito, ricavava poi l'onda dal
mel-spettrogramma. Gli autori indicano proprio nel mel-spettrogramma il
limite della fedeltà acustica della prima versione {cite}`gong2026acestep`, e
per questo nella 1.5 il mel-spettrogramma e il vocoder spariscono.

Al posto del mel-spettrogramma c'è un autoencoder variazionale monodimensionale
che lavora direttamente sull'onda: riceve audio stereo a 48 kHz e lo comprime
in un latente di 64 canali a 25 frame al secondo {cite}`gong2026acestep`. Il
latente è la versione compressa del suono, da cui il decoder dell'autoencoder
ricostruisce l'onda; ogni suo frame è una colonna di 64 numeri e rappresenta un
venticinquesimo di secondo.

L'articolo parla di una compressione di 1920 volte, e il numero è corretto se si
guarda il passo nel tempo. I fattori di sottocampionamento della configurazione
sono 2, 4, 4, 6 e 10, e il loro prodotto è 1920: per questo 48.000 campioni al
secondo diventano 25 frame. La quantità di numeri, però, si riduce molto meno,
perché ogni frame del latente è una colonna di numeri e non un singolo
campione: per ogni secondo si passa dai 96.000 campioni dei due canali ai
$64 \cdot 25 = 1600$ numeri del latente, cioè 60 volte meno.

Cambia poi l'attenzione, il meccanismo con cui ogni posizione della
sequenza guarda le altre e stabilisce quanto ciascuna conta per lei. Nella
prima versione l'auto-attenzione era lineare, con un costo che cresceva in
proporzione alla durata. Nella 1.5 torna l'attenzione classica, con la
softmax, il cui costo cresce invece con il quadrato della durata; per
contenerlo, gli autori alternano strati di tipo diverso
{cite}`gong2026acestep`. Metà degli strati guarda soltanto un intorno di ogni
posizione, una {doc}`finestra scorrevole </Transformers/confronti>`, e coglie
così i dettagli locali, come l'attacco di una nota; l'altra metà guarda la
canzone intera, e tiene insieme ritmo e melodia dall'inizio alla fine. Le
condizioni, cioè la descrizione, il timbro e il testo, entrano come nella prima
versione attraverso la cross-attention, l'attenzione con cui la canzone guarda
una sequenza diversa da sé.

```python
# Dal brano ai numeri che la rete vede: quattro minuti di canzone
D = 240                                   # durata in secondi

onda = 48000 * 2 * D                      # onda stereo a 48 kHz
latente = 64 * 25 * D                     # 64 canali a 25 frame al secondo
token_dit = int(12.5 * D)                 # dopo la patch di 2 frame: 12,5 al secondo
codici = 5 * D                            # i codici del pianificatore, 5 al secondo

print("onda stereo 48 kHz          ", f"{onda:>11,}".replace(",", "."))
print("latente 64 x 25 Hz          ", f"{latente:>11,}".replace(",", "."),
      f"  ({onda / latente:.0f}x meno numeri)")
print("passo nel tempo              ", f"{48000 // 25}x  (48000 campioni / 25 frame)")
print("token del DiT               ", f"{token_dit:>11,}".replace(",", "."))
print("codici del pianificatore    ", f"{codici:>11,}".replace(",", "."))

# Attenzione a finestra contro attenzione globale, in coppie token-token.
# Nel codice la finestra e' bidirezionale, |i-j| <= w: ogni token ne vede
# w prima e w dopo, salvo ai bordi della canzone.
n, w = token_dit, 128
globali = n * n
a_finestra = n * (2 * w + 1) - w * (w + 1)
print()
print(f"{'coppie in uno strato globale':<32}{globali:>11,}".replace(",", "."))
print(f"{'coppie in uno strato a finestra':<32}{a_finestra:>11,}".replace(",", "."))
print(f"{'rapporto':<32}{globali / a_finestra:>11.1f}")
print(f"{'finestra per parte, in secondi':<32}{w / 12.5:>11.2f}")

# Dieci minuti, la durata massima dichiarata: negli strati globali
# le coppie crescono con il quadrato della durata
n10 = int(12.5 * 600)
coppie10 = f"{n10 * n10:>11,}".replace(",", ".")
print(f"{'coppie globali a dieci minuti':<32}{coppie10}")

# GQA: 16 teste di query, 8 di chiavi e valori
print("teste di chiavi e valori / teste di query:", 8 / 16)
```

```text
onda stereo 48 kHz            23.040.000
latente 64 x 25 Hz               384.000   (60x meno numeri)
passo nel tempo               1920x  (48000 campioni / 25 frame)
token del DiT                      3.000
codici del pianificatore           1.200

coppie in uno strato globale      9.000.000
coppie in uno strato a finestra     754.488
rapporto                               11.9
finestra per parte, in secondi        10.24
coppie globali a dieci minuti    56.250.000
teste di chiavi e valori / teste di query: 0.5
```

Una canzone di quattro minuti corrisponde a 3.000
{doc}`token </ModelliDiffusione/diffusion-transformer>` del transformer, perché
ogni token riunisce due frame del latente e i token sono quindi 12,5 al
secondo. Uno strato globale confronta fra loro tutte le coppie di token, nove
milioni in tutto. Nel codice pubblicato la finestra è simmetrica: ogni
token guarda i 128 token che lo precedono e i 128 che lo seguono. Uno strato a
finestra confronta quindi 754.488 coppie, quasi dodici volte meno, e la sua
finestra copre 10,24 secondi da una parte e 10,24 dall'altra. A collegare le
posizioni più lontane sono gli strati globali, il cui costo però resta
elevato: a dieci minuti, la durata massima dichiarata dagli autori, uno strato
globale confronta più di cinquantasei milioni di coppie.

`````{tab} Elementare

A rifinire la canzone è un'arrangiatrice, il cui compito è togliere la nebbia:
riceve una registrazione coperta di rumore e la ripulisce con più passate,
ciascuna su tutta la canzone insieme. Nella prima versione lavorava su una
fotografia del suono, e alla fine qualcun altro doveva ritradurre quella
fotografia in musica, indovinando ciò che la fotografia non mostrava. Adesso
lavora direttamente sulla registrazione, chiusa in una busta sessanta volte più
leggera, e il suono esce dalla busta senza che nessuno debba tradurlo.

A ogni passata, poi, ascolta la canzone in due modi, alternandoli. Quando
ascolta da vicino, confronta ogni istante soltanto con i dieci secondi che lo
precedono e i dieci che lo seguono: le bastano per sentire se un colpo di
batteria è netto o se una consonante cade al suo posto. Quando ascolta da
lontano, confronta ogni istante con tutta la canzone, e così si accorge se il
ritornello finale ha lo stesso passo del primo.

L'ascolto da vicino richiede poco lavoro, perché per ogni istante i confronti
sono circa duecentocinquanta invece di tremila. Quello da lontano, invece,
comporta tutti i confronti, e il loro numero cresce in fretta con la durata:
una canzone di dieci minuti chiede più di sei volte i confronti di una canzone
di quattro.

`````

`````{tab} Superiore

Il renderer genera il latente $\mathbf{x}$ del VAE, con 64 canali a 25 Hz, e il
decoder lo riporta all'onda senza passare per il mel-spettrogramma. È un DiT di
24 strati, con larghezza 2048 e 16 teste di dimensione 128. L'articolo dichiara
circa due miliardi di parametri {cite}`gong2026acestep`; nei pesi pubblicati
del modello turbo (la versione distillata, che genera in otto passi) il
transformer ne ha 1,575 miliardi e il modulo che codifica i testi e il timbro
0,608, per cui la cifra dell'articolo si ottiene sommando anche quest'ultimo.

Tutti gli strati usano la *grouped query attention*
({doc}`GQA </Transformers/attenzione-in-pratica>`), con 16 teste di query e 8
teste di chiavi e valori: ogni coppia di teste di query condivide le stesse
chiavi e gli stessi valori. Contando gli strati da uno, quelli dispari sono a
finestra scorrevole e quelli pari sono globali. Nel codice pubblicato la
finestra è bidirezionale: il token $i$ guarda il token $j$ se e solo se
$|i-j| \le w$, con $w = 128$. Su $n$ token uno strato globale valuta $n^2$
coppie, mentre uno strato a finestra ne valuta

$$
n\,(2w+1) - w\,(w+1),
$$

cioè $2w+1$ coppie per ogni token, meno quelle che ai bordi cadrebbero fuori
dalla sequenza. Contando le posizioni da zero, il token in posizione $i < w$ ne
perde $w - i$ a sinistra, e lo stesso accade a destra: mancano quindi
$w(w+1)/2$ coppie per lato. La formula vale per $n \ge w$, e con $n = 3000$
restituisce le 754.488 coppie del calcolo.

Il costo dell'attenzione è quindi $O(n^2 d)$ negli strati globali e $O(nwd)$ in
quelli a finestra, dove $d$ è la larghezza del modello. Poiché gli strati
globali sono metà della pila, il costo complessivo resta quadratico in $n$:
per dieci minuti, la durata massima dichiarata, $n$ sale a 7.500 e uno strato
globale valuta 56.250.000 coppie.

In un DiT la GQA non serve ad alleggerire una cache dell'auto-attenzione,
perché una cache del genere non esiste: a ogni passo di diffusione la sequenza
cambia per intero. La GQA dimezza invece le chiavi e i valori che ogni strato
calcola e tiene in memoria (il rapporto 0,5 del calcolo), sia in
auto-attenzione sia in cross-attention; non dimezza però le coppie valutate,
che restano $n^2$ per ogni testa di query. Nella cross-attention, al contrario,
il codice calcola chiavi e valori una volta sola e li riusa a ogni passo,
perché le condizioni non cambiano.

L'ingresso del DiT ha $3 \cdot 64 = 192$ canali per frame, perché concatena sui
canali il latente rumoroso $\mathbf{x}_t$, il latente sorgente (lo schizzo da
seguire o il brano di partenza) e una maschera. Una convoluzione con passo 2,
detta *patchify*, riunisce due frame in un token, e la sequenza scende così a
12,5 token al secondo. Le condizioni sono le righe di una matrice $\mathbf{C}$,
che concatena lungo la sequenza tre parti: la didascalia, codificata da un
piccolo modello Qwen3, distribuito in un file a parte, che aggiunge altri 0,6
miliardi di parametri; i testi, codificati da un encoder di 8 strati; il
timbro, codificato da un encoder di 4. Il DiT legge $\mathbf{C}$ attraverso la
cross-attention {cite}`gong2026acestep`.

`````

## Il pianificatore: un modello di linguaggio che scrive lo schizzo

La terza novità riguarda il modo in cui si decide la forma della canzone. A
scrivere il progetto è un modello di linguaggio basato su Qwen, che gli autori
addestrano a fare da «Composer Agent». Il modello scrive prima dei metadati in
YAML, un formato di testo fatto di campi e valori; fra i campi ci sono il tempo
in battiti al minuto, la tonalità, la durata e la struttura
{cite}`gong2026acestep`. Dopo i metadati scrive i codici audio. Lo stesso
modello sa percorrere anche il cammino inverso, dai codici a una didascalia e
ai testi, e proprio su questa capacità si basa la ricompensa usata nel
rinforzo.

I codici collegano il pianificatore al renderer. Un tokenizzatore riassume ogni
finestra di 5 frame del latente in un solo vettore, per mezzo di uno strato di
attenzione (*attention pooling*), e arrotonda il vettore a un codice discreto
con una quantizzazione scalare finita
({doc}`FSQ </VisioneLinguaggio/fusione-precoce-tardiva>`): così i 25 frame al
secondo diventano 5 codici {cite}`gong2026acestep`. Ogni codice è una
combinazione di sei valori, che hanno rispettivamente 8, 8, 8, 5, 5 e 5
livelli, per cui il repertorio dei codici conta $8^3 \cdot 5^3 = 64\,000$
segni. Il pianificatore scrive questi codici; prima che arrivino al renderer,
un piccolo detokenizzatore li riporta alla grana del latente, cinque frame per
codice. Il risultato è il latente sorgente, lo schizzo che il renderer
riceve accanto al rumore. La {numref}`fig-musica-pianificatore-renderer` mostra
i due modelli e la frequenza a cui lavorano.

```{figure} ../figures/musica-pianificatore-renderer.svg
:name: fig-musica-pianificatore-renderer
:alt: "Schema in due tempi. In alto, prima il progetto: una richiesta fatta di tag, testi e descrizione entra nel pianificatore, un modello di linguaggio in teal che scrive i token uno dopo l'altro, e produce uno schizzo tratteggiato in ocra: metadati in YAML con tempo, tonalità, durata e struttura, e codici FSQ a 5 Hz con 64.000 segni, circa 80 bit al secondo. In basso, poi il suono: lo schizzo scende al renderer, un transformer di diffusione in terracotta con strati alterni a finestra e globali, che parte dal rumore e riceve per cross-attention didascalia, timbro e testi. Il renderer produce il latente a 64 canali e 25 Hz, e il decoder dell'autoencoder lo trasforma nell'onda stereo a 48 kHz. Sul fondo quattro strisce, ciascuna lunga un secondo di canzone, mostrano quanto è fitta ogni rappresentazione: 5 tacche i codici, 12 tacche e una mezza i token del transformer, che sono 12,5 al secondo, 25 tacche il latente; l'onda, 48.000 campioni al secondo, è un tratteggio troppo fitto per contarlo."
:width: 100%

Il progetto prima, il suono poi. Il pianificatore scrive pochi codici in fila;
il renderer, condizionato dai codici e dalla richiesta, li trasforma in
latente, e il decoder in onda.
```

Oltre al latente rumoroso, l'ingresso del renderer contiene il latente sorgente
e una maschera che indica quali tratti rifare, e scegliendo l'uno e l'altra si
cambia il compito. Con lo stesso modello si ottengono così la generazione da
testo a musica, la cover (si rifà il timbro conservando lo scheletro melodico,
che passa attraverso i latenti quantizzati), il repaint, l'estrazione di una
traccia, il *layering* (aggiungere strumenti a una traccia esistente) e il
completamento (costruire l'intero arrangiamento attorno a un solo motivo)
{cite}`gong2026acestep`. Nell'addestramento di base la sorgente è silenzio,
perché generare da zero è il caso in cui non c'è niente da conservare. La
prima versione indicava questo addestramento con le maschere fra i lavori
futuri, e il suo repaint era invece un artificio applicato in fase di
generazione, descritto nella sezione sulla {doc}`diffusione su tutta la
canzone </GenerazioneMusica/tutta-la-canzone-insieme>`.

```python
import math

# Quanta informazione al secondo porta ogni rappresentazione discreta
def bit_s(livelli, segni, hz):
    return livelli * math.log2(segni) * hz

segni_fsq = math.prod([8, 8, 8, 5, 5, 5])   # combinazioni dei sei valori FSQ
righe = [
    ("token semantici di AudioLM (25 Hz)", bit_s(1, 1024, 25)),
    ("MusicGen, 4 livelli da 2048 (50 Hz)", bit_s(4, 2048, 50)),
    ("X-Codec, 8 livelli da 1024 (50 Hz)", bit_s(8, 1024, 50)),
    (f"codici FSQ, 1 livello da {segni_fsq} (5 Hz)", bit_s(1, segni_fsq, 5)),
]
for nome, b in righe:
    print(f"{nome:<42}{b:>7.1f} bit/s")
print("bit per codice FSQ:", round(math.log2(segni_fsq), 2),
      "  (con 16 bit:", 2**16, "combinazioni)")
print("X-Codec / codici FSQ:", round(righe[2][1] / righe[3][1]))

# Passi in fila per una canzone di tre minuti
D = 180
print()
print("YuE, stadio 1 (voce e accompagnamento):", 50 * 2 * D)
print("MusicGen, con il delay pattern:         ", 50 * D + 4 - 1)
print("pianificatore, codici a 5 Hz:           ", 5 * D)
```

```text
token semantici di AudioLM (25 Hz)          250.0 bit/s
MusicGen, 4 livelli da 2048 (50 Hz)        2200.0 bit/s
X-Codec, 8 livelli da 1024 (50 Hz)         4000.0 bit/s
codici FSQ, 1 livello da 64000 (5 Hz)        79.8 bit/s
bit per codice FSQ: 15.97   (con 16 bit: 65536 combinazioni)
X-Codec / codici FSQ: 50

YuE, stadio 1 (voce e accompagnamento): 18000
MusicGen, con il delay pattern:          9003
pianificatore, codici a 5 Hz:            900
```

Lo schizzo trasporta circa 80 bit al secondo. Un bit è la risposta a una
domanda con due possibilità, e 16 bit distinguono $2^{16} = 65.536$
combinazioni. I 64.000 segni del repertorio sono poco meno, per cui ogni codice
vale 15,97 bit, e cinque codici al secondo fanno 79,8 bit.

Un codec pensato per l'ascolto, come X-Codec in YuE, trasporta cinquanta volte
più informazione, e perfino i token semantici di AudioLM, che nella
{doc}`sezione sui token audio </Audio/generazione-audio>` svolgono già il ruolo
di schizzo, ne trasportano il triplo. Per una canzone di tre minuti i codici da
scrivere in fila sono 900, contro i 18.000 passi in fila di YuE e i 9.003 di
MusicGen. YuE e MusicGen, però, scrivono anche il suono, e per questo i loro
passi non si confrontano uno a uno con quelli del pianificatore.

`````{tab} Elementare

Una cantautrice ha davanti un foglio, e sul foglio non c'è ancora la canzone.
Ci sono l'ordine delle parti, il tempo, la tonalità e una fila di segni, uno
per ogni quinto di secondo di musica: in tutto cinque segni al secondo,
pochissimi. Ogni segno si sceglie come la combinazione di un lucchetto a sei
rotelle, tre da otto posizioni e tre da cinque, e le combinazioni possibili
sono 8 × 8 × 8 × 5 × 5 × 5 = 64.000. Con quei segni soli nessuno può suonare
niente, ma chiunque li legga sa dove arriva il ritornello e quando finisce la
canzone.

Il repertorio dei segni è chiuso: non esistono segni a metà fra due segni, e
ogni segno è esattamente una delle combinazioni del lucchetto. Ogni segno, poi,
si scrive guardando quelli già scritti, e per questo il foglio si riempie in
fila, un segno dopo l'altro: per tre minuti di musica servono novecento segni,
e non se ne possono scrivere due insieme.

Il foglio passa quindi all'arrangiatrice. Lei lavora a venticinque colonne al
secondo, mentre il foglio ha cinque segni al secondo, e per prima cosa lo
ricopia nel proprio formato: ogni segno diventa cinque colonne, ritoccate un
poco secondo il posto che occupano. Poi toglie la nebbia, passata dopo passata,
tenendo sotto gli occhi il foglio e la richiesta originale, cioè le parole, lo
stile e la voce da usare: [dove il foglio indica un ritornello, la pulizia
spinge il suono verso un ritornello]{.pt-matita}.

Mentre imparava il mestiere, l'arrangiatrice si è esercitata con un foglio
bianco e la sola richiesta, il caso in cui non c'è niente da rispettare,
e con fogli ricavati dalle stesse registrazioni su cui lavorava. Vede i fogli
della cantautrice soltanto quando lavora davvero, e le sono utili nella misura
in cui somigliano a quelli ricavati dalle registrazioni. Nessuna regola la
obbliga a rispettare il foglio: se di solito lo rispetta, è perché a ogni
passata ce l'ha sotto gli occhi.

Il problema sta in ciò che il foglio non dice. Cinque segni al secondo sono un
segno ogni due decimi di secondo: il foglio stabilisce dove cade il
ritornello, ma non su quale battito cade la terza sillaba del primo verso. Su
questo l'arrangiatrice decide da sola, e se sbaglia la parola esce un po’
prima o un po’ dopo il momento giusto.

`````

`````{tab} Superiore

Il pianificatore è un modello di linguaggio autoregressivo su una sequenza di
codici $\mathbf{z} = (z_1, \dots, z_{n_z})$, con $n_z = r_z D$ e $r_z = 5$ Hz,
cioè cinque codici per ogni secondo di durata della canzone.
Il renderer è un modello di diffusione sul latente $\mathbf{x}$ (64 canali a 25
Hz), condizionato dai codici e dalla richiesta $\mathcal{R}$ (tag, testi,
timbro). Trascurando i metadati YAML che precedono i codici, la cascata si
fattorizza come

$$
p(\mathbf{x} \mid \mathcal{R}) = \sum_{\mathbf{z}} p(\mathbf{z} \mid \mathcal{R})\,
p(\mathbf{x} \mid \mathbf{z}, \mathcal{R}), \qquad
p(\mathbf{z} \mid \mathcal{R}) = \prod_{i=1}^{n_z} p(z_i \mid z_{<i}, \mathcal{R}),
$$

dove ogni $z_i$ assume valori in un insieme finito di 64.000 elementi e la
somma corre su tutte le sequenze possibili. In generazione la somma non si
calcola: si estrae prima $\mathbf{z}$, e poi $\mathbf{x}$ condizionato a quella
sequenza.

L'articolo descrive quattro modalità d'uso del modello di linguaggio, tutte nel
formato di conversazione ChatML: Planner (dalla richiesta allo schema e ai
codici), Listener (dai codici a didascalia e testi), Co-Pilot (da una richiesta
a una struttura di canzone) e Refiner (che normalizza l'ingresso del
renderer).

La scala dello schizzo è fissata dal quantizzatore. Un codice FSQ è una
combinazione di sei valori scalari con $(8, 8, 8, 5, 5, 5)$ livelli, da cui
seguono $8^3 \cdot 5^3 = 64\,000$ valori possibili e
$\log_2 64\,000 \approx 15{,}97$ bit per codice. A $r_z = 5$ Hz si ottengono
circa 80 bit al secondo, più di un ordine di grandezza sotto un codec
progettato per l'ascolto. Poiché la griglia è fissa e non c'è un codebook da
apprendere, manca anche il collasso del codebook, il difetto tipico della
quantizzazione vettoriale per cui alcuni segni restano inutilizzati
{cite}`mentzer2024finite`. Il vincolo è invece la sequenzialità: la generazione
dei codici richiede $n_z$ passi sequenziali, 900 per tre minuti. Il loro numero
cresce linearmente con la durata $D$, e ciascuno costa poco, a differenza dei
passi di diffusione, che lavorano su tutta la canzone.

I due modelli si addestrano con obiettivi diversi: il primo impara a prevedere
il token successivo, il secondo a togliere il rumore dal latente condizionato.
L'articolo nomina il flow matching solo a proposito della distillazione, ma il
codice pubblicato addestra il renderer con la perdita del flow
matching: la rete $\mathbf{v}_\theta$ impara a stimare il campo
$\mathbf{u} = \boldsymbol{\epsilon} - \mathbf{x}_0$, dove
$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\boldsymbol{\epsilon}$ e $t$ è estratto
da una distribuzione logit-normale {cite}`gong2026acestep`.

Fra i due modelli c'è un passaggio che la fattorizzazione, scritta in questa
forma, non mostra: i codici sono 5 al secondo, mentre il latente ha 25 frame al
secondo. Nel codice pubblicato ogni $z_i$, riportato al suo vettore della
griglia FSQ, attraversa un detokenizzatore. Il detokenizzatore ripete il
vettore cinque volte e somma a ogni copia un vettore appreso che ne indica la
posizione nella finestra; poi due strati di Transformer elaborano le cinque
copie (ogni codice per conto suo, senza guardare i vicini), e una proiezione
lineare le porta a 64 canali. Ne esce il latente sorgente a 25 Hz, che entra
nel renderer accanto a $\mathbf{x}_t$ e alla maschera.

In addestramento la sorgente cambia a seconda della fase. Nella fase di base è
silenzio, e il renderer impara a generare dalla sola richiesta
{cite}`gong2026acestep`. Quando invece la sorgente è fatta di codici, il codice
pubblicato li ricava, nel calcolo della perdita, da audio vero: il latente
sorgente dell'esempio di addestramento passa per il tokenizzatore e poi per il
detokenizzatore. In uso, a scrivere i codici è il pianificatore. Il renderer
impara dunque su codici estratti da canzoni vere, ma li riceve da un modello
che li genera, e l'impianto regge nella misura in cui i codici del
pianificatore somigliano a quelli che il tokenizzatore ricaverebbe da una
canzone.

Gli autori motivano l'impianto con l'idea che il progetto fissi la struttura
della canzone, ma una garanzia in senso proprio non c'è. Due fatti
rendono plausibile questa ipotesi: gli strati globali del renderer vedono la
canzone intera, e quindi il progetto li condiziona in ogni punto; il latente
sorgente è a grana grossa, cioè porta la struttura e lo scheletro
melodico, e non il dettaglio del suono. Il punto di rottura è l'allineamento
fine delle sillabe nel tempo, perché un codice ogni 0,2 secondi forma una
griglia larga rispetto alle sillabe. L'articolo stesso elenca «precise lyric
alignment» fra i lavori futuri {cite}`gong2026acestep`: è il limite che ci si
aspetta da un progetto che decide dove arriva il ritornello e lascia al
renderer il battito di ogni sillaba.

`````

## Distillare il renderer, rinforzare i due modelli

Il renderer di base genera una canzone in 50 passi, e a ogni passo applica la
{doc}`guida senza classificatore </ModelliDiffusione/guida>`: valuta la stessa
rete due volte, con la richiesta e senza, e spinge il passo oltre la stima
ottenuta con la richiesta, nella direzione in cui la richiesta la sposta. La
versione *turbo* fa otto passi, e senza guida {cite}`gong2026acestep`. Ci
arriva per distillazione: un secondo modello, detto studente, impara a
ottenere in pochi passi ciò che il modello di partenza, detto maestro, ottiene
in molti, come nella sezione sulla {doc}`distillazione a pochi
passi </ModelliDiffusione/pochi-passi>`.

Allo studente non si chiede di ripercorrere i passi del maestro, ma di
produrre canzoni distribuite come quelle che il maestro giudica plausibili.
Intanto un discriminatore, una seconda rete che impara a riconoscere i
risultati dello studente, lo costringe a renderli meno riconoscibili.

Secondo gli autori lo studente supera il maestro, e le ragioni sono due: errori
di discretizzazione più piccoli e il discriminatore, che rende più nitide le
tessiture {cite}`gong2026acestep`. La prima ragione si capisce guardando che
cosa imita lo studente. Non imita le canzoni che il maestro produce in 50
passi, ciascuno dei quali aggiunge un piccolo errore, ma la direzione in cui il
maestro, in ogni punto, renderebbe il suono più plausibile; per questo non
eredita l'errore che si accumula nei 50 passi.

```python
# Il renderer: passi di diffusione, ciascuno su tutta la canzone
base_passi, turbo_passi = 50, 8
base_valutazioni = base_passi * 2      # con la guida: con e senza richiesta
turbo_valutazioni = turbo_passi * 1    # senza guida: una sola
print("DiT base: ", base_passi, "passi,", base_valutazioni, "valutazioni della rete")
print("DiT turbo:", turbo_passi, "passi,", turbo_valutazioni, "valutazioni della rete")
print("valutazioni in meno:", base_valutazioni / turbo_valutazioni, "volte")
```

```text
DiT base:  50 passi, 100 valutazioni della rete
DiT turbo: 8 passi, 8 valutazioni della rete
valutazioni in meno: 12.5 volte
```

Con la guida, 50 passi richiedono 100 valutazioni della rete, mentre otto passi
senza guida ne richiedono otto: dodici volte e mezzo in meno. Il
confronto riguarda il numero di valutazioni e non i secondi, perché il tempo
dipende dalla macchina.

Il rinforzo ha un compito diverso da quello della distillazione: rende i
modelli più fedeli alla richiesta, e lo fa con ricompense ricavate dai modelli
stessi, senza giudici esterni. Sul transformer di diffusione si applica
DiffusionNFT {cite}`zheng2026diffusionnft`, e la ricompensa è l’*Attention
Alignment Score*, che si calcola sulle mappe di cross-attention fra i token del
testo e i frame. Il punteggio combina tre proprietà: la copertura (ogni token
del testo riceve attenzione), la monotonia (i token vengono letti nell'ordine
in cui sono scritti) e la confidenza del cammino che il {doc}`dynamic time
warping
</SpeechRecognition/overview>` (DTW) traccia sulla mappa
{cite}`gong2026acestep`. Un esempio in miniatura calcola le prime due proprietà
su una mappa di sei token e ventiquattro frame. È soltanto un giocattolo, e non
il punteggio dell'articolo, che passa per la DTW e aggiunge la terza proprietà.

```python
import numpy as np

# Una mappa di cross-attention in miniatura: 6 token del testo, 24 frame.
# Ogni frame distribuisce la propria attenzione sui token (softmax sui token).
n_tok, n_fr = 6, 24
frame = np.arange(n_fr)

def mappa(centri, spento=None):
    logit = -((frame[None, :] - np.asarray(centri)[:, None]) ** 2) / (2 * 2.0**2)
    if spento is not None:
        logit[spento] = -50.0              # nessun frame guarda questo token
    e = np.exp(logit - logit.max(axis=0))
    return e / e.sum(axis=0)

def punteggi(A):
    massa = A.sum(axis=1)                          # attenzione totale ricevuta da ogni token
    copertura = np.mean(massa >= 0.5)              # quota di token davvero letti
    centroidi = (A * frame).sum(axis=1) / massa
    monotonia = np.mean(np.diff(centroidi) > 0)    # quota di coppie in ordine
    return copertura, monotonia

ordinati = np.array([2, 6, 10, 14, 18, 22])
casi = {
    "ordinata": mappa(ordinati),
    "un token saltato": mappa(ordinati, spento=3),
    "due token scambiati": mappa(ordinati[[0, 3, 2, 1, 4, 5]]),
}
print(f"{'mappa':<22}{'copertura':>10}{'monotonia':>11}")
for nome, A in casi.items():
    c, m = punteggi(A)
    print(f"{nome:<22}{c:>10.2f}{m:>11.2f}")
```

```text
mappa                  copertura  monotonia
ordinata                    1.00       1.00
un token saltato            0.83       1.00
due token scambiati         1.00       0.60
```

In una mappa ordinata copertura e monotonia valgono 1. Un token che nessun
frame guarda abbassa la copertura (5 token su 6), e due token scambiati
abbassano la monotonia (3 coppie su 5 in ordine). Sono due dei modi in cui un
testo cantato si perde: una parola saltata e due parole fuori posto.

Sul modello di linguaggio si applica invece
{doc}`GRPO </Transformers/post-training>` {cite}`shao2024deepseekmath`, con una
ricompensa basata sull'informazione mutua puntuale (PMI) fra i codici e la
didascalia. Lo stesso modello, usato al contrario come ascoltatore, prova a
ricostruire la didascalia a partire dai codici che ha scritto, e la ricompensa
è alta quando i codici rendono la didascalia molto più probabile di quanto
sarebbe senza di loro. Per questo una didascalia generica, che sarebbe
probabile comunque, riceve una ricompensa bassa, mentre una didascalia
specifica di quei codici ne riceve una alta. La ricompensa finale è una somma
pesata: il 50% riguarda lo stile e l'atmosfera, il 30% il testo e il 20% i
metadati {cite}`gong2026acestep`. Gli autori la definiscono dinamica, senza
dire che cosa cambi. La Tabella 1 dell'articolo, però, valuta la configurazione
senza rinforzo, per cui l'effetto del rinforzo non compare nei numeri
riportati.

`````{tab} Elementare

L'arrangiatrice di prima, la maestra, faceva cinquanta passate di pulizia, e a
ogni passata ascoltava la canzone due volte, una con la richiesta davanti e una
senza. Poi spingeva il suono un po’ oltre quello che le suggeriva l'ascolto con
la richiesta, nella direzione in cui la richiesta lo cambiava: in tutto, cento
ascolti per canzone. La sua
allieva impara a fare otto passate con un solo ascolto ciascuna, e non ha
bisogno di ricalcolare la spinta in più, perché l'ha assorbita nel gesto.

Come si insegna una cosa così? Non facendo copiare all'allieva le passate una
per una, e nemmeno facendole copiare i lavori finiti della maestra, perché ogni
passata della maestra lascia una piccola sbavatura, e cinquanta passate ne
lasciano cinquanta. Davanti a un lavoro dell'allieva, alla maestra si chiede
soltanto da che parte lo renderebbe più credibile, e l'allieva si corregge in
quella direzione. Intanto un esaminatore si allena a riconoscere i lavori
dell'allieva, e lei impara a non farsi riconoscere. Per questo può capitare
che l'allieva faccia meglio della maestra: non eredita le sbavature delle
cinquanta passate, e l'esaminatore le affina il suono.

Lo stesso modo di correggere porta però un rischio. Un'allieva giudicata
soltanto su quanto i suoi lavori somigliano a quelli della maestra può
tralasciare le versioni più rare senza perdere punti, purché quelle che
presenta sembrino tutte della maestra. La scuola, comunque, le tiene tutte e
due: chi ha tempo per cinquanta passate continua a chiamare la maestra.

Poi arrivano i voti, e a darli non è un giurato esterno ma una serie di
controlli fatti sul lavoro stesso. All'arrangiatrice si chiede se ha letto
tutte le parole del testo, se le ha lette nell'ordine in cui sono scritte e
con quanta sicurezza ha seguito il filo. Alla cantautrice si chiede un'altra
cosa: rileggendo il proprio foglio come se non l'avesse scritto lei, deve
saper ricostruire la descrizione che le era stata data, «ballata malinconica»,
meglio di quanto la indovinerebbe senza il foglio. Una descrizione generica si
indovina anche senza leggere niente, e per questo un foglio che la rispetta
prende un voto basso.

Lo stile e l'atmosfera valgono metà del voto, il testo tre decimi, e i due
decimi che restano vanno all'ordine delle parti, al tempo e alla tonalità
scritti in testa al foglio. Il voto, poi, è relativo: per ogni richiesta si
fanno più prove, e ciascuna conta per quanto è migliore o peggiore delle altre.

Un controllo meccanico, però, si può imbrogliare: chi impara a superarlo fa
salire il voto senza migliorare la canzone. E i risultati che la scuola
ha pubblicato vengono da una cantautrice e da un'allieva che non hanno mai
ricevuto quei voti.

`````

`````{tab} Superiore

Il renderer di base integra l'equazione del flusso in 50 passi con la guida
senza classificatore, che a ogni passo combina due valutazioni della stessa
rete,

$$
\tilde{\mathbf{v}} = \mathbf{v}_{\varnothing} +
\omega\,(\mathbf{v}_{\mathcal{R}}-\mathbf{v}_{\varnothing}),
$$

dove $\mathbf{v}_{\mathcal{R}}$ e $\mathbf{v}_{\varnothing}$ sono la rete
$\mathbf{v}_\theta$ valutata in $(\mathbf{x}_t, t)$ rispettivamente con la
richiesta e senza, e $\omega > 1$ è la scala della guida (la $w$ della sezione
sulla guida, rinominata per non confonderla con la finestra dell'attenzione).
La guida richiede due valutazioni per passo, 100 in tutto. Il modello turbo ne
esegue 8 senza guida, una per passo. Oltre a ridurre il numero di passi, quindi,
lo studente deve incorporare nel proprio campo l'effetto che il maestro ottiene
combinando le due valutazioni: è questo il vincolo dell'impianto.
Lo *shift* $\kappa$ deforma il calendario dei passi secondo la mappa
$t \mapsto \kappa t / \big(1 + (\kappa - 1)\,t\big)$, che con $\kappa > 1$
addensa i passi vicino a $t = 1$, cioè vicino al rumore; in addestramento
$\kappa$ si estrae fra 1, 2 e 3, mentre in inferenza vale 3
{cite}`gong2026acestep`.

Il metodo, che gli autori chiamano Decoupled DMD2, parte dal DMD2
{cite}`yin2024improved`, in cui lo studente minimizza la KL inversa fra la
propria distribuzione e quella del maestro, entrambe diffuse allo stesso
livello di rumore; il gradiente di questa divergenza si esprime attraverso la
differenza dei due punteggi. Quando il maestro usa la guida, Decoupled DMD
{cite}`liu2025decoupled` scompone quel gradiente in due termini:
un'amplificazione della guida (*CFG augmentation*), che secondo i suoi autori è
il vero motore della distillazione a pochi passi, e la corrispondenza delle
distribuzioni, che fa da regolarizzatore. Ai due termini assegna poi calendari
di rumore separati. In questa lettura è il primo termine a trasferire nello
studente l'effetto della guida. ACE-Step vi aggiunge una perdita avversaria nel
latente, con un discriminatore basato su ConvNeXt {cite}`gong2026acestep`.

Il fatto che lo studente superi il maestro non discende dal solo obiettivo,
perché uno studente che ne eguagliasse esattamente la distribuzione sarebbe il
maestro stesso. Ciò che conta è quale distribuzione fa da bersaglio. Nel DMD il
bersaglio è la distribuzione definita dal punteggio del maestro, valutato sulle
versioni rumorose dei campioni dello studente, e non quella che il campionatore
del maestro (il solutore che integra il flusso un passo alla volta) produce in
50 passi, con l'errore di discretizzazione dell'integrazione. Questa è la prima
ragione indicata dagli autori.

La seconda è il discriminatore, che secondo loro rende più nitide le tessiture
{cite}`gong2026acestep`. Nel DMD2 il discriminatore confronta i campioni dello
studente con dati veri, così che lo studente impari anche dai dati e non solo
dal punteggio, imperfetto, del maestro {cite}`yin2024improved`; l'articolo di
ACE-Step non dice invece con quali campioni il suo discriminatore confronti
quelli dello studente. Una garanzia, in ogni caso, non c'è: il confronto fra
studente e maestro è empirico.

A questo risultato può contribuire anche una proprietà della KL inversa che
gli autori non nominano, la ricerca della moda (*mode seeking*): la divergenza
concentra i campioni dove il maestro mette più massa, e così favorisce la
qualità del singolo campione a scapito della copertura delle mode. È il
rischio caratteristico della famiglia DMD, e per un generatore musicale
vorrebbe dire canzoni più simili fra loro; per ACE-Step resta un rischio del
metodo, che l'articolo non misura. Il modello turbo, poi, non sostituisce
gli altri: il modello base e il modello sft, messo a punto con supervisione,
restano a 50 passi con guida.

Il rinforzo si applica ai due modelli con due ricompense diverse. Sul renderer
l'algoritmo è DiffusionNFT, che lavora sul processo in avanti con l'obiettivo
del flow matching: contrappone le generazioni riuscite a quelle mancate e ne
ricava una direzione di miglioramento, senza stimare verosimiglianze e senza
guida {cite}`zheng2026diffusionnft`. La ricompensa è l’*Attention Alignment
Score*, calcolato sulle mappe di cross-attention fra i token del testo e i
frame; il punteggio misura anche l'accordo fra le due direzioni
dell'attenzione, dal token al frame e dal frame al token. Gli autori partono
dall'ipotesi che una generazione scadente si accompagni a mappe ad alta
entropia {cite}`gong2026acestep`.

Detto $\alpha_{i,j}$ il peso con cui il frame $i$ guarda il token $j$ del
testo, il centroide del token è

$$
\bar{\imath}_j = \frac{\sum_i i\,\alpha_{i,j}}{\sum_i \alpha_{i,j}} .
$$

La copertura è la quota di token che ricevono un picco di attenzione
significativo; la monotonia penalizza i centroidi che non avanzano al crescere
di $j$; la confidenza del cammino è l'energia media della mappa lungo il
cammino che la DTW vi traccia, e il punteggio aggrega le tre proprietà lungo
quel cammino. Come ogni ricompensa, il punteggio si massimizza: più è alto,
meglio è. Nell'esempio in miniatura la copertura conta i token con
$\sum_i \alpha_{i,j} \ge 0{,}5$, e la monotonia conta le coppie consecutive di
centroidi in ordine; la soglia di 0,5 e i quattro frame per token sono scelte
dell'esempio, perché l'articolo parla soltanto di picchi significativi.

Sul modello di linguaggio la ricompensa si basa sull'informazione mutua
puntuale fra i codici $\mathbf{z}$ e la didascalia $y$,

$$
\operatorname{PMI}(\mathbf{z}; y) = \log p(\mathbf{z} \mid y) - \log
p(\mathbf{z}) = \log p(y \mid \mathbf{z}) - \log p(y),
$$

dove le due forme coincidono per la regola di Bayes. L'articolo commenta la
seconda: il modello fa anche da ascoltatore, dai codici alla didascalia, e una
didascalia generica, già probabile senza i codici, riceve una ricompensa
bassa, mentre una didascalia specifica dei codici generati ne riceve una alta.
Il primo termine di questa forma è ciò che produce la modalità ascoltatore,
la probabilità della didascalia dati i codici.

Il secondo termine è quello difficile:
$p(y) = \sum_{\mathbf{z}} p(y \mid \mathbf{z})\,p(\mathbf{z})$ è una somma su
tutte le sequenze di codici, lo stesso insieme sterminato della cascata, e non
si può calcolare; l'articolo non dice come lo stima. Con GRPO il vantaggio di
ogni sequenza è la sua ricompensa standardizzata all'interno del gruppo delle
risposte alla stessa richiesta, come nella sezione sul
{doc}`post-training </Transformers/post-training>`. Se la didascalia fosse la
stessa per tutto il gruppo, $\log p(y)$ sarebbe una costante e la
standardizzazione la cancellerebbe. Il termine conta quindi quando le
didascalie cambiano da una risposta all'altra, come accade quando è il modello
stesso a scriverle, insieme ai metadati, prima dei codici. La ricompensa
finale è una somma pesata: 0,5 sullo stile e l'atmosfera, 0,3 sul testo e 0,2
sui metadati.

Il punto di rottura è quello di ogni ricompensa: il modello può imparare a
farla salire senza migliorare davvero, il difetto che la sezione sul
post-training discute a proposito della legge di Goodhart. In questo caso si
aggiunge che la configurazione valutata nell'articolo è senza rinforzo, per cui
i numeri riportati non misurano il beneficio.

`````

## Abbozzare a patch alterne, suonare in tempo reale

Scrivere il progetto in anticipo non è l'unico modo di dare una forma alla
canzone, e due lavori mostrano le alternative per chi non può o non vuole
farlo.

SongBloom {cite}`yang2025songbloom` non scrive lo schizzo di tutta la canzone
prima del suono, ma alterna lo schizzo e il suono. Schizzo e suono si
dividono in tratti della stessa lunghezza, 0,64 secondi, e si generano a turno:
lo schizzo di un tratto vede il suono già generato, e il suono di un tratto vede
lo schizzo fino a quel punto. Lo schizzo è fatto di codici discreti a 25 Hz,
ricavati da un modello audio auto-supervisionato, MuQ {cite}`zhu2025muq`; il
suono è fatto di latenti continui di un VAE. Un modello autoregressivo scrive
lo schizzo, e la stessa architettura, usata come transformer di diffusione,
produce il suono. ACE-Step 1.5 dichiara di essersi ispirato a SongBloom per il
proprio VAE {cite}`gong2026acestep`, e ne condivide l'idea di uno schizzo
discreto accanto al suono continuo; se ne differenzia per il momento in cui lo
schizzo viene scritto.

Magenta RealTime {cite}`lyria2025live` rinuncia del tutto al progetto in
anticipo, perché genera musica mentre qualcuno suona. Un *live music model*
deve produrre audio a una velocità pari o superiore al tempo reale, in
streaming causale e con controlli reattivi. La velocità si misura con il
fattore di tempo reale (RTF), che nell'articolo è il rapporto fra secondi di
audio e secondi di calcolo; l'articolo stesso avverte che altrove si usa il
rapporto inverso. Il suono si genera a blocchi di 2 secondi, e ogni blocco si
predice dai 5 blocchi precedenti, cioè dagli ultimi 10 secondi. A rappresentare
il suono sono i token di SpectroStream, un codec a quantizzazione residua come
quelli della sezione sui {doc}`codec neurali </Audio/codec-neurali>`, che
lavora a 25 frame al secondo con 64 livelli da 1024 segni; per il tempo reale
si generano soltanto i primi 16 livelli {cite}`lyria2025live`.

```python
import math

# SpectroStream, il codec di Magenta RealTime: 25 frame al secondo,
# livelli da 1024 segni; in tempo reale si generano solo i primi 16
hz, segni = 25, 1024
for livelli in (64, 16):
    token = livelli * hz
    bit = token * math.log2(segni)
    print(f"{livelli} livelli: {token} token/s, {bit:.0f} bit/s")
```

```text
64 livelli: 1600 token/s, 16000 bit/s
16 livelli: 400 token/s, 4000 bit/s
```

Con i primi 16 livelli si generano 400 token e 4.000 bit al secondo: tanti
quanti ne trasporta X-Codec in YuE, e un quarto di quelli del codec completo.
La dimensione del blocco fissa un limite inferiore al ritardo con cui un
controllo si fa sentire, per cui chi cambia lo stile può dover aspettare due
secondi o più prima di sentirne l'effetto.

Il vincolo di fondo è lo stesso del video generato mentre scorre, descritto
nella sezione sul
{doc}`tempo reale nel video </GenerazioneVideo/generare-mentre-scorre>`: si
genera in avanti, senza conoscere il seguito. Gli autori lo dichiarano fra i
limiti. Con dieci secondi di contesto il modello non può riferirsi a ciò che
ha suonato prima di quella finestra; il contesto basta per melodie, ritmi e
giri di accordi, ma non per costruire da solo la struttura lunga di una
canzone {cite}`lyria2025live`.

## Misurare una canzone

Per una canzone generata non esiste un riferimento «vero» con cui confrontarla,
e nessuna misura risponde da sola a tutte le domande che interessano: se suona
come un brano reale, se somiglia alla descrizione, se le parole si capiscono,
se piace. Si usano quindi misure diverse, ciascuna con un verso (se il
valore buono è il più alto o il più basso) e con un modo suo di sbagliare.

La FAD (*Fréchet Audio Distance*) {cite}`kilgour2019frechet`, già incontrata
nella sezione sui {doc}`codec neurali </Audio/codec-neurali>`, confronta due
insiemi di brani, quelli generati e quelli di un insieme di riferimento,
attraverso i loro embedding: i vettori di numeri che una rete addestrata a
riconoscere suoni assegna a ogni brano. Essendo una distanza, si minimizza, e
nella forma standard descrive l'insieme e non il singolo brano.

Il **punteggio CLAP** si basa su CLAP (*Contrastive Language-Audio
Pretraining*), un modello che la sezione sulla {doc}`generazione di audio e
musica </Audio/generazione-audio>` nomina di passaggio come guida di AudioLDM.
CLAP impara per contrasto a portare audio e testo nello stesso spazio di
vettori: in addestramento avvicina i vettori di una coppia vera audio-testo e
allontana quelli delle coppie sbagliate. Ad addestramento concluso, il coseno
fra il vettore di una descrizione e quello di un brano misura quanto i due si
corrispondono; il coseno vale 1 quando i due vettori hanno la stessa direzione
e lo stesso verso, e 0 quando sono perpendicolari. Per addestrare LAION-CLAP
{cite}`wu2023large` gli autori hanno raccolto LAION-Audio-630K, un insieme di
633.526 coppie audio-testo.

Un esempio in miniatura prende quattro coppie inventate, già portate nello
stesso spazio, e calcola i coseni e la perdita contrastiva con cui CLAP si
addestra; poi calcola la stessa perdita con quattro didascalie estratte a caso,
prive di legame con i brani.

```python
import numpy as np

rng = np.random.default_rng(0)

# Quattro canzoni e le loro quattro didascalie, già portate nello stesso spazio
# a 8 dimensioni: ogni coppia condivide una direzione, più un po' di rumore.
n, d = 4, 8
base = rng.normal(size=(n, d))
audio = base + 0.5 * rng.normal(size=(n, d))
testo = base + 0.5 * rng.normal(size=(n, d))

def unitari(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def perdita(testi, brani, tau=0.1):
    # la perdita contrastiva dal testo all'audio: log-softmax della coppia vera
    S = unitari(testi) @ unitari(brani).T
    logp = S / tau - np.log(np.exp(S / tau).sum(axis=1, keepdims=True))
    return float(-np.diag(logp).mean())

S = unitari(testo) @ unitari(audio).T          # coseno di ogni testo con ogni audio
print("coseno testo-audio (righe: testi, colonne: brani)")
print(np.round(S, 2))
print("coppie vere (diagonale), media:", round(float(np.diag(S).mean()), 2))
fuori = S[~np.eye(n, dtype=bool)]
print("coppie sbagliate, media:       ", round(float(fuori.mean()), 2),
      f"(da {fuori.min():.2f} a {fuori.max():.2f})")

# la stessa perdita con quattro didascalie a caso, senza legame con i brani
a_caso = rng.normal(size=(n, d))
print("perdita contrastiva, didascalie vere:  ", round(perdita(testo, audio), 3))
print("perdita contrastiva, didascalie a caso:", round(perdita(a_caso, audio), 3))
print("tirare a indovinare fra 4, log 4:      ", round(float(np.log(n)), 3))
```

```text
coseno testo-audio (righe: testi, colonne: brani)
[[ 0.81  0.08 -0.17 -0.49]
 [ 0.06  0.77  0.22  0.15]
 [ 0.38  0.41  0.71 -0.4 ]
 [-0.2   0.16  0.25  0.66]]
coppie vere (diagonale), media: 0.74
coppie sbagliate, media:        0.04 (da -0.49 a 0.41)
perdita contrastiva, didascalie vere:   0.029
perdita contrastiva, didascalie a caso: 3.486
tirare a indovinare fra 4, log 4:       1.386
```

Le coppie vere hanno un coseno medio di 0,74, quelle sbagliate di 0,04, anche
se i loro valori vanno da $-0{,}49$ a $0{,}41$. Il punteggio CLAP di un brano è
il coseno con la sua descrizione, e più è alto, meglio è.

La perdita contrastiva serve invece ad addestrare. Con le didascalie vere vale
0,029, con quelle estratte a caso 3,486: più di $\log 4 \approx 1{,}386$, che è
la perdita di chi, non sapendo niente, assegna la stessa probabilità a tutti e
quattro i brani. Con la temperatura bassa scelta nell'esempio, infatti, le
didascalie a caso non restano incerte: puntano con sicurezza su un brano, e
quando il brano è sbagliato la coppia vera riceve una probabilità quasi nulla,
che la perdita punisce severamente. L'addestramento porta dalla seconda
situazione verso la prima, avvicinando le coppie vere e allontanando le altre.

L'intelligibilità del testo cantato si misura con un riconoscitore vocale: si
usa il WER (*word error rate*, la quota di parole sbagliate rispetto al testo)
del {doc}`riconoscimento vocale </SpeechRecognition/modelli-asr>`, con varianti
pensate per le canzoni. SongEval {cite}`yao2025songeval`, infine, raccoglie
giudizi umani su canzoni intere.

`````{tab} Elementare

Un concorso canoro ha bisogno di più giudici, perché ciascuno valuta una cosa
diversa. Il primo giudice tiene in mano il foglio con le parole e conta quante
ne sente sbagliate: meno errori sente, migliore è la canzone. Se però la band
suona forte, sente parole che non ci sono, e non per colpa della cantante.
Prima della gara lo stesso giudice ascolta una canzone vera dal vivo e poi dal
registratore della serata: le parole che sbaglia in più nell'ascolto
registrato sono quelle che il registratore ha perso. Un collega che giudica
anche lui le parole le segue con il dito mentre la canzone procede, e dice
quanto è sicuro del punto in cui si trova: più è sicuro, meglio è. Con una
chitarra sola ci riesce meglio che con un'orchestra, e così, senza volerlo,
premia le canzoni con pochi strumenti.

Il secondo giudice non ascolta una canzone alla volta: confronta l'intera
serata con una serata di cantanti veri e dice quanto le due si somigliano. Più
si somigliano, meglio è; su una singola esibizione, però, non sa dire niente.

Il terzo giudice tiene in mano il cartello con l'annuncio, «ballata
malinconica», e stabilisce quanto l'esibizione corrisponde all'annuncio: più
corrisponde, meglio è. In vita sua, però, ha ascoltato poca musica, e il
concorrente che secondo lui corrisponde meno può essere quello che il
pubblico ama.

C'è infine una giuria di musicisti, che vota su cinque aspetti: se la canzone
sta in piedi, se si ricorda, se la voce respira e fraseggia, se la forma si
capisce, se è musica. Un apprendista ha imparato a votare guardando i voti
della giuria, e ci si avvicina molto. Ha imparato, però, su esibizioni quasi
tutte di cantanti artificiali, un terzo delle quali uscite dalla sua stessa
scuola, e il suo gusto potrebbe essere il gusto di quella scuola.

`````

`````{tab} Superiore

Consideriamo le misure una per una, con il verso e il limite di ciascuna.

- FAD: la distanza fra due insiemi di embedding, modellati come due gaussiane.
  Si minimizza. Nella forma standard giudica l'insieme, non il singolo brano.
- Punteggio CLAP: il coseno fra testo e audio nello spazio comune. Si
  massimizza. Un CLAP non specifico per la musica può non cogliere gli aspetti
  che contano.
- PER e WER: la quota di fonemi o di parole che un riconoscitore sbaglia
  rispetto al testo. Si minimizzano. L'accompagnamento disturba il
  riconoscitore.
- $\Delta$WER: l'aumento del WER dopo la tokenizzazione. Si minimizza. Misura
  il codec, non il modello.
- Confidenza dell'allineamento forzato: la media delle confidenze di un
  allineamento fra testo e audio. Si massimizza. Favorisce i generi con
  strumentazione rada.
- SongEval: il voto, per ogni canzone, di un predittore addestrato su giudizi
  umani relativi a cinque dimensioni. Si massimizza. Il predittore è
  addestrato sulle uscite degli stessi sistemi che classifica.

Il punteggio CLAP è il coseno fra i vettori che due encoder, uno per il testo e
uno per l'audio, producono nello spazio comune. Gli encoder si addestrano per
contrasto. Su un lotto di $B$ coppie, detto
$s_{ij} = \cos(\mathbf{e}^{\text{testo}}_i, \mathbf{e}^{\text{audio}}_j)$ il
coseno fra la didascalia $i$ e il brano $j$, LAION-CLAP minimizza

$$
\mathcal{L} = -\frac{1}{2B}\sum_{i=1}^{B}\left[
\log\frac{e^{s_{ii}/\tau}}{\sum_{j=1}^{B} e^{s_{ij}/\tau}} +
\log\frac{e^{s_{ii}/\tau}}{\sum_{j=1}^{B} e^{s_{ji}/\tau}}\right],
$$

dove $\tau$ è una temperatura appresa {cite}`wu2023large`. Qui la lettera è
una temperatura, e non il tempo in secondi che denota nella sezione sulla
{doc}`voce che canta </GenerazioneMusica/la-voce-che-canta>`. Ogni riga e ogni
colonna della matrice dei coseni diventa così una classificazione fra $B$
candidati, in cui la classe giusta è la coppia vera. L'esempio delle quattro
coppie calcola il primo dei due termini, quello dal testo all'audio, con una
$\tau = 0{,}1$ fissa, che nel codice si chiama `tau`.

YuE, che fra i sistemi che confronta ha il CLAP più basso (0,118), scrive che
metriche tradizionali come il punteggio CLAP non sono allineate alle preferenze
umane {cite}`yuan2025yue`; ACE-Step, nella prima versione, lo affianca a
MuLan, perché CLAP non è specifico per la musica {cite}`gong2025acestep`.

Il PER si calcola come il WER, cioè come somma di sostituzioni, cancellazioni e
inserzioni divisa per la lunghezza del riferimento, ma sui fonemi: un
riconoscitore, infatti, può trascrivere come parole diverse un canto pronunciato
in modo coerente {cite}`ning2025diffrhythm`. Il PER, poi, si misura sul
mix, quindi con l'accompagnamento che disturba il riconoscitore. Il $\Delta$WER
di YuE è $\mathrm{WER}_{\text{ric}} - \mathrm{WER}_{\text{ori}}$, la differenza
fra il WER sull'audio ricostruito dal codec e il WER sull'originale, entrambi
misurati con un Whisper messo a punto sulle canzoni; il suo valore cresce
passando dall'hip-hop al pop e al metal {cite}`yuan2025yue`.

Per la confidenza dell'allineamento forzato, che ACE-Step usa nella prima
versione {cite}`gong2025acestep`, si traccia con la programmazione dinamica un
cammino fra i token del testo e l'audio sulle mappe di cross-attention di
Whisper, un riconoscitore esterno. Nella 1.5 la stessa tecnica diventa una
ricompensa, ma le mappe sono quelle del DiT stesso: la ricompensa misura quindi
l'allineamento che il generatore ha usato per produrre il brano, e non quello
che un riconoscitore ritrova nel brano finito.

SongEval raccoglie 2.399 canzoni, per oltre 140 ore, valutate da 16 annotatori
con formazione musicale su cinque dimensioni: coerenza complessiva,
memorabilità, naturalezza di respiri e fraseggio, chiarezza della struttura e
musicalità {cite}`yao2025songeval`. I predittori addestrati sul dataset
raggiungono, per singola canzone, una correlazione lineare di circa 0,91 con il
giudizio umano. Si tratta di una correlazione e non di una percentuale di
accordo, come invece la presenta la prima versione di ACE-Step con il suo
«oltre il 90%» {cite}`gong2025acestep`.

Sul dataset valgono due cautele: le canzoni sono quasi tutte
generate, un terzo (32,1%) da DiffRhythm, e il dataset viene dallo stesso
gruppo di DiffRhythm. Anche i punteggi di Audiobox Aesthetics
{cite}`tjandra2025meta`, che la prima versione di ACE-Step usa per filtrare i
dati e la 1.5 per valutare, sono stime: nella valutazione di SongEval i suoi
quattro assi correlano con il giudizio umano, in media, fra 0,41 e 0,66,
contro lo 0,91 del predittore addestrato sul dataset {cite}`yao2025songeval`.

`````

Per confrontare le velocità di generazione serve una cautela in più, perché il
fattore di tempo reale si definisce in due versi. DiffSinger e DiffRhythm
dividono il tempo di calcolo per la durata dell'audio, e in questo caso il
valore migliore è il più basso; ACE-Step e Magenta RealTime dividono la durata
per il tempo di calcolo, e il valore migliore è il più alto. Chi confronta i
numeri di articoli diversi deve quindi guardare prima il verso.

Quando manca una valutazione automatica, si ascolta: durante l'addestramento
della prima versione di ACE-Step gli autori ascoltavano le canzoni generate
ogni 2.000 passi, perché non ne avevano una
{cite}`gong2025acestep`.

## Che cosa resta aperto

I limiti che gli autori dichiarano per la prima versione sono elencati nella
sezione sulla {doc}`diffusione su tutta la
canzone </GenerazioneMusica/tutta-la-canzone-insieme>`. Il report indica che a
volte l'esito dipende dal caso; le note della model card indicano le giunzioni
del repaint, il canto grossolano e la struttura, che oltre i cinque minuti può
perdersi. A quella durata, del resto, si è già fuori dal contesto massimo di
addestramento, di quattro minuti (2584 frame del latente della prima versione,
che ne aveva poco meno di undici al secondo).

Per la 1.5 gli autori scrivono
che le capacità del modello restano limitate dal numero di parametri, tenuto
basso perché il modello possa girare su hardware di consumo, e indicano fra i
lavori futuri la ricchezza acustica, le lingue e gli stili, la conoscenza del
mondo nelle didascalie e l'allineamento preciso dei testi
{cite}`gong2026acestep`. Dei sistemi commerciali chiusi, come Suno e Udio, non
risulta pubblicata una descrizione tecnica, e quindi non se ne può descrivere
il meccanismo.

Del copyright e del consenso sui dati di addestramento si occupa la sezione
sulla {doc}`generazione di audio e musica </Audio/generazione-audio>`, nella
parte dedicata ai limiti aperti; delle filigrane si occupa quella sul
{doc}`marchiare il sintetico </AIResponsabile/privacy-e-robustezza>`. Sul
rischio di copia c'è la misura di YuE, descritta nella sezione sulla
{doc}`canzone a token </GenerazioneMusica/la-canzone-come-linguaggio>`: un
riconoscitore di cover confronta i brani di addestramento con quelli generati,
e la somiglianza resta nettamente inferiore a quella delle cover vere, e
moderata anche rispetto alle canzoni dello stesso genere {cite}`yuan2025yue`.
Questa misura, però, non è un verdetto: dice quanto il brano generato somiglia
a quelli di addestramento, e non se viola un diritto. Restano da descrivere un
meccanismo nuovo e una dichiarazione.

Il meccanismo nuovo è quello di AudioSeal {cite}`sanroman2024proactive`, in cui
un generatore e un rilevatore si addestrano insieme. Il generatore produce una
filigrana additiva, un segnale che si somma all'audio, e il rilevatore
assegna una probabilità a ogni campione, con una risoluzione di un
sedicimillesimo di secondo. La novità è la localizzazione: il sistema indica
quali campioni sono sintetici in un audio in parte vero. AudioSeal è
addestrato sul parlato a 16 kHz; l'articolo lo prova anche sulla musica generata
da MusicGen, dove la rilevazione funziona come sul parlato, mentre la
localizzazione è misurata soltanto sul parlato.

La dichiarazione viene dai progetti aperti: quelli come ACE-Step ammettono nei
loro README il rischio di una violazione involontaria per somiglianza di
stile, e chiedono di dichiarare che si è usata l'AI.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- ACE-Step 1.5 pianifica la canzone prima di suonarla, e divide il lavoro in
  due: un modello di linguaggio, la cantautrice, scrive il foglio con l'ordine
  delle parti, il tempo, la tonalità e cinque segni al secondo; un secondo
  modello, l'arrangiatrice, ne ricava il suono togliendo la nebbia.
- L'arrangiatrice lavora direttamente sulla registrazione, chiusa in una busta
  sessanta volte più leggera, e ascolta a turno da vicino, dieci secondi per
  parte, e da lontano, la canzone intera.
- Il foglio è scarno di proposito: ogni segno è una delle 64.000 combinazioni
  di un lucchetto a sei rotelle. Il foglio basta a decidere dove arriva il
  ritornello, ma non su quale battito cade ogni sillaba.
- L'allieva fa otto passate invece di cinquanta, con un ascolto invece di due,
  e può fare meglio della maestra perché non ne eredita le sbavature; la
  maestra però resta a disposizione, e un'allieva giudicata solo sulla
  somiglianza rischia di tralasciare le versioni più rare.
- A premiare questi modelli sono controlli fatti sul loro stesso lavoro: tutte
  le parole lette, nell'ordine giusto, e un foglio da cui si ricostruisce
  proprio quella descrizione. Sono controlli che si possono imbrogliare.
- Misurare una canzone vuol dire usare più giudici: per le parole, per
  l'insieme, per la descrizione, e una giuria di musicisti per il resto. Di
  ciascun giudice bisogna sapere se il voto buono è quello alto o quello basso,
  e dove sbaglia.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- ACE-Step 1.5 {cite}`gong2026acestep` separa il progetto dal suono: un modello
  di linguaggio scrive metadati in YAML e codici FSQ a 5 Hz (64.000 valori,
  circa 80 bit/s), e un detokenizzatore li riporta a 25 Hz come latente
  sorgente del renderer. In addestramento la sorgente è silenzio o codici
  ricavati da audio vero; in uso i codici li scrive il pianificatore.
- Il renderer è un DiT che usa la GQA in tutti gli strati (16 teste di query, 8
  di chiavi e valori), con i dispari a finestra bidirezionale di 128 token per
  parte e i pari globali, sul latente di un VAE sull'onda (64 canali a 25 Hz,
  48 kHz stereo). Il fattore 1920 dell'articolo è il passo nel tempo, mentre la
  quantità di numeri si riduce di 60 volte. Il costo resta quadratico negli
  strati globali.
- Il renderer turbo fa 8 passi senza guida contro i 50 con guida del base: 8
  valutazioni della rete invece di 100. Il metodo unisce il DMD2 alla lettura di
  Decoupled DMD, per cui il motore della distillazione è l'amplificazione della
  guida, più una perdita avversaria. Lo studente può superare il maestro perché
  il bersaglio è il punteggio del maestro, non i campioni del suo campionatore
  a 50 passi con il loro errore di discretizzazione, e per il discriminatore;
  resta il rischio di diversità ridotta della famiglia DMD, che l'articolo non
  misura.
- Il rinforzo ha due ricompense dal modello stesso: l'Attention Alignment Score
  sul renderer, con DiffusionNFT (copertura, monotonia, confidenza del
  cammino), e la PMI fra codici e didascalia sul pianificatore, con GRPO e pesi
  0,5, 0,3 e 0,2; il termine $\log p(y)$ non si calcola esattamente, e
  l'articolo non dice come lo stima. I numeri valutati nell'articolo sono senza
  rinforzo.
- Ogni misura ha un verso e un punto di rottura: FAD, PER, WER e $\Delta$WER si
  minimizzano; CLAP, la confidenza dell'allineamento e SongEval si
  massimizzano. Il valore 0,91 di SongEval è una correlazione, e il dataset
  viene dallo stesso gruppo che ha prodotto uno dei sistemi che serve a
  classificare. L'RTF si scrive in due versi.
- Il progetto non è l'unica forma: SongBloom alterna schizzo e suono a tratti di
  0,64 s; Magenta RealTime genera a blocchi di 2 s, rinuncia a pianificare e
  con 10 s di contesto non costruisce da sé la struttura lunga. Restano aperti
  l'allineamento fine dei testi e la copia; AudioSeal localizza la filigrana,
  ma è addestrato sul parlato, e la localizzazione è provata solo lì.
```

`````

Strofa, ritornello e ponte sono una forma che il modello deve pianificare o
indovinare, ma che in una canzone ha almeno il vantaggio di svolgersi in fila,
un secondo dopo l'altro. Altri dati portano la loro forma scritta insieme
ai valori, e non si dispongono in fila. Un esempio è l'elenco di chi ha
suonato con chi nei dischi di una scena musicale: se un batterista ha inciso
con tre chitarristi, in qualunque ordine si mettano i quattro musicisti in
fila almeno uno dei tre chitarristi finisce lontano dal batterista, e il
legame che li univa non si vede più. Dati di questo tipo sono grafi, e li
trattano le {doc}`reti neurali su grafo </GraphNeuralNetwork/overview>`.
