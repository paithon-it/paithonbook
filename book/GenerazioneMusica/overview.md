---
titolo_ricerca: "Generare musica: dalla voce cucita a pezzi alla canzone intera"
descrizione: "Che cosa ha in più una canzone rispetto a un brano strumentale:
  una voce che canta un testo su un accompagnamento, per minuti. Il problema
  che attraversa la generazione di musica cantata: dove cade ogni sillaba nel
  tempo."
---
# Generare musica

```{image} ../figures/aperture/generazione-musica.png
:class: pt-apertura only-light
:width: 100%
:alt: Un microfono da studio d'epoca: da un lato entra un pentagramma con qualche nota, dall'altro esce un'onda sonora.
```

```{image} ../figures/aperture/generazione-musica-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un microfono da studio d'epoca: da un lato entra un pentagramma con qualche nota, dall'altro esce un'onda sonora.
```

Hatsune Miku è un programma per computer: la Crypton Future Media, un'azienda
giapponese, lo mette in commercio il 31 agosto 2007 e lo presenta come uno
strumento con cui chiunque può generare una voce cantata, scrivendo un testo e
una melodia. La voce è quella di Saki Fujita, e a produrla è Vocaloid 2, il
motore di sintesi di Yamaha uscito nel 2007.

Vocaloid 2 non contiene nessuna rete neurale, e nessuna sua parte ha imparato
a cantare ascoltando degli esempi. Ogni voce è una libreria di frammenti
estratti dal canto di una persona reale: per una voce inglese i frammenti sono
circa duemila per ciascuna altezza {cite}`kenmochi2007vocaloid`. Quando scrivi
le note e le parole, il motore sceglie i frammenti corrispondenti, li porta
all'altezza richiesta e li concatena, smussando il timbro nei punti di
giunzione. La voce che si ascolta è quindi sempre quella di Saki Fujita,
ricomposta a partire da frammenti.

All'epoca Yamaha non vendeva Vocaloid come prodotto proprio: ne concedeva in
licenza la tecnologia e il programma ad aziende terze, come la Crypton, che
sviluppavano le proprie librerie di voci e le vendevano insieme al motore
{cite}`kenmochi2007vocaloid`.

Un sistema di questo tipo non prende nessuna decisione musicale: chi lo usa
stabilisce la melodia e la durata di ogni sillaba, e il risultato è soltanto la
voce, senza strumenti di accompagnamento. Altri modelli producono invece la
canzone intera a partire da un testo e da qualche indicazione di stile. Fra un
motore come Vocaloid e questi modelli c'è il passaggio dalla concatenazione di
frammenti registrati alla generazione del suono.

La musica generata compare già nella sezione {doc}`sulla generazione di suono
e musica </Audio/generazione-audio>`, che descrive due approcci. Nel primo un
{doc}`codec neurale </Audio/codec-neurali>` rappresenta il suono come una
sequenza di simboli, i *token*, e da una sequenza di token sa ricostruire il
suono; un modello genera poi la sequenza un token alla volta, come un modello
di linguaggio genera le parole. È così che MusicGen compone un brano a partire
da una descrizione, e che Jukebox arriva a produrre minuti di canzone cantata.
Il secondo approccio è la diffusione: si parte dal rumore e lo si ripulisce a
piccoli passi, fino a ottenere il suono.

Rispetto a un brano strumentale, una canzone richiede in più una voce che canta
un testo dato, un accompagnamento contenuto nello stesso segnale della voce e
una forma, fatta di strofe e ritornelli, che deve restare coerente per minuti.

Le difficoltà cominciano dal testo. Gli autori di Jukebox formulano il compito
di cantare un testo (*lyrics-to-singing*) a partire dalle sole parole, senza
alcuna informazione sui tempi né sul modo in cui vanno cantate. Nei testi,
spesso, le parti ripetute sono indicate soltanto da un rimando come «chorus»,
e alcune parti non corrispondono a ciò che viene cantato. Nelle registrazioni,
poi, la voce principale, i cori e l'accompagnamento non sono separati. Secondo
gli autori sono queste caratteristiche a rendere il compito molto più difficile
della corrispondente sintesi vocale (*text-to-speech*)
{cite}`dhariwal2020jukebox`.

Anche la sintesi vocale deve stabilire in quale istante cade ogni suono, e la
sezione {doc}`sulla sintesi vocale </SpeechRecognition/sintesi-vocale>`
descrive come ci riesce. Un predittore di durate stima quanto dura ciascun
suono della frase. Le durate su cui viene addestrato si ricavano dalle
registrazioni, in due modi: con un allineatore esterno, oppure cercando durante
l'addestramento l'allineamento più probabile fra quelli che avanzano nel testo
senza mai tornare indietro, detti *monotoni*. Nel canto, però, le durate non
dipendono dalla lingua ma dalla musica: una sillaba dura quanto la nota su cui
è cantata, e il testo non contiene questa informazione. In quale istante cada
ciascuna sillaba è quindi la domanda a cui ogni sistema che genera canzoni
risponde a modo suo.

In questo capitolo seguiamo il passaggio dalla concatenazione alla
generazione. Il punto di partenza è la partitura: la sezione {doc}`la voce che
canta </GenerazioneMusica/la-voce-che-canta>` presenta Vocaloid, la sintesi
neurale di DiffSinger e ACE Studio. La sezione {doc}`la canzone a token
</GenerazioneMusica/la-canzone-come-linguaggio>` descrive poi i modelli che
mettono in sequenza voce e accompagnamento, come le parole di un linguaggio
(Jukebox, YuE), e la sezione {doc}`tutta la canzone insieme
</GenerazioneMusica/tutta-la-canzone-insieme>` quelli che generano la canzone
per diffusione, tutta in una volta, rifinendola a ogni passo (DiffRhythm,
ACE-Step). Infine la sezione {doc}`prima il progetto
</GenerazioneMusica/prima-il-progetto>` introduce un pianificatore che decide
la struttura prima del suono, e spiega come si valuta una canzone generata.

## Che cosa ha in più una canzone

Per un computer un suono è una sequenza di numeri. Il segnale del microfono,
che segue la pressione dell'aria, viene misurato a intervalli regolari, $f_s$
volte al secondo, e ogni misura è un campione, come nella sezione {doc}`dal
suono alle feature </Audio/dal-suono-alle-feature>`. Il numero di misure al
secondo è la *frequenza di campionamento*, e per l'audio dei CD vale
44.100. Una canzone stereo di $D$ secondi, campionata a $f_s$ Hz, è quindi
una sequenza di $2 D f_s$ numeri, metà per il canale sinistro e metà per il
destro.

Una rappresentazione compressa dello stesso suono divide il tempo in intervalli
uguali, i *frame*, e descrive ciascuno con molti meno numeri di quelli
dell'onda. Nella rappresentazione a token di un codec ogni frame diventa uno o
pochi simboli; nel latente di un {doc}`autoencoder
</ModelliLatenti/comprimere-e-ricostruire>` (la versione ridotta del suono da
cui l'autoencoder sa ricostruirlo) diventa un piccolo gruppo di valori. Con $r$
frame al secondo, una canzone ne contiene $n = rD$.

Indichiamo con $\mathbf{x}$ la canzone (l'onda, oppure la sua rappresentazione
a $n$ frame) e con $\boldsymbol{\ell}$ il testo che la descrive. Generare una
canzone vuol dire estrarre $\mathbf{x}$ dalla distribuzione condizionata
$p(\mathbf{x} \mid \boldsymbol{\ell})$, cioè produrre una delle molte canzoni
che quel testo ammette, scegliendo più spesso quelle più plausibili. [Il testo
è lungo poche centinaia di caratteri, mentre il suono è fatto di milioni di
numeri]{.pt-matita}, e il modello deve decidere da sé quasi tutto ciò che il
testo lascia indeterminato. A differenza di quanto accade in un brano
strumentale, per il quale basta rispettare a grandi linee una descrizione, in
una canzone il testo deve essere pronunciato parola per parola dentro la
musica.

`````{tab} Elementare

Ti consegnano un foglio con le parole di una canzone e ti chiedono di
registrarla in un'unica traccia, voce e band insieme, senza uno spartito. Il
foglio occupa una pagina; la registrazione dura quattro minuti, e ogni secondo
è pieno di dettagli. Tutto ciò che sul foglio manca devi aggiungerlo tu.

Per cominciare, sul foglio manca il tempo: c'è scritto soltanto l'ordine delle
parole, e non in quale istante comincia ciascun verso né quanto dura.

Poi ci sono le parole stesse. La parola «mare», pronunciata in una frase, dura
una frazione di secondo; quando è cantata sulla nota lunga di un ritornello, la
sua «a» può durare da sola più di un secondo, mentre la «m» e la «r» restano
brevi. A stabilire le durate è la musica, non la parola: se canti il foglio con
i tempi con cui lo leggeresti ad alta voce, ottieni una recita e non una
canzone.

Conta anche il modo in cui hai imparato. Tutto ciò che sai sul canto viene dai
dischi, e in un disco la band e la voce stanno sullo stesso nastro: nessuno ti
ha mai fatto ascoltare la voce da sola. Le parole le hai sempre sentite sotto
la batteria, le chitarre e i cori, mescolate a suoni che non hanno niente a che
fare con il testo.

Infine c'è il ritornello. Sul foglio compare una volta sola, oppure al suo
posto c'è soltanto la parola «ritornello», mentre nella canzone torna tre
volte, l'ultima a minuti di distanza dalla prima, e deve restare sempre
riconoscibile. Se te ne dimentichi prima della fine, il brano perde la sua
forma.

`````

`````{tab} Superiore

Il condizionamento $\boldsymbol{\ell}$ è molto più piccolo del segnale
$\mathbf{x}$ da produrre, come accade già nella sintesi vocale e nella
musica generata da una descrizione. Il confronto fra i numeri dell'onda e i
caratteri del testo misura però le dimensioni delle due rappresentazioni, non
la quantità di informazione: gran parte dei $2 D f_s$ numeri è ridondante, e
le rappresentazioni compresse descrivono gli stessi minuti con molti meno
valori. La grandezza rilevante è
l’{doc}`entropia condizionata </Matematica/teoria-informazione>`
$H(\mathbf{x} \mid \boldsymbol{\ell})$, l'incertezza sul suono che resta
dopo aver letto il testo. Questa incertezza è grande, perché a uno stesso testo
corrispondono moltissime canzoni: $p(\mathbf{x} \mid \boldsymbol{\ell})$ è
quindi una distribuzione molto larga. Rispetto al parlato, il canto introduce
quattro difficoltà, che Jukebox e YuE mettono in luce.

La prima difficoltà è che $\boldsymbol{\ell}$ non specifica alcun istante.
Nella sintesi vocale il modello stima la durata di ogni fonema a partire dal
testo; nel *lyrics-to-singing* la durata è vincolata dalla musica, che
il modello genera insieme alla voce, e il testo non la indica
{cite}`dhariwal2020jukebox`.

La seconda è che il canto altera molto, rispetto al parlato, fonemi, durate e
prosodia, e questo complica l'allineamento fra testo e melodia
{cite}`yuan2025yue`. Una sillaba cantata assume l'altezza e la durata della
nota su cui è cantata: di conseguenza le durate apprese sul parlato non
permettono di stabilire quanto dura una sillaba cantata.

La terza è che $\mathbf{x}$ è un mix: nelle registrazioni voce principale, cori
e accompagnamento non sono separati {cite}`dhariwal2020jukebox`. La voce che
pronuncia $\boldsymbol{\ell}$ è sommata agli strumenti e ai cori, e il modello
apprende la distribuzione della somma senza mai osservare separatamente gli
addendi.

La quarta è che la corrispondenza fra $\boldsymbol{\ell}$ e $\mathbf{x}$ è a
lungo raggio e non è biunivoca. Le parti ripetute compaiono nel testo una volta
sola, o soltanto come rimando («chorus»), e vengono cantate più volte a minuti
di distanza; alcune parti del testo non corrispondono a ciò che si
canta {cite}`dhariwal2020jukebox`. Gli autori di YuE contano le dipendenze a
lungo raggio, su strutture lunghe diversi minuti, fra le difficoltà principali
del compito {cite}`yuan2025yue`.

`````

Misuriamo la sproporzione fra suono e testo su quattro minuti di canzone stereo
campionata a 44,1 kHz e sul testo di sei strofe di quattro versi ciascuna.

```python
# Quattro minuti di canzone stereo contro il testo che la descrive.
D = 240          # durata in secondi
fs = 44100       # frequenza di campionamento (Hz)
canali = 2       # stereo

numeri = D * fs * canali

strofa = """Sulla riva della notte
una luce piccola resta
e il mare ripete piano
il nome che non ti ho detto""".replace("\n", " ")
strofe = 6
caratteri = len(strofa) * strofe


def con_punti(x):
    return f"{x:,}".replace(",", ".")


print("numeri al secondo (stereo):", con_punti(fs * canali))
print("numeri nell'onda di 240 s: ", con_punti(numeri))
print("caratteri di", strofe, "strofe:     ", con_punti(caratteri))
print("numeri per ogni carattere: ", con_punti(numeri // caratteri))

# lo stesso rapporto per un testo corto e per uno lungo
for c in (200, 3000):
    print(f"con {con_punti(c):>5} caratteri:       ", con_punti(numeri // c))
```

```text
numeri al secondo (stereo): 88.200
numeri nell'onda di 240 s:  21.168.000
caratteri di 6 strofe:      576
numeri per ogni carattere:  36.750
con   200 caratteri:        105.840
con 3.000 caratteri:        7.056
```

La strofa è inventata, e le sei strofe sono un'ipotesi su quanto sia lungo il
testo di una canzone. Con questa ipotesi il testo conta 576 caratteri e l'onda
21.168.000 numeri, cioè 36.750 numeri per ogni carattere. Il rapporto dipende
dalla lunghezza del testo: con 200 caratteri sale a 105.840, con 3.000 scende a
7.056. Per un testo compreso fra qualche centinaio e qualche migliaio di
caratteri, quindi, il rapporto va da circa centomila numeri per carattere, per
i testi più corti, a qualche migliaio, per i più lunghi.
Dipende anche dal suono: una canzone più corta, o registrata su un solo canale,
lo abbassa in proporzione.

## L'allineamento fra testo e tempo

Scriviamo il testo come la sequenza delle sue sillabe,
$\boldsymbol{\ell} = (\ell_1, \dots, \ell_L)$. Come nel {doc}`riconoscimento
vocale </SpeechRecognition/modelli-asr>`, si chiama **allineamento** la
corrispondenza fra le parti del testo e i frame del suono. In questo caso, dati
$\boldsymbol{\ell}$ e una rappresentazione di $n$ frame, un allineamento
assegna a ogni sillaba il frame in cui essa comincia. Lo si scrive
$\mathbf{a} = (a_1, \dots, a_L)$, con $a_j \in \{0, \dots, n-1\}$ (i frame si
contano a partire da 0) e $a_1 < a_2 < \dots < a_L$, perché le sillabe si
cantano nell'ordine in cui sono scritte.

La {numref}`fig-musica-sillaba-nel-tempo` mostra la prima riga della strofa
inventata, prima come sequenza di sillabe e poi distesa sul tempo di una
melodia. Ogni sillaba comincia su una nota, una vocale tenuta occupa una nota
lunga, e durante una pausa strumentale non cade nessuna sillaba. [L'istante in
cui cade ciascuna sillaba è un'informazione che il testo non
contiene]{.pt-matita}, e il modello deve ricavarla da un'altra fonte.

```{figure} ../figures/musica-sillaba-nel-tempo.svg
:name: fig-musica-sillaba-nel-tempo
:alt: Due pannelli uno sopra l'altro. In alto, la prima riga di una strofa inventata come fila di otto sillabe in ordine, Sul, la, ri, va, del, la, not, te, senza nessun istante associato. In basso, la stessa riga distesa sull'asse del tempo da 0 a 8 secondi, su una griglia di note a varie altezze, con una sillaba su ogni nota. La sillaba ri cade su una nota lunga, in cui la vocale è tenuta; fra va e del c'è una pausa di un secondo e mezzo in cui non cade nessuna sillaba; l'ultima sillaba, te, occupa una nota di due secondi. Linee tratteggiate collegano ogni sillaba in alto all'inizio della sua nota e non si incrociano mai: l'ordine del testo resta quello della musica.
:width: 100%

Il testo è una fila di sillabe senza istanti; la musica le distende sull'asse
dei secondi, qui una per nota, con vocali tenute e pause in cui nessuna
sillaba cade. Ogni linea tratteggiata arriva all'inizio di una nota, l'istante
in cui la sillaba comincia.
```

`````{tab} Elementare

Chi prepara i file del karaoke riceve il testo di una canzone in righe di
sillabe, già in ordine, e deve segnare l'istante in cui comincia ciascuna,
perché l'evidenziatore sullo schermo passi da una sillaba alla successiva
insieme al cantante. Non può però cambiare l'ordine: la quinta sillaba non
viene mai prima della quarta.

Quanti allineamenti possibili ha davanti? Con due sillabe e quattro istanti, i
modi si possono contare a mano. Se la prima sillaba comincia al primo istante,
la seconda può cominciare al secondo, al terzo o al quarto; se la prima
comincia al secondo, per la seconda restano il terzo e il quarto; se la prima
comincia al terzo, resta soltanto il quarto. I modi sono sei, e crescono in
fretta a ogni sillaba e a ogni istante in più. Per una sola riga di otto
sillabe in otto secondi, come quella della
{numref}`fig-musica-sillaba-nel-tempo`, con cinquanta istanti possibili al
secondo, i modi sono circa quindici milioni di miliardi. Per una canzone intera
di quattro minuti e duecentodieci sillabe, il numero ha
quattrocentocinquantotto cifre.

Questi numeri, per di più, sono stime per difetto, perché contano soltanto
l'istante in cui comincia ogni sillaba. Resta da scegliere quanto
dura ciascuna sillaba, anche quando si allunga su più note di fila, e se dopo
di essa c'è un secondo e mezzo in cui la band suona da sola: sono altre
scelte, che moltiplicano ancora le possibilità.

Sul foglio non è scritto nessun allineamento, e chi prepara il karaoke trova
quello giusto ascoltando la registrazione. Un programma che deve inventare la
canzone non ha niente da ascoltare: deve scegliere l'allineamento da sé,
insieme alla musica che lo rende giusto.

Se invece arriva un file con gli istanti già segnati, l'allineamento possibile
è uno solo, e il lavoro si riduce a una copiatura: è ciò che fa uno spartito,
che indica quando comincia ogni nota. Se il file segna soltanto l'istante in
cui comincia ogni riga, le possibilità diminuiscono molto, ma dentro ciascuna
riga la posizione delle sillabe resta da decidere.

Questo conteggio vale però solo finché ogni sillaba scritta si canta una volta.
Il ritornello compare sul foglio una volta, mentre il cantante lo ripete tre
volte: le sillabe da disporre sono quindi quelle cantate, più numerose di
quelle scritte, e il foglio non dice quante volte il ritornello torni né dove.
Il conteggio presuppone anche che canti una voce sola. In un duetto le sillabe
dei due cantanti possono cominciare nello stesso istante, e nel file del
karaoke ciascun cantante ha i propri istanti, da segnare separatamente.

`````

`````{tab} Superiore

Le sequenze $a_1 < \dots < a_L$ corrispondono ai sottoinsiemi di $L$ frame
scelti fra $n$, e il loro numero è quindi

$$
\#\{\mathbf{a}\} = \binom{n}{L}.
$$

Ad esempio, per $L = 2$ sillabe in $n = 4$ frame gli allineamenti sono
$\binom{4}{2} = 6$. Il conteggio considera soltanto gli istanti d'inizio; se
si aggiungono la durata di ogni sillaba e le pause, le possibilità crescono
ancora. Lo stesso allineamento si può descrivere anche in modo inverso, come
la funzione non decrescente che associa a ogni frame l'indice dell'ultima
sillaba cominciata, e che vale zero prima della prima sillaba. Gli $a_j$ sono
allora i frame in cui questa funzione aumenta di uno.

Quando l'allineamento non è dato in ingresso, diventa una variabile nascosta, e
la distribuzione condizionata si scrive

$$
p(\mathbf{x} \mid \boldsymbol{\ell})
  = \sum_{\mathbf{a}} p(\mathbf{x} \mid \boldsymbol{\ell}, \mathbf{a})\,
    p(\mathbf{a} \mid \boldsymbol{\ell}),
$$

dove $p(\mathbf{a} \mid \boldsymbol{\ell})$ indica quali allineamenti sono
plausibili per quel testo, $p(\mathbf{x} \mid \boldsymbol{\ell}, \mathbf{a})$
quale suono realizza un allineamento dato, e la somma si estende ai
$\binom{n}{L}$ allineamenti ammessi. Questa scrittura non proviene dagli
articoli citati: la introduciamo per dare un nome all'incognita. Ha la stessa
struttura della CTC del riconoscimento vocale, che somma sugli allineamenti fra
frame e lettere, ma con i ruoli di testo e suono scambiati; non descrive
l'algoritmo di nessuno dei sistemi del capitolo.

Quando $\mathbf{a}$ è fornito dall'esterno, come dalla partitura di un
cantante sintetico, $p(\mathbf{a} \mid \boldsymbol{\ell})$ si concentra su un
solo valore e la somma si riduce a un unico termine. Quando ne è fornita
soltanto una parte, come gli istanti d'inizio delle frasi, la somma rimane, ma
ristretta agli allineamenti in cui la prima sillaba di ogni frase cade nel
frame indicato.

Il modello vale finché ogni sillaba scritta è cantata una volta sola. In
presenza di ritornelli e ripetizioni, $\mathbf{a}$ va definito sulle sillabe
cantate e non su quelle scritte; la sequenza cantata è un'espansione di
$\boldsymbol{\ell}$ che il testo non fornisce, ed è quindi anch'essa
un'incognita.

Vale inoltre per una voce sola. In un duetto, o quando un coro canta parole
diverse da quelle della voce principale, due sillabe possono cominciare nello
stesso frame, e una sola sequenza strettamente crescente non basta più: serve
un allineamento per ciascuna voce. Il **melisma**, una sillaba distesa su più
note, rientra invece nel modello, perché $\mathbf{a}$ indica
soltanto il frame in cui la sillaba comincia; il numero di note che la sillaba
occupa in seguito è una delle scelte di durata che il conteggio esclude.

`````

Contiamo ora gli allineamenti sulla strofa inventata, con un codec a cinquanta
frame al secondo, la stessa frequenza del codec di MusicGen. Le ipotesi
sono tre: le strofe sono sei, ogni sillaba scritta si canta una volta, e le
sillabe si contano una per una, senza fondere la vocale finale di una parola
con quella iniziale della successiva (la sinalefe del verso italiano).

```python
from itertools import combinations
from math import comb

# Le sillabe di una strofa, contate senza sinalefe.
strofa = ("Sul la ri va del la not te u na lu ce pic co la re sta "
          "e il ma re ri pe te pia no il no me che non ti ho det to")
sillabe = strofa.split()
strofe = 6
L = len(sillabe) * strofe     # sillabe dell'intera canzone

r = 50                        # frame al secondo
D = 240                       # secondi
n = r * D                     # frame della canzone


def con_punti(x):
    return f"{x:,}".replace(",", ".")


# il caso più piccolo: 2 sillabe in 4 istanti, contati da 0
coppie = list(combinations(range(4), 2))
print("modi di porre 2 sillabe in 4 istanti:", len(coppie))
print(coppie)

# la prima riga: otto sillabe distese su otto secondi
riga = sillabe[:8]
modi_riga = comb(r * 8, len(riga))
print("sillabe per strofa:", len(sillabe))
print("prima riga:", " ".join(riga))
print("modi di porre 8 sillabe in 8 s:", con_punti(modi_riga))

# la canzone intera: L istanti d'inizio crescenti fra n frame
modi = comb(n, L)
print("sillabe della canzone:", L, " frame:", con_punti(n))
print("cifre del numero di allineamenti:", len(str(modi)))
```

```text
modi di porre 2 sillabe in 4 istanti: 6
[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
sillabe per strofa: 35
prima riga: Sul la ri va del la not te
modi di porre 8 sillabe in 8 s: 15.148.408.086.508.950
sillabe della canzone: 210  frame: 12.000
cifre del numero di allineamenti: 458
```

Con quattro istanti, le due sillabe si possono disporre nei sei modi elencati.
Con 400 frame a disposizione, la prima riga ammette 15.148.408.086.508.950
allineamenti, e la canzone da 210 sillabe in 12.000 frame ne ammette un numero
di 458 cifre. Il conteggio considera soltanto gli istanti d'inizio e quindi
sottostima il problema, ma basta a mostrare che l'allineamento non si può
trovare per tentativi.

## Cinque risposte alla stessa domanda

La prima risposta è la partitura, nella quale chi compone scrive
l'allineamento insieme alle note, perché ogni nota indica quando comincia e
quanto dura. Nella sintesi del canto a partire da uno spartito, il testo,
l'altezza e la durata di ogni nota sono dati in ingresso
{cite}`liu2022diffsinger`, e Vocaloid 2 fa coincidere l'attacco della vocale
di ogni sillaba con l'istante in cui comincia la nota
{cite}`kenmochi2007vocaloid`. La descrive la sezione {doc}`la voce che
canta </GenerazioneMusica/la-voce-che-canta>`.

La seconda affida l'allineamento all'attenzione, che impara dove
guardare. L’{doc}`attenzione </Transformers/attenzione>` è il meccanismo con
cui una rete, a ogni passo, decide su quali parti dell'ingresso concentrarsi.
In questo caso l'ingresso è il testo: addestrato su moltissime canzoni insieme
alle loro parole, il modello impara da solo a quale punto del testo corrisponde
il suono che sta producendo.

Jukebox applica questa idea a segmenti di canzone di circa 24 secondi,
ciascuno accompagnato dalla porzione di testo corrispondente. In uno dei suoi
strati le posizioni del testo su cui il modello si concentra seguono le parole
cantate {cite}`dhariwal2020jukebox`. ACE-Step v1 la applica all'intera
canzone, senza ricevere nessun istante {cite}`gong2025acestep`. Le due strade
sono l'argomento delle sezioni {doc}`la canzone a
token </GenerazioneMusica/la-canzone-come-linguaggio>` e {doc}`tutta la
canzone insieme </GenerazioneMusica/tutta-la-canzone-insieme>`.

La terza è la struttura scritta sezione per sezione. In YuE, se il
testo viene fornito tutto all'inizio, il modello lo segue sempre meno man mano
che la canzone si allunga. Secondo gli autori la corrispondenza comincia a
peggiorare dopo circa 3.000 token audio, una trentina di secondi se voce e
accompagnamento occupano due tracce, e oltre i 6.000, circa un minuto, il
modello perde il testo del tutto. Per questo YuE scrive prima di ogni sezione
della canzone (strofa, ritornello, ponte) il suo nome e le sue parole:
l'allineamento resta così da trovare soltanto all'interno della sezione, e il
testo che serve è sempre vicino {cite}`yuan2025yue`.

La quarta affida all'utente l'inizio di ogni frase. Gli autori di DiffRhythm,
fornendo al modello il testo senza istanti, non ottengono un canto
comprensibile, né con un'attenzione né affiancando direttamente il testo al
suono. Il loro modello chiede quindi in quale istante comincia ogni frase, e a
partire da quell'istante i fonemi della frase si dispongono in sequenza, uno
per frame {cite}`ning2025diffrhythm`. Quanto ciascuno debba durare nel canto
non è indicato, e tocca al modello deciderlo.

La quinta è un progetto scritto prima del suono. In ACE-Step 1.5 un
modello di linguaggio scrive in anticipo le caratteristiche del brano (battiti
al minuto, tonalità, durata, struttura) e poi uno schizzo della canzone, a
cinque simboli al secondo. A partire da questo schizzo un modello di diffusione
produce il suono. Durante l'addestramento, inoltre, il modello di diffusione
viene premiato quando la sua attenzione scorre il testo sempre in avanti,
senza saltarne delle parti {cite}`gong2026acestep`. Ne parla la sezione
{doc}`prima il progetto </GenerazioneMusica/prima-il-progetto>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Con Vocaloid 2, il motore del 2007, Hatsune Miku canta unendo frammenti
  registrati da una cantante reale, senza reti neurali e senza aver imparato
  niente da esempi: la melodia e la durata di ogni sillaba le scrive chi usa il
  programma.
- Una canzone richiede più cose di un brano strumentale: una voce che pronuncia
  parole date, un accompagnamento mescolato alla voce e una forma che si
  mantiene per minuti. Il testo che la descrive sta in un foglio, mentre il
  suono è fatto di milioni di numeri.
- Il foglio non dice in quale istante cade ciascuna sillaba, e gli allineamenti
  possibili sono moltissimi. Ogni sistema ricava quello giusto a modo suo: dalla
  partitura, da un'attenzione che lo impara, dalla struttura scritta sezione
  per sezione, dall'utente che segna l'inizio di ogni frase, oppure da un
  progetto scritto prima del suono.
- Il conteggio vale se ogni sillaba scritta si canta una volta e se canta una
  voce sola. Il ritornello, scritto una volta e cantato più volte, allunga la
  sequenza delle sillabe, e il foglio non dice quante volte torna.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Vocaloid 2, il motore del 2007, sintetizza per concatenazione di frammenti
  registrati (per lo più difoni), senza apprendimento: i frammenti scelti sono
  portati all'altezza richiesta e concatenati, con il timbro smussato alle
  giunzioni {cite}`kenmochi2007vocaloid`.
- Generare una canzone vuol dire estrarre un campione da
  $p(\mathbf{x} \mid \boldsymbol{\ell})$, con $2 D f_s$ numeri nell'onda e
  $n = rD$ frame in una rappresentazione compressa. Rispetto al parlato il
  canto aggiunge istanti assenti da $\boldsymbol{\ell}$, fonemi e durate
  alterati, un mix non separato e una corrispondenza a lungo raggio e non
  biunivoca.
- L'allineamento è $\mathbf{a} = (a_1, \dots, a_L)$ con $a_1 < \dots < a_L$,
  e sui soli istanti d'inizio le possibilità sono $\binom{n}{L}$: un numero di
  458 cifre con $n = 12\,000$ e $L = 210$. Senza partitura l'allineamento è una
  variabile nascosta su cui $p(\mathbf{x} \mid \boldsymbol{\ell})$ somma; la
  partitura riduce la somma a un solo termine, gli istanti d'inizio delle frasi
  la restringono.
- Le cinque risposte sono la partitura (Vocaloid 2, DiffSinger), l'attenzione
  che impara (Jukebox, ACE-Step v1), la struttura per sezioni (YuE), gli
  istanti d'inizio delle frasi forniti dall'utente (DiffRhythm) e il
  pianificatore di ACE-Step 1.5.
- Il modello vale per sillabe cantate una volta sola e per una voce sola. Con
  ritornelli e ripetizioni $\mathbf{a}$ si definisce sulle sillabe cantate, e
  la sequenza cantata è un'ulteriore incognita; voci sovrapposte richiedono un
  allineamento per ciascuna voce.
```

`````

La risposta più semplice è la partitura, e da qui comincia la sezione
{doc}`la voce che canta </GenerazioneMusica/la-voce-che-canta>`. Descrive
che cosa cambia nella sintesi quando la voce deve intonare le note e non
soltanto parlare, e come si passa dai frammenti concatenati a una rete che
produce lo spettrogramma, una rappresentazione del suono con il tempo sull'asse
orizzontale e la frequenza su quello verticale; dallo spettrogramma si ricava
poi l'onda.
