---
titolo_ricerca: "Audio e intelligenza artificiale: il suono oltre la voce"
descrizione: "Che cosa può fare un modello con il suono oltre al parlato:
  riconoscere, generare musica, trattare l'audio come una sequenza di token."
---
# Audio oltre la voce

```{image} ../figures/aperture/audio.png
:class: pt-apertura only-light
:width: 100%
:alt: Un merlo che canta su un ramo, con le onde del canto che escono dal becco.
```

```{image} ../figures/aperture/audio-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un merlo che canta su un ramo, con le onde del canto che escono dal becco.
```

Un mattino di primavera punti il telefono verso una siepe e apri
un'applicazione. Tra le foglie canta un merlo che non riesci a vedere, e sullo
schermo compare un nome: *Turdus merula*. L'applicazione si chiama BirdNET ed è
nata dalla collaborazione fra il laboratorio di ornitologia della Cornell
University e l'università tecnica di Chemnitz. Riconosce migliaia di specie di
uccelli dal solo canto, un compito per il quale una persona deve allenare
l'orecchio per anni. In quel canto non ci sono parole né frasi, ma soltanto un
fischio modulato, e al modello dell'applicazione quel fischio basta per dare un
nome alla specie che lo ha prodotto.

Il canto degli uccelli occupa soltanto un angolo di un mondo molto più vasto,
quello dei suoni. Un modello può generare musica su richiesta, ad esempio un
brano per pianoforte che nessuno ha mai suonato. Il sistema di sorveglianza di
un magazzino deve distinguere, al buio, un allarme da una sirena lontana, e il
tintinnio di un vetro rotto dal rumore del vento. Un tecnico, dal ronzio anomalo
di un motore, capisce che un cuscinetto sta per cedere. Tutti questi suoni sono
audio, e quasi nessuno è voce.

Per farsi un'idea di quanto sia grande questo mondo si può partire da
**AudioSet**, il catalogo con cui Google, nel 2017, ha provato a mettere ordine
fra i suoni {cite}`gemmeke2017audioset`. Per prima cosa ha compilato l'elenco
dei suoni che esistono e lo ha ordinato ad albero, dal generale al particolare,
ottenendo 632 categorie: dal latrato di un cane al colpo di tosse, dal fruscio
della pioggia al suono di una chitarra elettrica. Poi ha cercato gli esempi
delle categorie, ritagliando da video di YouTube frammenti di dieci secondi
ed etichettandoli a mano, e oggi i frammenti raccolti sono oltre due milioni.

Non tutte le categorie, però, hanno ricevuto i loro esempi. Alcune sono soltanto
rami dell'albero, che raggruppano altre categorie senza descrivere un suono;
altre sono state escluse dall'etichettatura perché troppo oscure o troppo facili
da confondere; per altre ancora non si sono trovate abbastanza registrazioni.
Per questo la raccolta che si può scaricare comprende 527 categorie.

Un catalogo così dettagliato presuppone che i suoni diversi dalle parole si
possano distinguere l'uno dall'altro. In effetti ogni sorgente lascia nel
segnale tracce regolari di timbro, di ritmo e di durata: un temporale, ad
esempio, ha un andamento caratteristico, e un motore che si sta guastando
produce un suono anomalo, ma riconoscibile. A differenza di una lingua, però,
questi suoni non hanno un vocabolario di unità dotate di significato, né una
sintassi che le combini.

Il capitolo sul {doc}`riconoscimento vocale </SpeechRecognition/overview>`
tratta il caso della voce nei due versi, dal parlato al testo e dal testo al
parlato. Il campo dell'audio è più ampio, perché comprende tutti i suoni e non
soltanto la voce, e qui se ne pongono le basi, comuni alla voce e agli altri
suoni.

## Il suono, oltre la voce

Nel riconoscimento vocale l'obiettivo è sempre lo stesso: ricavare da un'onda
sonora le parole giuste. Con l'audio in generale l'obiettivo cambia forma, e il
risultato non è più necessariamente un testo. A volte vogliamo un'etichetta
(«questo è un violino»), a volte una lista di etichette valide insieme, i *tag*
(«pioggia, tuono, traffico»), a volte un suono nuovo, che prima non esisteva.

Cambia anche il suono da cui si parte. La voce ha una struttura tutta sua: è
fatta dei pochi suoni elementari di una lingua, del timbro che ciascuno di noi
possiede perché la gola e la bocca fanno da cassa di risonanza, e del ritmo di
chi parla. Un accordo, un temporale o il rombo di un motore non hanno questa
struttura.

`````{tab} Elementare

Prendi due persone che ascoltano per mestiere. La **stenografa** trascrive una
riunione: sente parole e scrive parole, e tutto il significato sta in quelle. Il
**fonico** di un teatro, invece, a occhi chiusi riconosce ogni cosa dal suono:
«quello è un violino, quello un clacson in strada, là fuori sta arrivando un
temporale». Non trascrive niente, perché non ci sono parole da trascrivere,
eppure capisce benissimo che cosa sta succedendo. Sul copione segna anche il
secondo in cui il tuono comincia e quello in cui finisce, perché l'attore deve
attaccare la sua battuta appena il tuono è terminato.

[I due ascoltano con le stesse orecchie, e cambia soltanto ciò che scrivono sul
foglio]{.pt-matita}: righe di dialogo l'una, nomi di suoni e istanti l'altro.

Un sistema di riconoscimento vocale fa il lavoro della stenografa. Il fonico fa
altro: dà un nome ai suoni, elenca tutti quelli che si sentono in una scena,
dice quando ciascuno comincia e finisce, e perfino *ne inventa* di nuovi. I
suoni su cui lavora, per la maggior parte, non hanno niente a che fare con la
voce.

`````

`````{tab} Superiore

Dal punto di vista formale, il riconoscimento vocale è un problema di
trasduzione di sequenze: a partire da una sequenza acustica
$\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ si ricava una sequenza di
parole $\hat{W}$. I compiti dell'audio generale si formalizzano in modi diversi:

- la classificazione, che assegna a un segmento un'unica etichetta fra $C$
  classi ($\hat{y} = \arg\max_c P(c \mid \mathbf{X})$: «violino» oppure
  «pianoforte»);
- il tagging multi-etichetta, in cui più eventi possono essere compresenti e
  ciascuno è dichiarato presente o assente ($\hat{\mathbf{y}} \in \{0,1\}^C$:
  pioggia *e* tuono *e* traffico insieme);
- la rilevazione temporale, che stabilisce *quando* comincia e quando finisce
  ciascun evento;
- la generazione, che consiste nel campionare un $\mathbf{X}$ nuovo da una
  distribuzione appresa, eventualmente condizionata da un testo.

Ciò che questi compiti hanno in comune è che [le rappresentazioni
tempo–frequenza sono le stesse del parlato]{.pt-matita}: lo spettrogramma e la
scala mel si costruiscono allo stesso modo per un colpo di tamburo e per una
vocale, e cambiano soltanto i parametri. La finestra standard di 25 ms, ad
esempio, è tarata sul parlato: è abbastanza corta perché il tratto vocale si
possa considerare stazionario, e abbastanza lunga da contenere almeno due o tre
periodi della frequenza fondamentale. Chi lavora sulla musica allunga la
finestra, per separare note vicine, e aumenta il numero di bande. Cambia invece
tutto ciò che sta a valle (l'obiettivo, la funzione di perdita, l'architettura),
perché la struttura statistica della musica e dei suoni ambientali non è quella
del parlato, che è quasi periodica e vincolata dal tratto vocale.

`````

Questi compiti hanno applicazioni molto concrete. Il riconoscimento dei canti
degli uccelli, applicato alle registrazioni di migliaia di microfoni sparsi in
una foresta, diventa uno strumento per misurare la biodiversità senza
disturbarla. Ascoltare il rumore di una macchina utensile per accorgersi che
«suona storto» è la base della manutenzione predittiva, che interviene prima
che il pezzo si rompa. Riconoscere in una registrazione un vetro infranto o un
grido serve alla sorveglianza acustica. Infine, la classificazione delle scene
sonore («cucina», «stazione», «ufficio») aiuta un apparecchio acustico a
regolarsi secondo l'ambiente in cui si trova chi lo indossa.

## Le fondamenta, prima di tutto

Il passaggio da un'onda di pressione ai numeri su cui lavora un modello è
l'argomento della sezione {doc}`Dal suono alle feature
</Audio/dal-suono-alle-feature>`, e vale per qualunque suono, voce
compresa. Le sue tappe sono queste:

- il campionamento, che trasforma l'onda continua in una sequenza di misure: il
  teorema di Nyquist stabilisce che il numero di misure al secondo deve
  superare il doppio della frequenza più alta che si vuole conservare. Segue la
  quantizzazione, che arrotonda ciascuna misura al più vicino fra i livelli
  disponibili, che sono in numero finito;
- la trasformata di Fourier, che scompone un tratto di segnale nelle frequenze
  pure di cui è composto. Applicata a finestre brevi, una dopo l'altra, produce
  lo spettrogramma, l'immagine del suono, con il tempo su un asse e le frequenze
  sull'altro;
- la scala mel, che riscrive quell'immagine secondo la risoluzione
  dell'orecchio, e gli MFCC, che la riassumono.

Fra queste rappresentazioni, quella che ricorre in quasi tutti i modelli per
l'audio è lo **spettrogramma log-mel**. È uno spettrogramma in cui le frequenze
sono riscritte sulla scala mel, che come l'orecchio è più fitta sui suoni gravi
e più rada sugli acuti, e in cui le intensità sono passate al logaritmo, così
che un sussurro e un urlo stiano sulla stessa scala. Lo si tratta come
un'immagine a un canale, e si costruisce allo stesso modo per il canto di un
merlo, per un accordo di chitarra e per il fragore di un temporale.

## L'idea nuova: l'audio come sequenza di token

La via classica è quella della {numref}`fig-whisper-pipeline`, una catena di
quattro stadi: l'onda diventa un'immagine, lo spettrogramma, e l'immagine entra
in un modello, il Transformer, da cui escono a destra le parole, una per
riquadro. Ciascun riquadro è un *token*, cioè un simbolo preso da un elenco
finito e fissato in anticipo, il vocabolario. Ciò che un token rappresenta
cambia da un modello all'altro (nel disegno una parola intera, altrove una
sillaba o un frammento di suono), ma qualunque sequenza si scrive con i simboli
di quell'elenco. Questo è il senso stretto della parola *token*; in senso più
largo, nei Transformer che elaborano immagini si chiamano token anche le
tessere in cui l'immagine viene suddivisa, che non appartengono a nessun elenco
finito.

```{figure} ../figures/whisper-2022.svg
:name: fig-whisper-pipeline
:alt: "Catena in quattro stadi: la forma d'onda dell'audio diventa uno spettrogramma log-mel; lo spettrogramma entra in un unico blocco Transformer, marcato «encoder → decoder»; da lì escono i token di testo, «il», «gatto», «dorme», uno sotto l'altro."
:width: 100%

La via classica, quella del riconoscimento vocale: l'onda diventa un'immagine, e
l'immagine diventa testo. Nel disegno il Transformer è un blocco solo, ma
contiene l’*encoder*, che riassume lo spettrogramma, e il *decoder*, che ne
ricava le parole una alla volta. Su questa via si basa il capitolo sullo Speech
Recognition, che viene subito dopo. Il secondo modo di guardare l'audio
sostituisce i primi due riquadri, l'onda e la sua immagine, con una fila di
simboli ricavata dall'onda e non dallo spettrogramma.
```

Esiste però un secondo modo di guardare l'audio, che tratta anche il suono come
una sequenza di token. Si fonda sulla distinzione fra discreto e continuo, la
stessa con cui
{doc}`Probabilità e statistica </Matematica/probabilita-statistica>` separa i
due tipi di variabile aleatoria, e la applica a un segnale. Una grandezza è
**discreta** se assume valori separati, presi da un insieme finito o al più
numerabile, come le ventuno lettere dell'alfabeto: fra la A e la B non c'è
nessuna lettera intermedia. Una grandezza è **continua** se può assumere
qualunque valore di un intervallo, come la pressione dell'aria in un dato
istante o una sfumatura di grigio.

Un testo è discreto fin dall'origine, perché è fatto di lettere. Un suono,
invece, nasce continuo: l'onda di pressione che arriva all'orecchio non procede
a scalini né nel tempo né nel valore. Dentro un computer, però, al posto
dell'onda c'è una fila di numeri interi presi da un elenco chiuso. Ogni misura
si scrive con sedici risposte sì/no, cioè con sedici *bit*, e poiché ogni
risposta raddoppia i casi possibili, ciascuna misura assume uno fra 65.536
livelli.

Ogni livello può essere visto come una lettera, quindi un alfabeto esiste già. È
però un alfabeto inadatto, per due ragioni. Le lettere sono troppe, 65.536
contro una ventina; e arrivano troppo fitte, perché per il parlato si prendono
sedicimila misure al secondo, mentre chi parla pronuncia poche parole al
secondo. Da dove vengano i sedici bit e le sedicimila misure lo spiega la
sezione {doc}`Dal suono alle feature </Audio/dal-suono-alle-feature>`.

Lo spettrogramma della {numref}`fig-whisper-pipeline` sposta il problema senza
risolverlo: le sue caselle contengono numeri con la virgola, e dell'elenco
chiuso non resta più nulla. Un modello che legge, come l'encoder della figura,
sa già trattare questi numeri così come sono. Un modello che *scrive* un simbolo
alla volta, invece, deve assegnare una probabilità a ciascuno dei simboli che
possono occupare la posizione successiva, e una probabilità di questo tipo si
può distribuire soltanto su un elenco. È la softmax dei modelli di linguaggio,
che richiede un vocabolario finito.

Si può generare suono anche senza un alfabeto, predicendo direttamente numeri
continui oppure partendo da rumore e ripulendolo un passo alla volta. Sono
strade diverse, e {doc}`la sezione sulla generazione </Audio/generazione-audio>`
ne descrive una. Per seguire la strada dell'alfabeto bisogna rispondere a una
domanda: esiste per il suono un alfabeto abbastanza piccolo perché un modello
possa impararlo, e abbastanza lento, con pochi simboli al secondo, perché il
modello arrivi in fondo a un brano? Se esiste, [tutto l'armamentario costruito
per il linguaggio diventa di colpo applicabile anche al suono]{.pt-matita}.

`````{tab} Elementare

Un testo è fatto con una manciata di lettere, un alfabeto finito, e con quelle
poche decine di simboli si può scrivere qualsiasi cosa. Un modello di linguaggio
sa fare una cosa precisa: dato l'inizio di una frase, indovina il simbolo
successivo, lettera dopo lettera, parola dopo parola.

Al suono si può dare lo stesso trattamento, e gli ornitologi lo fanno da sempre
a mano. Sul taccuino il canto appena sentito diventa «tsii-tsii-tsiuu»: fra le
sillabe che si sanno scrivere, ogni volta si sceglie quella che gli somiglia di
più. Il canto vero non era esattamente così, e la differenza non finisce sul
taccuino. Con tre sole sillabe a disposizione, poi, tutti gli uccelli del bosco
finirebbero per cantare allo stesso modo.

Il rimedio più ovvio è allargare il prontuario delle sillabe e dividere il canto
in pezzi più brevi, ma ha l'inconveniente opposto: il taccuino si riempie di
pagine, e chi deve rileggerlo dall'inizio alla fine per indovinare come prosegue
il canto non arriva in fondo. Fra questi due estremi, un alfabeto troppo povero
e un taccuino troppo lungo da leggere, bisogna trovare una via di mezzo. È il
problema che devono risolvere i codec neurali, le reti che costruiscono
l'alfabeto del suono, e i modelli che generano suono nuovo.

Un modello fa con qualunque suono ciò che gli ornitologi fanno con il canto,
usando un «alfabeto sonoro» suo, costruito apposta. Divide il suono in pezzetti
e di ciascuno fa un riassunto in pochi numeri. Poi confronta quel riassunto con
quelli dei pezzetti-tipo di un elenco fissato prima, e al pezzetto dà il nome
del più somigliante. Quel nome è un token, e sta al suono come una lettera sta
alla parola scritta. A quel punto un brano musicale diventa una *frase* scritta
in quell'alfabeto, e generare musica nuova diventa la stessa cosa che generare
testo nuovo, tanto che la stessa macchina può imparare a farlo: indovina il
pezzetto successivo, poi quello dopo, e così via.

`````

`````{tab} Superiore

Il passaggio essenziale è la quantizzazione, che sostituisce la rappresentazione
continua dell'audio con una sequenza di indici discreti presi da un
*vocabolario* appreso, il *codebook*, formato da $K$ vettori prototipo. Un
encoder comprime dapprima un breve segmento di segnale in un vettore latente; è
questo vettore, e non il segnale, a essere associato al prototipo più vicino, e
del prototipo si conserva soltanto l'indice intero, che costituisce il token.
Indicati con $\mathbf{z}_i$ il latente del segmento $i$ e con
$\mathbf{e}_1, \dots, \mathbf{e}_K$ i prototipi, l'indice scelto è

$$
k_i = \arg\min_{j \in \{1, \dots, K\}} \lVert \mathbf{z}_i - \mathbf{e}_j \rVert_2 ,
$$

e l'operazione è la *quantizzazione vettoriale* del VQ-VAE
{cite}`oord2017neural`. L'audio diventa così una sequenza di $L$ interi,
$\mathbf{k} = (k_1, \dots, k_L)$ con $k_i \in \{1, \dots, K\}$, che ha
esattamente la stessa forma di un testo tokenizzato. Nei codec a più codebook
ogni passo porta più di un indice, e la sequenza diventa un fascio di sequenze
parallele, di cui si occupa la
{doc}`sezione sui codec neurali </Audio/codec-neurali>`. Di quanto si accorci la
sequenza dipende dal rapporto fra la frequenza di campionamento e quella dei
latenti. Ad esempio, un codec come EnCodec, a $24$ kHz, produce $75$ latenti al
secondo, uno ogni $320$ campioni, e trenta secondi di audio passano da
$720\,000$ campioni a $L = 2250$ passi.

Da qui il collegamento con i modelli linguistici è diretto, perché un
Transformer autoregressivo può modellare la sequenza degli indici
fattorizzandone la probabilità:

$$
P(\mathbf{k}) = \prod_{i=1}^{L} P(k_i \mid k_1, \dots, k_{i-1}),
$$

dove $k_i$ è il token audio in posizione $i$ e ogni fattore è una softmax sulle
$K$ voci del codebook. È la stessa fattorizzazione, termine per termine, della
{doc}`sezione sui grandi modelli linguistici </Transformers/llm>`, con i token
audio al posto delle parole. Su questo schema si basano sistemi come AudioLM e
MusicLM: prima si apprende un *alfabeto* del suono, poi si scrive in
quell'alfabeto con un modello di linguaggio. Restano due difficoltà: costruire
un alfabeto che perda poca fedeltà, e modellare bene sequenze di token molto
lunghe. Sono i due problemi che i codec neurali e i modelli di generazione
devono risolvere.

`````

Per il testo è la lingua a fornire l'alfabeto, perché le lettere e le parole
sono già simboli. L'audio invece è un'onda continua: in natura un alfabeto
sonoro non esiste, e quello dei livelli digitali ha troppe lettere, e troppo
fitte. Un alfabeto adatto va quindi costruito, e costruirlo è già di per sé un
problema di apprendimento difficile. Un alfabeto troppo povero rende il suono
metallico e irriconoscibile; d'altra parte, più lo si vuole fedele, più si
allunga la sequenza di token da scrivere e da leggere, finché nessun modello
riesce ad arrivare in fondo. Di questo compromesso si occupano i codec neurali,
e la loro costruzione precede la generazione, perché senza un buon alfabeto un
modello che genera un simbolo alla volta non avrebbe nulla con cui scrivere.

## Dal riconoscere al generare

In questo capitolo il percorso va dal riconoscere al creare: si comincia dando
un nome ai suoni, poi si addestra un modello sul suono senza etichette,
se ne costruisce l'alfabeto e infine lo si usa per scrivere suono nuovo.

- **Classificazione audio**: dare un nome ai suoni, passando dallo spettrogramma
  a un'etichetta o a una lista di tag, con modelli che vanno dalle prime reti
  convoluzionali (CNN) fino ai Transformer audio, e con AudioSet come banco di
  prova.
- **Rappresentazioni auto-supervisionate**: un modello impara com'è fatto il
  suono *senza che nessuno gli dica mai che cosa sta ascoltando*, sfruttando le
  enormi quantità di audio mai trascritto. È la strada che
  wav2vec 2.0 e i modelli affini hanno percorso sulla voce.
- **Codec neurali**, l'alfabeto sonoro dei token: una rete impara a comprimere
  l'audio in pochi token e a ricostruirlo a partire da quelli, unendo
  compressione e apprendimento.
- **Generazione audio e musica**: scrivere suono nuovo. Prima lo si genera un
  campione alla volta (WaveNet), poi un Transformer produce i token di un codec,
  e infine si genera lo spartito al posto del suono. Accanto a queste strade c'è
  la diffusione, il metodo nato per le immagini che parte da rumore puro e lo
  ripulisce un passo alla volta, descritto in dettaglio nel
  {doc}`capitolo sui modelli di diffusione </ModelliDiffusione/overview>`.

In ogni tappa l'idea di fondo è la stessa: trasformare il suono in qualcosa che
una rete sa trattare, si tratti di un'immagine tempo–frequenza o di un alfabeto
di token.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'audio comprende molto più della voce: la musica, i suoni dell'ambiente, i
  versi degli animali. AudioSet {cite}`gemmeke2017audioset`, con oltre due
  milioni di frammenti da dieci secondi presi da YouTube, con etichette scelte
  fra 527 categorie di suoni, dà un'idea di quanto sia vasto questo mondo.
- Cambiano le domande: oltre a «che cosa ha detto» ci si chiede «che suono è
  questo», «quali suoni ci sono in questa registrazione», «quando comincia
  ciascuno», e perfino «fammene sentire uno nuovo».
- La sezione *Dal suono alle feature* spiega come un suono diventa una serie di
  numeri, e i numeri un'immagine. Questo procedimento vale per qualsiasi suono,
  ed è il punto di partenza di tutte le sezioni che seguono e del
  {doc}`capitolo sul riconoscimento vocale </SpeechRecognition/overview>`.
- Il filo conduttore: se il suono si può scrivere con un alfabeto di poche
  migliaia di simboli, i token, e con non troppi simboli al secondo, allora la
  stessa macchina che indovina la parola successiva di una frase può indovinare
  il pezzetto di suono successivo di un brano. Un alfabeto esiste già, quello
  dei livelli con cui si misura l'onda, ma ha troppe lettere, e troppo fitte.
- Le quattro tappe: riconoscere i suoni, imparare dal suono senza
  etichette, costruire l’alfabeto, generare suono nuovo.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'audio comprende molto più della voce: musica, suoni ambientali, bioacustica.
  AudioSet {cite}`gemmeke2017audioset`, un'ontologia di 632 categorie la cui
  raccolta pubblicata conta oltre 2 milioni di clip da YouTube su 527 classi, dà
  la misura del problema.
- Cambiano i compiti: oltre alla trascrizione ci sono la classificazione, il
  tagging di più eventi compresenti, la loro rilevazione temporale e la
  generazione di suono nuovo. La struttura statistica della musica e dei suoni
  ambientali è diversa da quella del parlato.
- Le feature di base (campionamento, quantizzazione, spettrogramma, scala mel,
  MFCC) sono costruite nella sezione *Dal suono alle feature* e valgono per
  qualsiasi suono: costituiscono il punto di partenza comune, e nelle sezioni
  successive non vengono ripetute.
- Il filo conduttore: l'audio digitale è già discreto (interi su $2^{16}$
  livelli, decine di migliaia al secondo), ma questo alfabeto ha troppe lettere,
  e troppo fitte. WaveNet lo usa riducendo i livelli a $256$, e richiede un
  passo di generazione per ogni campione. Serve quindi un vocabolario appreso,
  piccolo e a passo lento, su cui una softmax autoregressiva si possa
  distribuire; con un vocabolario così tutto l'armamentario dei Transformer
  diventa applicabile. È il passaggio che porta ai codec neurali e alla
  generazione.
- Le quattro tappe: classificazione, rappresentazioni
  auto-supervisionate, codec neurali, generazione audio e musica.
```

`````

Il percorso comincia dal basso, cioè da ciò che diventa un suono quando entra in
un computer: misure, livelli, frequenze, e l'immagine che le mette in fila. È
l'argomento della sezione
{doc}`Dal suono alle feature </Audio/dal-suono-alle-feature>`, su cui si
appoggia tutto ciò che segue, compreso l'alfabeto che stiamo cercando.
