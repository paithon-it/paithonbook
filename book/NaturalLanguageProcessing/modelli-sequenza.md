---
titolo_ricerca: "Modelli di sequenza: da RNN e LSTM ai Transformer"
descrizione: "Come si leggono le sequenze: reti ricorrenti, gradiente che
  svanisce, LSTM e GRU, un esempio in PyTorch e il passaggio dalle ricorrenze
  all'attenzione."
---
# Modelli di sequenza: da RNN ai Transformer

«Il gatto nero salta sul muro, e dopo un attimo lo scavalca.» Leggi questa
frase da sinistra a destra, una parola alla volta: quando arrivi a «lo», sai già
che cosa viene scavalcato, perché hai tenuto a mente le parole lette prima. Il
linguaggio funziona così: ogni parola prende senso dal contesto, e in buona
parte dalle parole che la precedono. Ne segue che l'ordine fa parte del
significato, e che le parole di «Il gatto nero salta sul muro» non si possono
rimescolare a piacere, come gli oggetti in un sacchetto.

Le reti incontrate finora non sanno tenere a mente ciò che hanno letto. Una
rete *feed-forward*, come il percettrone multistrato o la rete convoluzionale,
calcola l'uscita soltanto dall'ingresso che riceve in quel momento: l'ingresso
ha una dimensione fissa, e da un esempio al successivo la rete non conserva
nulla. I classificatori della {doc}`sezione sulla classificazione
<classificazione-testo>` aggiravano questo limite riducendo la frase a un
vettore di lunghezza fissa (il sacchetto di parole o la media degli
embedding), e in questo modo ne perdevano l'ordine. Gli n-gram conservano
l'ordine, ma solo per le ultime $n-1$ parole, e trattano ogni parola come un
simbolo isolato: per loro «gatto» e «micio» sono parole senza alcun legame.

Un modello che deve comprendere o generare un testo ha invece bisogno di due
capacità in più. Deve accettare una sequenza di lunghezza qualsiasi, perché le
frasi non hanno tutte lo stesso numero di parole, e deve conservare, parola
dopo parola, un riassunto di ciò che ha già letto. Fra gli anni Ottanta e il
2017 a queste esigenze hanno risposto le reti ricorrenti. Come gli n-gram, una
rete ricorrente può prevedere la parola successiva, ma con un contesto che non
viene troncato a una distanza fissa. Le parole, inoltre, entrano nella rete
come embedding: due parole di significato vicino, come «gatto» e «micio», sono
rappresentate da vettori vicini, e tendono quindi a produrre riassunti simili.
Poi è arrivata l'architettura dei Transformer, su cui oggi si
costruiscono i grandi modelli linguistici e a cui è dedicato il
{doc}`capitolo che segue </Transformers/overview>`.

## Le reti ricorrenti: una memoria che scorre nel tempo

Una **rete neurale ricorrente** (RNN, *recurrent neural network*) legge la
frase una parola alla volta e, a ogni passo $t$, aggiorna un vettore di
lunghezza fissa, detto **stato nascosto** $\mathbf{h}_t$. Il nuovo stato si
calcola a partire da due soli elementi: la parola corrente, già trasformata nel
suo embedding $\mathbf{x}_t$, e lo stato del passo precedente
$\mathbf{h}_{t-1}$. All'inizio della sequenza lo stato precedente è
$\mathbf{h}_0$, di solito un vettore di zeri. In questo modo $\mathbf{h}_t$
riassume tutto ciò che la rete ha letto fino a quel momento, senza un limite
fisso alla lunghezza del contesto. Lo stato si chiama nascosto perché resta
all'interno della rete: l'uscita, $\hat{\mathbf{y}}_t$, se ne ricava con un
calcolo a parte.

La funzione che calcola $\mathbf{h}_t$ a partire da $\mathbf{x}_t$ e da
$\mathbf{h}_{t-1}$ si chiama **cella**, e i suoi pesi sono gli stessi a ogni
passo. Per vederlo si «srotola» la rete nel tempo, come nella
{numref}`fig-rnn-srotolata`: si disegna una copia della cella per ogni passo, e
ciascuna copia è collegata alla successiva attraverso lo stato. Le copie non
sono reti diverse, ma soltanto un modo di disegnare il calcolo: la cella è una
sola, con gli stessi pesi al passo 3 e al passo tremila. Ecco perché una rete
ricorrente resta piccola anche su testi lunghissimi: [se il testo si allunga,
si allunga il disegno, e non la rete]{.pt-matita}.

```{figure} ../figures/rnn-srotolata.svg
:name: fig-rnn-srotolata
:alt: La stessa cella ricorrente ripetuta ai passi t-1, t e t+1, con lo stato nascosto passato in avanti da una cella all'altra; a ogni passo entra una parola ed esce la scommessa sulla parola successiva.
:width: 95%

Una RNN srotolata nel tempo: la stessa cella, con gli stessi pesi, ai passi
$t-1$, $t$ e $t+1$. A ogni passo la cella riceve l'ingresso $\mathbf{x}_t$ e lo
stato $\mathbf{h}_{t-1}$, e produce il nuovo stato $\mathbf{h}_t$ e la
previsione $\hat{\mathbf{y}}_t$, che a seconda del compito è la parola
successiva o l'etichetta della parola corrente. Le tre copie rappresentano tre
istanti, e non tre reti.
```

`````{tab} Elementare

Mentre leggi un libro, tieni accanto un foglietto su cui scrivi, riga dopo
riga, un riassunto di ciò che è successo fino a quel punto. Per ogni riga nuova
fai sempre lo stesso gesto: guardi la riga, guardi il foglietto e riscrivi il
foglietto aggiornato. Il foglietto è lo stato nascosto, e il gesto che ripeti è
la cella della RNN. A ogni riga lavora «la stessa mano», e per questo la rete
ha bisogno di pochi parametri anche per testi lunghissimi: non impara un gesto
diverso per ogni riga, ma ne impara uno solo e lo riusa ogni volta.

Il foglietto, però, non è la risposta che consegni. A ogni riga, appena hai
aggiornato il foglietto, gli dai un'occhiata e dici che cosa ne pensi: quale
parola verrà dopo, oppure di che cosa parla la frase. Questa è la risposta, e
la ricavi dal foglietto con un secondo gesto, più breve del primo; il
foglietto, invece, resta un appunto che tieni per te.

Come impara la mano a lavorare meglio? Ogni tanto ti fermi, confronti le
risposte che hai dato con ciò che il libro diceva davvero e ripercorri le righe
all'indietro, per capire in quale punto il gesto ti ha portato fuori strada.
Ripercorrerle tutte, però, vorrebbe dire tenere sotto gli occhi mille righe
insieme, e sul tavolo non c'è spazio per tutte. Per questo si lavora a blocchi,
per esempio di trenta righe: correggi la mano guardando quelle trenta righe,
poi riparti dal foglietto così com'è, senza tornare a vedere come ci sei
arrivato.

Al confine fra un blocco e il successivo il foglietto non viene azzerato: passa
al blocco dopo così com'è, e la lettura in avanti non si interrompe mai. A
fermarsi al confine è soltanto la correzione, e questa scorciatoia ha una
conseguenza precisa: la mano non impara mai a legare un fatto della riga cinque
a un fatto della riga sessanta, perché quando bisognerebbe correggere quel
legame la riga cinque non è più sul tavolo.

`````

`````{tab} Superiore

A ogni passo temporale $t$ la cella combina l'ingresso corrente $\mathbf{x}_t$
con lo stato precedente $\mathbf{h}_{t-1}$ mediante una trasformazione lineare
seguita da una non linearità. È lo schema che Jeffrey Elman descrive nel 1990
{cite}`elman1990finding`, e che da allora si chiama **rete ricorrente
semplice**. Nella notazione di oggi si scrive così:

$$
\mathbf{h}_t = \tanh\!\left(\mathbf{W}_{hh}\,\mathbf{h}_{t-1} + \mathbf{W}_{xh}\,\mathbf{x}_t + \mathbf{b}_h\right),
\qquad
\hat{\mathbf{y}}_t = \mathrm{softmax}\!\left(\mathbf{W}_{hy}\,\mathbf{h}_t +
\mathbf{b}_y\right).
$$

Qui $\mathbf{h}_t \in \mathbb{R}^d$ è lo stato nascosto, di dimensione $d$
fissata da chi progetta la rete; $\mathbf{x}_t$ è l'ingresso al passo $t$ e
$\hat{\mathbf{y}}_t$ è la distribuzione di probabilità sul vocabolario. Le
matrici $\mathbf{W}_{hh}, \mathbf{W}_{xh}, \mathbf{W}_{hy}$ contengono i pesi,
e i vettori $\mathbf{b}_h, \mathbf{b}_y$ sono i bias. Si noti che queste
matrici non dipendono da $t$: sono *condivise* lungo tutta la sequenza
(*weight sharing*). La rete si addestra con la **backpropagation through
time** (BPTT), cioè con la retropropagazione applicata alla rete srotolata.

Quando la rete si usa come modello di linguaggio sulla frase
$w_1, \dots, w_n$, riceve come $\mathbf{x}_t$ l'embedding di $w_t$, e
$\hat{\mathbf{y}}_t$ stima $P(w_{t+1} \mid w_1, \dots, w_t)$. È la stessa
previsione degli n-gram, ma con un contesto che non viene troncato.
L'addestramento minimizza la cross-entropia media sulla parola successiva,
$\mathcal{L} = -\frac{1}{n-1}\sum_{t=1}^{n-1} \log \hat{y}_{t,\,w_{t+1}}$,
dove $\hat{y}_{t,\,w}$ è la componente di $\hat{\mathbf{y}}_t$ relativa alla
parola $w$. La perplessità della {doc}`sezione sugli n-gram <modelli-ngram>` è
$e^{\mathcal{L}}$ se si usa il logaritmo naturale, che è quello delle librerie,
e coincide con il $2^{H}$ calcolato in bit sulle stesse predizioni. Senza la
softmax si ottengono i *logit*, i punteggi grezzi. `nn.CrossEntropyLoss`
richiede in ingresso proprio i logit, perché calcola al suo interno sia la
softmax sia il logaritmo; per questo motivo, in PyTorch, l'ultimo strato di un
classificatore omette la softmax.

La rete srotolata, però, ha un costo in memoria: su una sequenza di mille
passi equivale a una rete profonda mille strati, e per retropropagare bisogna
conservare tutte le attivazioni intermedie. Su un testo lungo, o su un flusso
continuo di dati, questa strada non è praticabile. Il rimedio prende il nome di
**BPTT troncato** (*truncated BPTT*): si divide la sequenza in blocchi di
lunghezza fissa, tipicamente qualche decina di passi, si retropropaga
all'interno di ciascun blocco e al confine si stacca lo stato nascosto. Il
blocco successivo riceve così lo stato come una costante, privo della storia
dei calcoli che lo hanno prodotto. In PyTorch basta una chiamata,
`h = h.detach()`; per la LSTM, il
cui stato è una coppia, la stessa operazione si applica a entrambi gli
elementi: `h = tuple(s.detach() for s in h)`.

Il troncamento ha una conseguenza nota: poiché il gradiente non attraversa mai
il confine del blocco, la rete non può imparare dipendenze più lunghe del
blocco. In avanti lo stato continua a propagarsi e a trasportare informazione;
a fermarsi al confine è soltanto il segnale di apprendimento. Quando si dice
che una rete ricorrente ha difficoltà con le dipendenze lunghe, quindi, la
ragione è duplice: da una parte la matematica del gradiente che svanisce,
dall'altra questa scelta di progetto, necessaria perché l'addestramento stia
in memoria.

`````

## Dipendenze a lungo termine: il gradiente che svanisce

In linea di principio una RNN può collegare la prima parola di una frase
all'ultima; in pratica impara a farlo male. Nella frase «Le chiavi che ho
lasciato ieri sul tavolo della cucina di mia nonna… sono sparite», ad esempio,
il verbo si accorda con «chiavi», e fra le due parole ce ne sono undici. Legami
di questo tipo si chiamano **dipendenze a lungo termine** (*long-term
dependencies*). Una rete ricorrente è in grado di rappresentarle; la
difficoltà sta nell'insegnargliele.

Perché l'errore sul verbo corregga il modo in cui la rete ha trattato
«chiavi», il gradiente (il segnale di correzione che risale all'indietro)
deve ripercorrere una dozzina di passi. A ogni passo viene moltiplicato per la
jacobiana della cella, la matrice delle derivate dello stato nuovo rispetto al
vecchio. Se questi fattori lo rimpiccioliscono, il segnale decade in modo
esponenziale con la distanza, e si dice che il gradiente *svanisce*; se invece
lo ingrandiscono, il gradiente può crescere allo stesso modo, e si dice che
*esplode*.

`````{tab} Elementare

Torniamo al foglietto dei riassunti. A ogni riga lo riscrivi, e ogni
riscrittura attenua un poco i dettagli vecchi per fare posto a quelli nuovi.
Dopo cento riscritture, di ciò che succedeva a pagina uno non resta quasi
nulla. Una mano che ricopiasse i dettagli vecchi senza alterarli potrebbe
conservarli; la difficoltà è insegnarle a farlo.

Alla correzione succede qualcosa di peggio. La correzione funziona come una
freccia: indica alla mano da che parte spostarsi, e di quanto. Per capire dove
la mano ha sbagliato devi risalire le righe una per una, e a ogni riga la
freccia ripassa per la stessa riscrittura che, nella lettura in avanti, aveva
già attenuato i dettagli vecchi: così si accorcia un poco, poi ancora, poi
ancora. Bastano poche decine di righe perché la freccia, arrivata in cima, non
sposti più niente. [La mano si corregge benissimo su ciò che è appena
successo, mentre su ciò che è lontano non riceve nessuna
indicazione]{.pt-matita}.

Le RNN soffrono esattamente di questo doppio smorzamento: i dettagli si
attenuano mentre si legge in avanti, e la correzione si attenua mentre si
risale. Il modello finisce così per «dimenticare» ciò di cui avrebbe ancora
bisogno, ed è questo il problema delle dipendenze a lungo termine.

Ogni tanto capita il contrario. Se il gesto, a ogni riga, allunga la freccia
invece di accorciarla, la freccia cresce mentre risale, e ciò che arriva in
cima è uno strattone che fa sbandare la mano invece di correggerla.

Perché arrivi lo strattone è necessario che un gesto, preso da solo, sappia
allungare la freccia, ma non basta: un gesto può allungarla in una direzione e
il gesto successivo accorciarla proprio in quella, e allora i due si
compensano. Per sapere se lo strattone arriverà bisogna seguire i gesti
nell'ordine in cui si presentano.

Contro lo strattone il rimedio è semplice: se la freccia arriva più lunga di
una misura fissata, la si accorcia a quella misura prima di usarla, senza
cambiarne la direzione. Contro lo smorzamento, invece, un rimedio così non
c'è: serve un foglio diverso.

`````

`````{tab} Superiore

Durante la *backpropagation through time* il gradiente che risale da un passo
lontano si ottiene moltiplicando in cascata molte matrici jacobiane. Il termine
critico ha la forma

$$
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-k}}
= \frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_{t-1}}
\cdot \frac{\partial \mathbf{h}_{t-1}}{\partial \mathbf{h}_{t-2}}
\cdots \frac{\partial \mathbf{h}_{t-k+1}}{\partial \mathbf{h}_{t-k}} ,
$$

cioè un prodotto di $k$ fattori, in cui l'ordine conta perché le jacobiane non
commutano. Nella rete di Elman ogni fattore si scrive per esteso come $\partial
\mathbf{h}_s / \partial \mathbf{h}_{s-1} = \mathrm{diag}\big(1 - \mathbf{h}_s
\odot \mathbf{h}_s\big)\,\mathbf{W}_{hh}$, e poiché la derivata della $\tanh$
non supera $1$, vale la maggiorazione $\big\|\partial \mathbf{h}_t / \partial
\mathbf{h}_{t-k}\big\| \le \|\mathbf{W}_{hh}\|^{k}$, dove $\|\cdot\|$ è la
norma spettrale. Di conseguenza, se il massimo valore singolare di
$\mathbf{W}_{hh}$ è minore di $1$, il gradiente svanisce in modo esponenziale
(*vanishing gradient*); la diagonale, che tende a zero quando le unità
saturano, lo riduce ulteriormente.

Il maggiorante, invece, non dice quando il gradiente esplode: un valore
singolare maggiore di $1$ è una condizione necessaria, ma non sufficiente
{cite}`pascanu2013difficulty`. Contro l'esplosione lo stesso lavoro propone di
limitare la norma del gradiente (*gradient clipping*; Mikolov lo faceva già,
componente per componente). Sia $\mathbf{g}$ il vettore che concatena i
gradienti di tutti i parametri: se $\|\mathbf{g}\| > \tau$, lo si riscala
ponendo $\mathbf{g} \leftarrow \tau\,\mathbf{g}/\|\mathbf{g}\|$ (in PyTorch
`torch.nn.utils.clip_grad_norm_`). Questa operazione cura l'esplosione, ma non
ha alcun effetto sulla scomparsa del gradiente.

Già nel 1991, nella sua tesi {cite}`hochreiter1991untersuchungen`, Sepp
Hochreiter analizza i limiti della rete ricorrente «semplice» sulle sequenze
lunghe, e nel 1994 Yoshua Bengio, Patrice Simard e Paolo Frasconi li
dimostrano {cite}`bengio1994learning`. Il loro risultato descrive un
compromesso e non un divieto: se la rete
conserva l'informazione in modo robusto, cioè in modo che un disturbo non la
cancelli, allora il gradiente svanisce in modo esponenziale. Ne segue che [è
la discesa del gradiente a non riuscire a trovare quei legami, non la rete a
non poterli rappresentare]{.pt-matita}.

`````

## LSTM e GRU: cancelli per la memoria

Nel 1997 Sepp Hochreiter e Jürgen Schmidhuber propongono una soluzione al
problema del gradiente che svanisce: la **LSTM** (*Long Short-Term Memory*,
una memoria a breve termine che dura a lungo) {cite}`hochreiter1997long`.

L'idea è dare alla cella una seconda memoria. Accanto allo stato nascosto
$\mathbf{h}_t$, che si ricalcola da capo a ogni passo, la LSTM conserva un
secondo vettore, lo **stato di cella** $\mathbf{c}_t$ (*cell state*). A ogni
passo lo stato di cella non viene riscritto, ma soltanto ritoccato: una parte
del vecchio contenuto si cancella, si aggiunge una parte di contenuto nuovo, e
il resto passa invariato. Per questo un'informazione scritta nello stato di
cella può sopravvivere a cento parole di distanza.

Tre **cancelli** (*gate*) regolano questi ritocchi. Un cancello è un vettore di
numeri compresi fra zero e uno, e agisce moltiplicando componente per
componente il vettore che lo attraversa: dove vale uno lascia passare tutto,
dove vale zero non lascia passare niente, e con un valore intermedio ne lascia
passare una parte. Questi numeri non sono fissati una volta per tutte: la rete
li calcola a ogni passo a partire dalla parola nuova e dallo stato precedente,
con pesi che si imparano come tutti gli altri. In particolare, il cancello di
dimenticanza $\mathbf{f}_t$ (*forget gate*) decide quanta parte del vecchio
$\mathbf{c}_{t-1}$ conservare, il cancello d'ingresso quanto contenuto nuovo
scrivere, il cancello d'uscita quanta parte di $\mathbf{c}_t$ mostrare in
$\mathbf{h}_t$.

Nel lavoro del 1997, però, il cancello di dimenticanza non c'era. I cancelli
erano soltanto due, d'ingresso e d'uscita, e lo stato di cella si aggiornava
solo per addizione, senza poter mai essere svuotato. Il cancello di
dimenticanza arriva tre anni dopo, con Felix Gers, Jürgen Schmidhuber e Fred
Cummins {cite}`gers2000learning`, per correggere un difetto emerso con l'uso.

Il difetto si presenta su una sequenza che non finisce, dove quindi lo stato
non viene mai azzerato: in questo caso $\mathbf{c}_t$ tende a crescere senza
limite, perché nessun meccanismo lo riporta verso zero. Di conseguenza la
lettura dello stato di cella si satura: il valore passa per la $\tanh$
(nella forma di oggi), che comprime ogni numero fra $-1$ e $1$, e quando
$\mathbf{c}_t$ è molto grande ne esce sempre un valore estremo, qualunque sia
il contenuto memorizzato. La cella smette così di distinguere un contenuto
dall'altro, e torna a comportarsi come una rete ricorrente qualunque. Su un
testo che finisce il difetto non crea problemi; su un flusso che non finisce
mai (una trasmissione, un sensore, una conversazione senza fine) è invece
fatale. Oggi il nome LSTM, senza altre precisazioni, indica la forma con tre
cancelli.

```{figure} ../figures/lstm-gru-cancelli-memoria.svg
:name: fig-cella-lstm
:alt: "Schema interno di una cella LSTM: lo stato della cella attraversa il disegno da sinistra a destra come una linea quasi diretta; tre cancelli regolati da sigmoidi intervengono su di essa, il gate di dimenticanza che cancella, quello di ingresso che scrive e quello di uscita che decide cosa leggere verso lo stato nascosto."
:width: 88%

I tre cancelli della LSTM. La linea che attraversa la cella da parte a parte è
lo stato di cella, che i cancelli modificano poco per volta invece di
riscriverlo da capo a ogni passo. Nel disegno $\mathbf{c}_t$ è lo stato di cella
e $\mathbf{h}_t$ lo stato nascosto; ogni σ è una sigmoide, la funzione che dà a
un cancello i suoi valori fra zero e uno; *forget*, *input* e *output gate* sono
i nomi inglesi dei cancelli che cancellano, scrivono e leggono.
```

L'elemento decisivo della {numref}`fig-cella-lstm` è la linea orizzontale che
attraversa la cella quasi indisturbata, cioè lo stato di cella $\mathbf{c}_t$.
Da un passo all'altro questo stato viene soltanto moltiplicato per il cancello
di dimenticanza $\mathbf{f}_t$ e sommato a un contenuto nuovo. Il gradiente che
risale lungo quella linea incontra quindi, a ogni passo, un solo fattore, e la
rete calcola questo fattore a partire dall'ingresso: dove deve ricordare, può
mantenerlo quasi uguale a uno. Ad esempio, dopo cento passi un fattore
$0{,}999$ lascia passare il $90\%$ del segnale
($0{,}999^{100} \approx 0{,}905$), mentre un fattore $0{,}9$ ne conserva appena
$0{,}9^{100} \approx 0{,}000027$.

Nella rete semplice, invece, il gradiente attraversa a ogni passo la stessa
matrice di pesi $\mathbf{W}_{hh}$ e la derivata della $\tanh$, la funzione che
comprime lo stato fra $-1$ e $1$, e nessun cancello decide, parola per parola,
dove lasciarlo passare.

`````{tab} Elementare

Sul tavolo adesso ci sono due fogli. Il foglietto dei riassunti è quello di
prima, e a ogni riga lo riscrivi da capo. Accanto c'è un taccuino, sul quale
invece non si riscrive niente: ci aggiungi una riga, ne cancelli una, e tutto
il resto rimane dov'è.

Tre manopole, i cancelli (in inglese *gate*), regolano il taccuino e ciò che
ne passa sul foglietto. La prima decide quanta parte di ciò che sta sul
taccuino tenere e quanta dimenticarne. Con la seconda si scrive: prima
prepari l'appunto per esteso,
la frase che scriveresti se dovessi annotare tutto, e poi la manopola
decide quanta parte di quell'appunto annotare davvero. La terza decide quanta
parte del taccuino mostrare sul foglietto. Il taccuino fa da archivio; il
foglietto, invece, è ciò che tieni sott'occhio per rispondere e per leggere la
riga successiva.

Le manopole si girano poco per volta, come il rubinetto dell'acqua. Di quanto
girarle lo decidi riga per riga, guardando la riga nuova e il foglietto, e la
rete impara da sola a deciderlo bene. Se un'informazione serve ancora («stiamo
parlando di *chiavi*, plurale»), la prima manopola resta tutta aperta, dal
taccuino non si cancella niente, e quella riga arriva intatta cento righe più
avanti.

Per la stessa ragione la correzione, risalendo, arriva fino in cima. Sul
foglietto questo non succede. Lì la correzione ripassa a ogni riga per la
stessa riscrittura, e cento riscritture che conservano ciascuna nove decimi
lasciano meno di un trentamillesimo: $0{,}9$ moltiplicato per sé stesso cento
volte fa $0{,}000027$. Sul taccuino, invece, la riga vecchia non si riscrive:
le si scrive accanto. Se $b = a + c$ e $a$ cambia di un centesimo, anche $b$
cambia di un centesimo esatto; così [la correzione che risale lungo il taccuino
attraversa cento aggiunte e arriva com'era partita]{.pt-matita}. L'unica
moltiplicazione che incontra è la prima manopola, e finché la manopola resta
tutta aperta moltiplica per uno.

Nella prima versione, del 1997, le manopole erano soltanto due: quella che
annota e quella che mostra. La manopola che dimentica sembrava superflua
(perché mai insegnare a una memoria a cancellarsi?) e fu aggiunta solo tre
anni dopo, quando ci si accorse che su un testo che non finisce mai il taccuino
si riempie di segni sempre più calcati, uno sopra l'altro, finché a leggerlo è
tutto nero e una riga non si distingue più dall'altra.

Della stessa idea esiste anche una versione più snella, proposta nel 2014 da
Kyunghyun Cho e colleghi e chiamata **GRU** (*Gated Recurrent Unit*, «unità
ricorrente a cancelli»). Le manopole sono due invece di tre, e il taccuino e il
foglietto dei riassunti diventano un foglio solo. Una sola manopola decide
insieme quanto tenere del vecchio e quanto scrivere del nuovo, perché il foglio
è uno solo: lo spazio che lasci al vecchio lo togli al nuovo. L'altra manopola
decide quanta parte del vecchio guardare mentre prepari l'appunto. Con meno
pezzi la rete ha meno numeri da imparare, e spesso ottiene risultati
altrettanto buoni. In pratica le due sigle, LSTM e GRU, compaiono quasi sempre
in coppia.

`````

`````{tab} Superiore

La LSTM affianca allo stato nascosto $\mathbf{h}_t$ uno stato di cella
$\mathbf{c}_t$, che svolge la funzione di memoria a lungo termine. I cancelli
sono vettori in $[0,1]$ prodotti da una sigmoide $\sigma$. Nella formulazione
del 1997 erano due, *input* $\mathbf{i}_t$ e *output* $\mathbf{o}_t$, e la
memoria si aggiornava per pura addizione, senza poter mai essere svuotata:
$\mathbf{c}_t = \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$,
dove $\tilde{\mathbf{c}}_t$ è la memoria candidata. La forma canonica adottata
oggi è la versione con il *forget gate* $\mathbf{f}_t$
{cite}`gers2000learning`:

$$
\mathbf{f}_t = \sigma(\mathbf{W}_f(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_f), \quad
\mathbf{i}_t = \sigma(\mathbf{W}_i(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_i), \quad
\mathbf{o}_t = \sigma(\mathbf{W}_o(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_o).
$$

Qui $\oplus$ indica la concatenazione: $\mathbf{h}_{t-1} \oplus \mathbf{x}_t$
mette in fila le componenti dei due vettori, e se $\mathbf{x}_t$ ha dimensione
$d_x$, ogni matrice $\mathbf{W}$ ha dimensioni $d \times (d + d_x)$.
[L'aggiornamento della memoria è quasi additivo, e questo mantiene vivo il
gradiente]{.pt-matita}:

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t,
\qquad
\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t),
$$

dove $\tilde{\mathbf{c}}_t =
\tanh(\mathbf{W}_c(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_c)$ è la
memoria candidata e $\odot$ è il prodotto elemento per elemento. Per vedere
perché l'aggiornamento quasi additivo mantenga vivo il gradiente, si considera
la derivata dello stato di cella rispetto al passo precedente. Trascurando la
dipendenza da $\mathbf{h}_{t-1}$ dei cancelli e della candidata, si ottiene
$\partial \mathbf{c}_t / \partial \mathbf{c}_{t-1} =
\mathrm{diag}(\mathbf{f}_t)$: una matrice diagonale che la rete porta vicino a
$1$ quando deve ricordare. Nella rete semplice, al suo posto, compare il
fattore $\mathrm{diag}(1 - \mathbf{h}_s \odot \mathbf{h}_s)\,\mathbf{W}_{hh}$,
in cui la matrice è la stessa a ogni passo e nessun cancello tiene la
diagonale vicina a $1$.

Nel 1997 quel fattore era l'identità per costruzione: è il *constant error
carousel* di Hochreiter e Schmidhuber. Per la stessa ragione conviene
inizializzare a $1$ il bias di $\mathbf{f}_t$: con il bias nullo e i pesi
piccoli di partenza il cancello varrebbe circa $0{,}5$ e
dimezzerebbe il gradiente a ogni passo. Jozefowicz e colleghi raccomandano
questa inizializzazione, osservando che pochi la adottavano
{cite}`jozefowicz2015empirical`, e `nn.LSTM` di PyTorch non la applica per
impostazione predefinita (i suoi bias per cancello sono due, `bias_ih` e
`bias_hh`, e ciò che conta è la loro somma).

La **GRU** (*Gated Recurrent Unit*, {cite}`cho2014learning`) fonde stato
nascosto e stato di cella in un solo vettore e usa due cancelli, *update*
$\mathbf{z}_t$ e *reset* $\mathbf{r}_t$:

$$
\mathbf{z}_t = \sigma(\mathbf{W}_z(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_z), \quad
\mathbf{r}_t = \sigma(\mathbf{W}_r(\mathbf{h}_{t-1}\oplus\mathbf{x}_t)+\mathbf{b}_r),
$$

$$
\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_h((\mathbf{r}_t \odot \mathbf{h}_{t-1})\oplus\mathbf{x}_t)+\mathbf{b}_h), \qquad
\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1-\mathbf{z}_t) \odot \tilde{\mathbf{h}}_t .
$$

Il cancello *update* svolge insieme le funzioni dei cancelli *forget* e *input*
della LSTM, con somma vincolata a uno; il cancello *reset* decide quanta parte
dello stato passato entra nella candidata. Questa è la forma di Cho e colleghi,
in cui il *reset* agisce su $\mathbf{h}_{t-1}$ prima del prodotto con la
matrice.

L'implementazione `nn.GRU` di PyTorch applica invece il *reset* dopo la
moltiplicazione lineare. Se $\mathbf{U}_h$ è il blocco di $\mathbf{W}_h$ che
moltiplica lo stato e $\mathbf{V}_h$ quello che moltiplica l'ingresso, PyTorch
calcola $\tilde{\mathbf{h}}_t = \tanh\big(\mathbf{V}_h\mathbf{x}_t +
\mathbf{b}_h + \mathbf{r}_t \odot (\mathbf{U}_h\mathbf{h}_{t-1} +
\mathbf{b}'_h)\big)$, con un secondo bias $\mathbf{b}'_h$ dentro il prodotto.
Le due varianti hanno le stesse matrici ma calcolano funzioni diverse: chi
confronta la formula con il codice, o carica in un'implementazione i pesi
addestrati con l'altra, ottiene stati diversi.

Con $d$ unità nascoste e ingressi di dimensione $d_x$, ogni blocco di pesi
contiene $d(d + d_x)$ parametri, più i bias, che in PyTorch sono due vettori di
dimensione $d$. La rete semplice ha un blocco, la GRU tre e la LSTM quattro: a
parità di dimensione, quindi, la GRU ha tre quarti dei parametri della LSTM. Il
costo per passo cresce nello stesso rapporto, $O(d(d + d_x))$ per blocco. La
retropropagazione su $n$ passi, infine, deve conservare in memoria $O(n\,d)$
attivazioni, ed è questa la ragione del troncamento a blocchi.

I confronti sistematici non indicano un'architettura nettamente migliore:
quale delle due prevalga dipende dal compito e dall'inizializzazione del
*forget gate* {cite}`jozefowicz2015empirical`, e accoppiare i cancelli
*forget* e *input* come fa la GRU non peggiora la LSTM in modo significativo
{cite}`greff2017lstm`.

`````

## In pratica, con PyTorch

In PyTorch la cella, i cancelli e lo stato nascosto si traducono in poche
righe di codice. Come esempio riprendiamo il compito affrontato nella
{doc}`sezione sulla classificazione <classificazione-testo>`: leggere una
recensione e decidere se è entusiasta o stroncatoria.

I tre strati del programma corrispondono uno a uno alle parti della rete.
`nn.Embedding` è la tabella che trasforma ogni parola nel suo embedding.
`nn.LSTM` è lo strato ricorrente: applica a tutta la frase la cella con i suoi
cancelli, un passo dopo l'altro, e restituisce lo stato di ogni passo (in
PyTorch la cella che esegue un passo solo è `nn.LSTMCell`). `nn.Linear`, infine,
trasforma l'ultimo stato nei due punteggi del verdetto, uno per classe. È la
regressione logistica della sezione sulla classificazione, applicata al
riassunto della frase invece che al sacchetto di parole.

Gli strati ricorrenti di PyTorch, `nn.RNN`, `nn.LSTM` e `nn.GRU`, hanno la
stessa interfaccia, quindi per passare dall'uno all'altro basta cambiare il
nome della classe. L'unica differenza è lo stato finale, che per la LSTM è una
coppia, $(\mathbf{h}, \mathbf{c})$.

```python
import torch
from torch import nn

class ClassificatoreSentiment(nn.Module):
    def __init__(self, vocab=10000, dim=64, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)  # parola -> vettore
        self.rnn = nn.LSTM(dim, hidden, batch_first=True)  # prova nn.RNN o nn.GRU
        self.out = nn.Linear(hidden, 2)            # 2 classi: negativo/positivo

    def forward(self, x):          # x: (batch, lunghezza), indici di parole
        e = self.embedding(x)      # (batch, lunghezza, dim)
        h, _ = self.rnn(e)         # stato nascosto a ogni passo
        return self.out(h[:, -1])  # ultimo passo -> logit per CrossEntropyLoss
```

Il classificatore contiene però una semplificazione che in un programma reale
produce errori: `h[:, -1]` prende lo stato all'ultima posizione della sequenza.
In un mini-batch le frasi hanno lunghezze diverse, e per disporle in una sola
tabella le si allunga tutte fino alla stessa misura aggiungendo dei riempitivi
(il *padding*). Per una frase allungata in questo modo [l'ultima posizione
letta è l'ultimo riempitivo, e non l'ultima parola]{.pt-matita}, e lo stato
estratto dipende da quanti riempitivi si sono aggiunti.

Il rimedio consiste nel comunicare alla rete la lunghezza effettiva di
ciascuna frase. In PyTorch lo si fa impacchettando il mini-batch con
`pack_padded_sequence`, a cui si passano le lunghezze delle sequenze (con
`enforce_sorted=False` se non sono ordinate dalla più lunga alla più corta). La
rete restituisce allora, come secondo valore, lo stato finale `h_n` (per la
LSTM la coppia `h_n, c_n`), che per ciascuna frase si ferma all'ultima parola
reale. Lo stato si legge come `h_n[-1]`: il primo indice di `h_n` scorre
sugli strati della rete, anche con `batch_first=True`, e `-1` seleziona
l'ultimo. Se la rete è bidirezionale, il primo indice scorre sugli strati e
sulle direzioni, e `h_n[-1]` contiene soltanto la lettura all'indietro.

Se invece si prendesse `h[:, -1]` dopo aver spacchettato l'uscita con
`pad_packed_sequence`, si otterrebbe un vettore di zeri per ogni frase più
corta della più lunga del mini-batch. Senza impacchettare, lo stato corretto
si ricava frase per frase nella posizione dell'ultima parola effettiva, cioè
nella posizione pari alla lunghezza della frase meno uno.

Il ciclo di addestramento è quello della {doc}`sezione sul training loop
</PyTorch/addestramento>`. Ciò che cambia, passando da `nn.LSTM` a `nn.RNN` o a
`nn.GRU`, è il numero dei pesi, che con le dimensioni del classificatore si
conta così:

```python
from torch import nn

for Strato in (nn.RNN, nn.GRU, nn.LSTM):
    rete = Strato(input_size=64, hidden_size=128)  # misure del classificatore
    print(f"{Strato.__name__:5} {sum(p.numel() for p in rete.parameters()):6}")
```

```text
RNN    24832
GRU    74496
LSTM   99328
```

I conteggi riflettono la struttura delle celle: una RNN semplice ha un blocco
di pesi, una GRU tre e una LSTM quattro, tutti della stessa forma, e quindi la
GRU ha esattamente tre quarti dei pesi della LSTM. Sulle sequenze lunghe LSTM e
GRU si addestrano in genere meglio della RNN semplice, perché i cancelli
mantengono una via diretta lungo la quale il gradiente si propaga anche da
passi lontani. Lo mostra il confronto sistematico di Chung e colleghi su musica
polifonica e segnale vocale {cite}`chung2014empirical`; nello stesso confronto,
invece, fra LSTM e GRU nessuna delle due prevale con chiarezza.

## Il collo di bottiglia sequenziale

Per qualche anno, grosso modo fra il 2013 e il 2017, LSTM e GRU sono state
l'architettura di riferimento per la traduzione automatica, il riconoscimento
vocale e la generazione di testo. Oltre alla difficoltà di apprendere le
dipendenze a lungo termine, però, restava un limite di calcolo: [lo stato al
passo $t$ dipende da quello al passo $t-1$, e per questo i passi di una
sequenza non si possono eseguire in parallelo]{.pt-matita}.

`````{tab} Elementare

Una RNN legge in ordine, come una persona: per calcolare il passo 100 deve
prima aver calcolato il 99, che a sua volta dipende dal 98, e così via. Non può
«saltare avanti», e su una frase lunga questo vuol dire eseguire cento passi in
fila, uno dopo l'altro.

Questo è un problema, perché le macchine su cui girano queste reti sono
costruite apposta per il contrario. Una scheda grafica (la stessa che nel
computer di casa disegna i videogiochi, e che si chiama GPU) è fatta per
eseguire *migliaia di calcoli semplici tutti insieme*, più che un calcolo
difficile. Darle da eseguire una rete ricorrente è come lavorare a una catena di
montaggio con una postazione sola: per quanti operai tu abbia, devono aspettare
il proprio turno, e la fila non si accorcia.

La fila lunga ha anche un secondo svantaggio. Per legare ciò che c'è alla riga
cento con ciò che c'era alla riga uno, la correzione deve risalire tutte le
righe di mezzo, una per una. Le manopole tengono la strada aperta molto meglio
di un foglio riscritto da capo, ma i passaggi da attraversare sono comunque
cento, e imparare un legame così lontano rimane difficile.

La catena si potrebbe spezzare solo se ogni postazione facesse un gesto
semplicissimo e sempre dello stesso tipo (moltiplicare e aggiungere), senza
guardare il foglietto per decidere come farlo. In quel caso due postazioni di
fila si potrebbero riassumere in una sola, che esegue i due gesti in uno; e
quattro operai, lavorando insieme, ridurrebbero otto postazioni a quattro, poi
a due, poi a una, in tre turni invece di otto. Con manopole che dipendono dal
foglietto, però, questo non è possibile. Molti anni dopo, i {doc}`modelli a
spazio di stati </StateSpaceModel/overview>` riprenderanno proprio la strada
dei gesti semplici.

`````

`````{tab} Superiore

La ricorrenza $\mathbf{h}_t = f(\mathbf{h}_{t-1}, \mathbf{x}_t)$ è
intrinsecamente sequenziale: su una sequenza di lunghezza $n$ il calcolo
richiede $O(n)$ passi, che non si possono parallelizzare lungo l'asse
temporale. Questa dipendenza impedisce di sfruttare a pieno le GPU, progettate
per eseguire in parallelo grandi moltiplicazioni fra matrici. Inoltre il
segnale fra due token distanti deve attraversare $O(n)$ celle, e questo rende
ancora difficile l'apprendimento di dipendenze molto lunghe, benché i cancelli
attenuino il problema. Con uno stato di dimensione $d$, la ricorrenza richiede
$O(n\,d^2)$ operazioni in $O(n)$ passi sequenziali. L'autoattenzione richiede
invece $O(n^2 d)$ operazioni, ma in $O(1)$ passi sequenziali e con un cammino
di lunghezza $O(1)$ fra due posizioni qualsiasi, e costa meno della ricorrenza
finché $n$ resta minore di $d$ {cite}`vaswani2017attention`.

La sequenzialità, d'altra parte, è un vincolo delle ricorrenze non lineari. Si
consideri un aggiornamento lineare in $\mathbf{h}_{t-1}$,
$\mathbf{h}_t = \mathbf{A}_t\mathbf{h}_{t-1} + \mathbf{b}_t$, in cui
$\mathbf{A}_t$ e $\mathbf{b}_t$ dipendono solo dall'ingresso. Due passi
consecutivi si fondono allora in un passo della stessa forma,
$(\mathbf{A}_2\mathbf{A}_1,\
\mathbf{A}_2\mathbf{b}_1 + \mathbf{b}_2)$; la fusione è associativa, e
quindi la ricorrenza si calcola con una scansione parallela (*parallel
scan*) in $O(\log n)$ passi. Perché il procedimento convenga, $\mathbf{A}_t$ si
sceglie diagonale: con una matrice piena ogni fusione richiederebbe $O(d^3)$
operazioni. È la strada seguita dai {doc}`modelli a spazio di stati
</StateSpaceModel/mamba>`.

`````

## Dalle ricorrenze all'attenzione

Le celle ricorrenti (RNN, LSTM, GRU) sono gli elementi su cui si costruisce il
passo successivo: collegare due RNN, una che legge e una che scrive, e far loro
tradurre una frase intera. È l'argomento della sezione
sulla {doc}`traduzione con le reti <seq2seq-traduzione>`. In quel contesto,
per superare i limiti di questa architettura, nascerà il meccanismo di
attenzione, che permetterà a ogni parola in uscita di esaminare tutte le parole
in ingresso e di valutare quali siano rilevanti.

Nel 2017 la stessa idea porterà a un passo ulteriore: eliminare del tutto la
ricorrenza e conservare soltanto l'attenzione {cite}`vaswani2017attention`. È
questo il passaggio che ha reso possibili i grandi modelli linguistici di oggi.

Le RNN, le LSTM e le GRU restano però in uso quando i dati arrivano un
elemento alla volta e non finiscono mai (il segnale di un sensore, l'audio di
un microfono sempre acceso), e quando memoria ed energia sono scarse. La
ragione è la stessa ricorrenza che le rende lente da addestrare: [lo stato ha
dimensione fissa, quindi elaborare un elemento in più richiede sempre lo
stesso calcolo, qualunque sia la lunghezza del contesto già letto]{.pt-matita}.
Con l'attenzione, invece, ogni elemento nuovo si confronta con tutti quelli
che lo precedono, e il costo cresce con la lunghezza della sequenza.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il testo è una sequenza: l'ordine fa parte del significato, e per capirlo
  serve ricordare ciò che si è già letto.
- Una rete ricorrente legge una parola alla volta e, a ogni parola, riscrive un
  foglietto che riassume tutto ciò che ha letto fino a quel punto. A
  riscriverlo è sempre la stessa mano, e per questo la rete resta piccola anche
  su testi lunghissimi.
- Ogni riscrittura, però, attenua un poco ciò che c'era prima, e dopo cento
  righe di pagina uno non resta quasi niente. Una mano più abile potrebbe
  conservarlo, ma insegnarglielo è difficile: mentre risale le righe
  all'indietro, la correzione si accorcia a ogni passaggio, finché in cima non
  sposta più niente. È così che si perdono le dipendenze lontane. Il caso
  opposto, la correzione che cresce fino a diventare uno strattone, si cura
  accorciandola a una misura fissa.
- La correzione, poi, si fa a blocchi di righe e si ferma al confine di ogni
  blocco: un legame più lungo di un blocco non si impara, qualunque foglio si
  usi.
- La LSTM affianca al foglietto un taccuino protetto, che a ogni passo non
  viene riscritto da capo ma soltanto ritoccato. Tre manopole decidono quanto
  del taccuino dimenticare, quanta parte dell'appunto annotarci e quanto
  mostrarne sul foglietto, e si girano poco per volta, come il rubinetto
  dell'acqua: così un'informazione può restare intatta finché serve. La
  manopola che *dimentica* è arrivata tre anni dopo le altre due, ed è la più
  importante quando il testo non finisce mai. La GRU è una versione più snella
  della stessa idea, con due manopole invece di tre e un foglio solo invece di
  due.
- Il limite che resta riguarda il tempo: una rete ricorrente legge in fila, e
  per eseguire il passo cento deve aver eseguito il novantanove. È una catena
  di montaggio con una postazione sola, e finché ogni gesto guarda il foglietto
  per decidere come riscriverlo nessun computer la può far andare più veloce.
  La fila lunga ha anche un secondo svantaggio: per legare la riga cento con la
  riga uno, la correzione deve risalire tutte le righe di mezzo. È questo il
  collo di bottiglia che i Transformer elimineranno, e che i modelli a spazio
  di stati aggireranno rendendo semplicissimo il gesto di ogni postazione.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il testo è una sequenza: l'ordine fa parte del significato, e per elaborarlo
  serve una memoria del contesto.
- Una RNN applica la stessa cella, con gli stessi pesi, a ogni passo, e fa
  scorrere nel tempo lo stato nascosto $\mathbf{h}_t$.
- Le difficoltà di una RNN con le dipendenze a lungo termine hanno due cause
  distinte. La prima è il gradiente che svanisce, un limite matematico tipico
  delle reti semplici, che la LSTM attenua (l'esplosione, invece, si cura con
  il clipping). La seconda è il BPTT troncato, un vincolo di progetto comune a
  ogni rete ricorrente, LSTM compresa: poiché lo stato viene staccato al
  confine del blocco (`h.detach()`), il gradiente non lo attraversa, e la rete
  non può imparare un legame più lungo del blocco.
- LSTM e GRU introducono i cancelli, che decidono che cosa ricordare e che
  cosa dimenticare e in questo modo proteggono la memoria. L'architettura del
  1997 {cite}`hochreiter1997long` ne aveva due; il *forget gate* è del 2000
  {cite}`gers2000learning`.
- Il limite che resta è la sequenzialità delle ricorrenze non lineari, che si
  prestano poco al calcolo parallelo: i Transformer la superano con
  l'attenzione, i modelli a spazio di stati con una ricorrenza lineare.
```
`````
