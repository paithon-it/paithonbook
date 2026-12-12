---
titolo_ricerca: "Mamba-2 e Mamba-3: la dualità SSM e attenzione"
descrizione: "Come Mamba-2 mostra che uno state space model equivale a una forma
  di attenzione, perché conviene sui tensor core e che cosa cambia con Mamba-3."
---
# La dualità: Mamba-2 e Mamba-3

Il Mamba originale, che per distinguerlo dai successori si chiama anche
**Mamba-1**, calcola la sua ricorrenza con uno scan, e lo scan ha un limite
legato all'hardware. Sulla GPU i prodotti fra matrici sono eseguiti dai
*tensor core*, le unità dedicate descritte nella {doc}`sezione sul GEMM
</GPU/gemm-e-tensor-core>`. Una A100 esegue con i tensor core 312 mila
miliardi di operazioni al secondo in mezza precisione, mentre le sue unità
generiche ne eseguono 19,5 mila miliardi in `float32`. Le operazioni elemento
per elemento e le somme spettano invece alle unità generiche, e lo scan di
Mamba-1 è fatto di operazioni di questo tipo: per questo i tensor core restano
inutilizzati.

Mamba-2, di Tri Dao e Albert Gu {cite}`dao2024mamba2`, affronta il problema con
due risultati, uno teorico e uno pratico. Il risultato teorico riguarda una
classe precisa di SSM, quelli in cui la transizione è uno scalare per
l'identità: per questi modelli la ricorrenza e un'attenzione lineare mascherata
(la formula dei Transformer senza la softmax) calcolano la stessa funzione. Su
questa classe le due famiglie, gli SSM e l'attenzione, si incontrano; fuori da
essa restano distinte, anche se affini. Il risultato pratico discende dal
primo: è un algoritmo fatto quasi interamente di prodotti fra matrici, che
riporta il calcolo sui tensor core.

## State Space Duality: dove un SSM è un'attenzione

L’**attenzione lineare mascherata**, quella che calcola la stessa funzione di
un SSM con transizione scalare, è un'attenzione senza softmax a cui è vietato
guardare avanti: confronta ogni parola soltanto con quelle che la precedono, e
pesa ogni confronto con il decadimento accumulato fra le due posizioni. Gli
autori chiamano questa equivalenza **State Space Duality** (SSD), cioè dualità
fra spazio degli stati e attenzione.

Il titolo del loro articolo, *Transformers are SSMs*, è programmatico, e
afferma più di quanto dimostri il teorema che contiene. Rovescia inoltre il
titolo di *Transformers are RNNs* {cite}`katharopoulos2020transformers`, il
lavoro incontrato nel capitolo sull'attenzione lineare. Lì avevamo tolto
all'attenzione la parte più costosa, la softmax, e ciò che restava era una
rete ricorrente con uno stato di dimensione fissa. Qui il percorso è inverso: si
parte da un sistema dinamico osservato a intervalli e si arriva a un'attenzione
lineare.

`````{tab} Elementare

Abbiamo già incontrato una dualità: la stessa funzione si può calcolare «passo
dopo passo» (in forma ricorrente) oppure «tutta insieme» (come convoluzione o
come attenzione). La dualità di Mamba-2 riguarda invece due oggetti che finora
avevamo trattato come parenti lontani.

In due valli vicine si parlano due dialetti che tutti considerano diversi. In
una valle si parla di «uno stato che evolve nel tempo»: è la lingua degli State
Space Model, che viene dalla teoria del controllo, e le sue parole sono la
vasca, il rubinetto, gli scarichi e l'ago. Nell'altra si parla di «una tabella
che confronta ogni parola con ogni altra»: è la lingua dell'attenzione, che
viene dalla traduzione automatica, e le sue parole sono chiavi, valori e query.
Mamba-2 mette i due vocabolari uno accanto all'altro, e per ogni parola
dell'uno trova la parola corrispondente dell'altro:

| nella vasca | nell'attenzione |
|---|---|
| come il rubinetto spartisce l'acqua fra le vasche | la chiave, l'etichetta sotto cui la parola si archivia |
| l'acqua che entra, cioè il numero che la parola porta | il valore, l'informazione archiviata |
| come l'ago legge le vasche | la query, la domanda con cui la si va a ripescare |
| lo scarico, che fa calare ciò che c'è | quanto una parola vecchia conta ancora adesso |

Le due colonne, però, corrispondono solo a una condizione, ed è la rinuncia che
Mamba-2 accetta. Si sceglie la versione più semplice della vasca: tutti gli
scarichi sono aperti allo stesso modo, e le vasche si svuotano alla stessa
velocità invece che ciascuna alla propria. Se ogni vasca avesse la sua
velocità, una tabella dei confronti esisterebbe ancora, ma non avrebbe più la
forma di quella dell'attenzione, dove il confronto fra due parole è
moltiplicato per un solo fattore di sbiadimento. La lingua dell'attenzione,
quindi, non saprebbe descriverla con una tabella sola. Con tutti gli scarichi
uguali, invece, i due dialetti dicono la stessa cosa con parole diverse.

Una volta tradotta la frase da un dialetto all'altro, lo stesso calcolo si può
fare in due modi: passo dopo passo, aggiornando la memoria una parola alla
volta, oppure tutto insieme, riempiendo la grande tabella dei confronti. La
tabella, però, non si riempie tutta. La metà che confronterebbe una parola con
quelle che la seguono resta a zero, perché nessuno può leggere il futuro. Ogni
confronto che resta viene poi moltiplicato per la parte del ricordo che è
sopravvissuta nel tratto fra le due parole, e così le parole lontane pesano
meno di quelle vicine. Dei due modi, il secondo è quello in cui le GPU rendono
di più.

`````

`````{tab} Superiore

Riprendiamo la convenzione del capitolo sull'attenzione lineare: lo stato
$\mathbf{S}_t$ è una memoria chiave→valore, che si aggiorna con un prodotto
esterno e si legge con la query. Nella {doc}`sezione sulla scrittura in memoria
</AttenzioneLineare/scrivere-nella-memoria>` dell'attenzione lineare avevamo
elencato lo «zoo» delle ricorrenze, e nella riga di Mamba-2 compariva il
decadimento scalare

$$
\mathbf{S}_t = \alpha_t\, \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t\, \mathbf{q}_t,
$$

con transizione $\alpha_t \mathbf{I}$ (uno scalare per l'identità). Poiché la
moltiplicazione per uno scalare è commutativa, qui non conta da quale lato la
transizione moltiplica lo stato. La SSD mostra che questa è *precisamente* la
forma a cui si riduce un SSM quando si impone $\mathbf{A} = a\mathbf{I}$, con
$a$ scalare fisso (uno per testa). A rendere la transizione variabile nel tempo
è la discretizzazione: la transizione discreta diventa
$\bar{\mathbf{A}}_t = a_t \mathbf{I}$ con $a_t = e^{\Delta_t a}$, che dipende
dai dati attraverso $\Delta_t$. Basta allora identificare i ruoli. Per una
testa di dimensione $P$, lo stato dell'SSM è la matrice
$\mathbf{S}_t \in \mathbb{R}^{P\times N}$; la matrice d'ingresso
$\mathbf{B}_t\in\mathbb{R}^{N}$ svolge il ruolo della chiave $\mathbf{k}_t$,
l'ingresso $\mathbf{x}_t\in\mathbb{R}^{P}$ quello del valore $\mathbf{v}_t$, la
matrice d'uscita $\mathbf{C}_t\in\mathbb{R}^{N}$ quello della query
$\mathbf{q}_t$, e lo scalare $a_t$ è il gate $\alpha_t$. La ricorrenza
dell'SSM,

$$
\mathbf{S}_t = a_t\, \mathbf{S}_{t-1} + \mathbf{x}_t\, \mathbf{B}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t\, \mathbf{C}_t,
$$

è la stessa riga della tabella. Si noti la notazione: qui $\mathbf{B}_t$ è già
la matrice discretizzata, quella che altrove scriviamo $\bar{\mathbf{B}}_t$, e
il passo $\Delta_t$ è compreso nella matrice invece di comparire come fattore
davanti a essa. È la convenzione dell'articolo sulla SSD, che dichiara nel
Remark 1 di aver dato ai parametri discreti le lettere di quelli continui per
alleggerire la notazione. Nel paragrafo «Mamba-3», dove ricomparirà
$\bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$, torneremo alle lettere usate
finora.

Se si srotola la ricorrenza a partire dallo stato iniziale nullo, l'uscita al
passo $i$ è

$$
\mathbf{y}_i = \sum_{j=1}^{i} \Big(\underbrace{\textstyle\prod_{k=j+1}^{i} a_k}_{\text{decadimento}}\Big)\,
      \big(\mathbf{C}_i^\top \mathbf{B}_j\big)\, \mathbf{x}_j ,
$$

dove il fattore $\prod_{k} a_k$ è la parte di ciò che era stato scritto al passo
$j$ che sopravvive fino al passo $i$. Raccogliamo ora tutti i passi in una sola
matrice: impilando le query $\mathbf{C}_i$, le chiavi $\mathbf{B}_j$ e i valori
$\mathbf{x}_j$ nelle righe di $\mathbf{C}$, $\mathbf{B}$, $\mathbf{X}$, l'intera
sequenza di uscite si scrive

$$
\mathbf{Y} = \big(\mathbf{M} \odot \mathbf{C} \mathbf{B}^\top\big)\, \mathbf{X}, \qquad
M_{ij} = \begin{cases} \prod_{k=j+1}^{i} a_k & i \ge j \\ 0 & i < j \end{cases}
$$

dove $\mathbf{C} \mathbf{B}^\top$ è la matrice $L\times L$ (lunghezza per
lunghezza) di tutte le affinità tra query e chiave, la stessa
$\mathbf{Q}\mathbf{K}^\top$ dell'attenzione; $\odot$ è il prodotto elemento per
elemento; $\mathbf{M}$ è una maschera causale con decadimento, che azzera il
futuro (il triangolo superiore) e pesa il passato con i prodotti degli scalari
$a_t$. L'articolo di Mamba-2 chiama $\mathbf{L}$ questa maschera. Qui la
chiamiamo $\mathbf{M}$, perché in questo capitolo $L$ è la lunghezza della
sequenza (il numero di posizioni, come nell'attenzione), e i due oggetti
comparirebbero nella stessa formula.

In altri termini, questa è un'attenzione lineare mascherata. Dell'attenzione
dei Transformer,
$\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$
{cite}`vaswani2017attention`, conserva i punteggi $\mathbf{Q}\mathbf{K}^\top$
(qui $\mathbf{C}\mathbf{B}^\top$) e toglie la softmax. La maschera $\mathbf{M}$
non prende il posto della softmax: moltiplica i punteggi elemento per elemento
e, oltre a escludere il futuro, pesa il passato con il decadimento. La softmax,
invece, non ha un equivalente fra gli SSM, perché
$\exp(\mathbf{q}^\top\mathbf{k})$ richiede una mappa di feature di dimensione
infinita, cioè uno stato infinito, che in pratica è la cache che cresce con la
sequenza.

La matrice $\mathbf{M}$ ha una struttura particolare, detta
**1-semiseparabile**: ogni sua sottomatrice interamente contenuta nel triangolo
inferiore ha rango al più uno, perché ogni elemento si fattorizza nei prodotti
cumulati degli $a_t$. È questa struttura a collegare le due viste. L'articolo
dimostra il risultato in forma più generale: *qualunque* SSM con stato di
dimensione $N$, anche con $\bar{\mathbf{A}}_t$ diagonale o piena, calcola
$\mathbf{Y} = \mathbf{T}\mathbf{X}$ con $T_{ij} = \mathbf{C}_i^\top
\bar{\mathbf{A}}_i \cdots \bar{\mathbf{A}}_{j+1}\mathbf{B}_j$ per $i \ge j$, e
$\mathbf{T}$ è $N$-semiseparabile (ogni sottomatrice del triangolo inferiore ha
rango al più $N$).

La transizione scalare è il caso in cui $\mathbf{T}$ si scompone nel prodotto
elemento per elemento di una maschera $1$-semiseparabile per
$\mathbf{C}\mathbf{B}^\top$, cioè in un'attenzione lineare mascherata che si
calcola con prodotti di matrici. I sistemi a spazio di stati con transizione
scalare *sono* perciò le attenzioni lineari con maschera 1-semiseparabile. Il
viceversa non vale in generale: con una maschera semiseparabile di rango più
alto l'attenzione strutturata è strettamente più espressiva, e non si descrive
più con un SSM standard (Remark 7 dell'articolo). Con un decadimento che varia
per canale e per dimensione dello stato, come in Mamba-1, la matrice resta
semiseparabile, ma quella fattorizzazione si perde, e con essa la possibilità
di usare i tensor core. Le due famiglie, dunque, si intersecano, secondo
l'immagine usata dallo stesso articolo: sono due insiemi che si sovrappongono
sui modelli duali, cioè sulla classe scalare, e fuori da essa restano distinti.

`````

Nella {doc}`sezione sulla scrittura in memoria
</AttenzioneLineare/scrivere-nella-memoria>` dell'attenzione lineare avevamo
raccolto in uno «zoo» architetture con la stessa struttura, cioè una memoria di
dimensione fissa, addestrata in parallelo e usata passo dopo passo. Le
architetture differivano per un solo aspetto: il modo in cui il passato
sbiadisce quando arriva il presente. Alcune non dimenticavano niente; altre
sbiadivano tutta la memoria della stessa quantità; altre ancora ne sbiadivano
ogni colonna al suo ritmo; le ultime cancellavano in modo mirato la vecchia voce
che stava per essere riscritta.

Mamba-2 stava sul secondo gradino, quello della transizione
$\alpha_t\mathbf{I}$, cioè del decadimento scalare ricalcolato a ogni parola.
Chi parte dai sistemi dinamici invece che dall'attenzione arriva, con la
transizione scalare, sullo stesso gradino. Qui la stessa funzione ha due forme.
La prima è ricorrente, con un costo proporzionale alla lunghezza del testo (la
vista «SSM»). La seconda è una tabella, la griglia $L \times L$ dei confronti
fra tutte le coppie di parole, mascherata in modo che ogni parola guardi
soltanto all'indietro (la vista «attenzione»). [Su quel gradino il legame fra
le due famiglie non è un'analogia ma un'uguaglianza]{.pt-matita}; sugli altri
gradini le due famiglie sono soltanto affini.

## Perché conviene: i tensor core

La dualità sarebbe soltanto un'eleganza teorica se non desse un vantaggio in
velocità. Il vantaggio c'è, e nasce da una rinuncia: in Mamba-1 ogni componente
dello stato decadeva con una velocità propria, mentre Mamba-2 impone che
decadano tutte con la stessa. La rinuncia comporta una perdita di
espressività, cioè di distinzioni che il modello è in grado di fare, e i due
articoli lo riconoscono. Gli autori di Mamba-2 giudicano la perdita piccola e la
accettano volentieri, perché in cambio l'algoritmo si scrive quasi interamente
come prodotto di matrici {cite}`dao2024mamba2`. Secondo gli autori di Mamba-3,
invece, a parità di costo in generazione la restrizione si fa sentire
{cite}`lahoti2026mamba3`.

`````{tab} Elementare

In un'officina c'è una macchina potente e specializzata: una pressa che stampa
una lastra intera con un colpo solo, purché il pezzo abbia una certa forma.
Finché lavori a mano, un pezzo alla volta, la pressa resta ferma e il lavoro
procede lentissimo. Se accetti di dare ai pezzi quella forma standard, puoi
usare la pressa, e il lavoro diventa molto più veloce.

Nella GPU la pressa sono i tensor core: sanno fare un'operazione sola,
moltiplicare tabelle di numeri, e la eseguono a una velocità impressionante. Lo
scan di Mamba-1 è fatto di operazioni eseguite una alla volta, e per questo li
lasciava spenti. La rinuncia di Mamba-2 dà ai calcoli la «forma standard» che
la pressa accetta.

Il modello lavora per canali, cioè i numeri con cui è scritta ogni parola, e
ogni canale ha il suo pezzo di memoria, la sua fila di vasche. Invece di
lasciare che ogni canale dimentichi al suo ritmo, Mamba-2 chiede a un intero
gruppo di canali di dimenticare alla stessa velocità. Basta questo perché il
calcolo dell'intero gruppo diventi un prodotto fra tabelle, e la pressa si
accende.

La pressa, però, non riduce il lavoro. Batte tutta la lastra in una volta,
comprese le zone in cui non c'era niente da stampare, e dà anche più colpi di
quanti ne avresti dati tu lavorando a mano. È più veloce lo stesso, perché dà
tutti i colpi insieme e tutti uguali, senza fermarsi a cercare il pezzo
successivo. Cambia la forma del lavoro, e diventa quella che la macchina esegue
meglio.

Poiché ora una memoria più capiente non rallenta il calcolo, Mamba-2 allarga
anche il pezzo di memoria di ogni canale, da una manciata di vasche a diverse
decine o centinaia. Inoltre organizza i canali in gruppi, che chiama teste come
nell'attenzione. Con più vasche la memoria tiene separate più voci: se ne
possono scrivere molte senza che si sovrappongano, e quando le si rilegge si
recupera quella giusta invece di una via di mezzo fra due.

Anche qui, però, come nella forma a blocchi descritta nella
{doc}`sezione sulle architetture
lineari </AttenzioneLineare/architetture-lineari>`, la grande tabella dei
confronti non si costruisce mai per intero: su un testo lungo sarebbe di nuovo
la tabella enorme che l'attenzione lineare voleva evitare. Si lavora invece a
blocchi. Dentro un blocco di poche centinaia di parole la tabella è piccola e
si costruisce tutta insieme, e da un blocco al successivo passa soltanto il
riassunto della memoria. In questo modo il lavoro resta proporzionale alla
lunghezza del testo, e la pressa continua a lavorare.

`````

`````{tab} Superiore

La rinuncia consiste in questo: la matrice di stato $\mathbf{A}$, diagonale,
non ha più $N$ valori distinti per canale ma un solo scalare ripetuto,
$\mathbf{A} = a\mathbf{I}$, da cui segue la transizione discreta
$\bar{\mathbf{A}}_t = a_t \mathbf{I}$.

Il prodotto di matrici è più veloce dello scan per una ragione di hardware. Un
tensor core esegue un piccolo prodotto di matrici a ogni ciclo, e su una GPU
moderna i tensor core forniscono la stragrande maggioranza dei FLOP
disponibili. Un *selective scan* come quello di Mamba-1 è invece una ricorrenza
associativa fatta di moltiplicazioni elemento per elemento e di somme. Si può
parallelizzare in $O(\log L)$ passi, ma viene eseguito sulle unità generiche,
che offrono molti meno FLOP.

Con la transizione $\bar{\mathbf{A}}_t = a_t \mathbf{I}$, l'algoritmo pratico
non costruisce l'intera matrice lunghezza per lunghezza, che occuperebbe
$O(L^2)$ in memoria. Adotta invece una **decomposizione a blocchi** (*chunked
scan*): la sequenza si divide in blocchi di lunghezza $Q$ (la lettera è quella
dell'articolo, e non ha a che fare con le query $\mathbf{Q}$, che sono una
matrice e restano in grassetto). Dentro ciascun blocco si calcola la forma
quadratica, quella dell'attenzione, come prodotto di matrici sui tensor core; da
un blocco al successivo passa soltanto lo stato che riassume il blocco, con un
termine di rango basso, in forma ricorrente. L'algoritmo interpola così fra le
due viste della dualità: quadratico dentro il blocco, lineare fra i blocchi.

In formule, con $L/Q$ blocchi, il calcolo dell'uscita del blocco $c$ si divide
in quattro passi. (i) Il blocco diagonale, $(\mathbf{M}_{cc} \odot
\mathbf{C}_c\mathbf{B}_c^\top)\,\mathbf{X}_c$, cioè la forma dell'attenzione
ristretta al blocco: due prodotti di matrici. (ii) Lo stato che il blocco
scriverebbe partendo da zero, $\mathbf{H}^{0}_c = \sum_{j \in c}
\big(\prod_{k=j+1}^{\text{fine}(c)} a_k\big)\, \mathbf{x}_j \mathbf{B}_j^\top$,
ancora un prodotto di matrici. (iii) La ricorrenza fra i blocchi, $\mathbf{H}_c
= \big(\prod_{k \in c} a_k\big)\, \mathbf{H}_{c-1} + \mathbf{H}^{0}_c$, lunga
soltanto $L/Q$ passi, che fornisce lo stato effettivo alla fine di ogni blocco.
(iv) Il contributo dello stato precedente a ogni posizione $i$ del blocco,
$\big(\prod_{k=\text{inizio}(c)}^{i} a_k\big)\, \mathbf{H}_{c-1}\mathbf{C}_i$,
di nuovo un prodotto di matrici. L'uscita è la somma di (i) e (iv). I blocchi
fuori diagonale di $\mathbf{M} \odot \mathbf{C}\mathbf{B}^\top$ hanno rango al
più $N$, e per questo si riducono agli stati di fine blocco
{cite}`dao2024mamba2`.

Il costo torna così lineare nella lunghezza:
$O\big(L\,Q\,(N+P) + L\,N\,P\big)$, con blocchi di lunghezza $Q$, stato di
dimensione $N$ e dimensione di testa $P$. Nel caso del Teorema 6.1
dell'articolo ($P = N$, blocchi dell'ordine di $N$) il costo diventa
$O(L\,N^2)$. Rispetto alla forma quadratica, che esegue
$O\big(L^2 (N+P)\big)$ operazioni, il guadagno è enorme; rispetto alla
ricorrenza pura, invece, non si risparmia nulla, e con blocchi lunghi le
operazioni anzi aumentano. Il vantaggio non sta nel numero delle operazioni ma
nel loro tipo: sono tutte moltiplicazioni di matrici, cioè lavoro adatto ai
tensor core.

Ne seguono due conseguenze per il progetto del modello. La struttura diventa
multi-head come quella dell'attenzione, con dimensione di testa $P$
tipicamente pari a $64$ o $128$. Lo stato, inoltre, può crescere di un ordine
di grandezza, da $N=16$ in Mamba-1 a $N$ dell'ordine di $64$–$256$ e oltre in
Mamba-2, perché ora una memoria più grande non rallenta il calcolo. Uno stato
più capiente equivale a una memoria associativa più ampia, con meno
*crosstalk* (interferenza fra le voci) e un richiamo più preciso.

`````

Mamba-1 aveva reso l'SSM selettivo, ma per calcolarlo doveva usare lo scan.
Mamba-2 recupera il pieno parallelismo dei prodotti fra matrici accettando una
transizione di stato (il modo in cui lo stato decade) più semplice. Può
permetterselo perché la dualità garantisce che quella forma più semplice è
un'attenzione lineare mascherata, e come tale si calcola con prodotti di
matrici. È il compromesso tipico di questa famiglia di modelli: [si rinuncia a
qualche grado di libertà nella transizione, cioè a qualche modo di decadere, in
cambio di forme parallele che sfruttano le GPU]{.pt-matita}.

## Mamba-3

L'ultimo modello della serie è **Mamba-3**, di Lahoti, Li e colleghi con
Dao e Gu, comparso su arXiv a marzo 2026 e presentato a ICLR 2026
{cite}`lahoti2026mamba3`. L'articolo valuta modelli da 180 milioni a 1,5
miliardi di parametri, addestrati su 100 miliardi di token, e riporta una sola
cifra per ogni configurazione, senza barre d'errore. I vantaggi sulle medie dei
compiti vanno da un decimo di punto a meno di due punti, e con differenze così
piccole i meccanismi contano più delle cifre. Rispetto a Mamba-2 le novità sono
tre, e tutte riguardano *come* lo stato evolve, mentre la struttura generale
resta quella di prima.

La prima novità riguarda la discretizzazione, introdotta nella {doc}`sezione sui
sistemi dinamici </StateSpaceModel/dai-sistemi-dinamici-a-s4>`, cioè il modo in
cui il sistema continuo si trasforma in una ricorrenza.

`````{tab} Elementare

Ricordiamo il problema. Un sistema che evolve nel tempo va «campionato» a
intervalli, e bisogna stimare che cosa succede *tra* un campione e l'altro. Il
punto delicato è quanta parte di ciò che entra durante il tratto finisce nella
memoria.

Torniamo al rubinetto. Più a lungo lo tieni aperto e più lo apri, più acqua
entra: la quantità è l'area della figura che ha per base la durata del tratto e
per altezza l'apertura del rubinetto. Mamba-1 e Mamba-2 usano una sola altezza,
l'apertura nel campione che stanno leggendo, e quindi la figura è un
rettangolo. È il calcolo più semplice: il valore di adesso moltiplicato per la
durata, come se il rubinetto fosse rimasto aperto così per tutto il tratto. Il
calcolo è rapido, ma ha un errore che si accumula a ogni passo.

Mamba-3 rifà lo stesso calcolo con i trapezi, cioè tenendo conto di tutte e due
le aperture, quella di adesso e quella del campione precedente: si traccia un
segmento fra i due valori e si misura l'area che sta sotto il segmento. Il
trapezio non è quello di S4: S4 lo usava per stimare quanta acqua la vasca
perde dallo scarico, mentre Mamba-3 lo usa per stimare quanta ne entra dal
rubinetto. La vasca stessa impone una correzione: l'acqua entrata all'inizio
del tratto ha avuto tutto il tratto per defluire dallo scarico, e quindi di
quella si conta soltanto la parte che è ancora dentro.

C'è poi una scelta che spetta al modello. Quanto contino i due estremi non è
fissato una volta per tutte, a metà e metà: lo decide il modello a ogni passo,
in base a ciò che legge, con un peso che va da zero a uno. Il trapezio della
geometria, che fa la media, è il caso particolare in cui i due estremi pesano
allo stesso modo. La stima è la più precisa quando pesano quasi allo stesso
modo, e lontano da lì torna imprecisa quanto quella con i rettangoli.

Gli autori hanno provato a fissare il peso a metà. La stima a metà e metà
dà già risultati migliori di quella con i rettangoli, e lasciare libero il peso
li migliora ancora un poco. Le differenze sono piccole, e l'articolo non dice
di quanto cambierebbero ripetendo la prova.

La nuova regola ha anche una conseguenza pratica, che dipende dalla sua forma
più che dalla sua precisione. Per funzionare bene, Mamba-1 e Mamba-2 avevano
bisogno di una **piccola convoluzione causale** prima del nucleo selettivo, cioè
di un filtro che mescola fra loro parole vicine. Il calcolo con due estremi
guarda già due campioni vicini, quello di adesso e quello precedente, e quindi
svolge in parte il mescolamento che il filtro forniva. Grazie a questo, e a un
ritocco in più (un numero fisso aggiunto al rubinetto, che scrive nella
memoria, e all'ago, che la rilegge), il filtro diventa opzionale, e il modello
lavora bene anche senza.

`````

`````{tab} Superiore

Mamba e Mamba-2 discretizzano la transizione con lo zero-order hold, che per la
parte di stato è esatto ($\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A})$, come
nella {doc}`sezione sui sistemi dinamici
</StateSpaceModel/dai-sistemi-dinamici-a-s4>`). Il termine d'ingresso, invece,
è semplificato al prim'ordine con la regola di Eulero,
$\bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$, con un errore locale dell'ordine
di $O(\Delta_t^2)$ sul passo. Mamba-3 interviene su questo termine, con
una discretizzazione **esponenziale-trapezoidale**: un'integrazione del
second'ordine che stima il contributo dell'ingresso con una combinazione
convessa dei valori agli estremi dell'intervallo,

$$
\mathbf{h}_t = e^{\Delta_t A_t} \mathbf{h}_{t-1}
    + (1-\lambda_t)\,\Delta_t\, e^{\Delta_t A_t} \mathbf{B}_{t-1}x_{t-1}
    + \lambda_t\,\Delta_t\, \mathbf{B}_t x_t ,
$$

dove il peso $\lambda_t \in [0,1]$ è uno scalare che dipende dai dati, token per
token, come $\Delta_t$. Il simbolo $A_t$ indica lo scalare negativo che
moltiplica l'identità nella transizione al passo $t$. In Mamba-2 questo scalare
era fisso, e la dipendenza dal token passava tutta attraverso $\Delta_t$; in
Mamba-3 anche $A_t$ è prodotto dall'ingresso, per uniformità, e secondo
l'articolo le prestazioni sono simili a quelle della versione fissa.

La regola classica del trapezio, che fa la media dei due estremi, è il caso
$\lambda_t = 1/2$, e la regola di Eulero di Mamba-2 è il caso $\lambda_t = 1$:
sono due casi particolari di una famiglia di regole. Gli autori enunciano alcune
ipotesi di regolarità: ingresso, $A_t$ e $\mathbf{B}_t$ di classe $C^3$ sul
passo, e $\lambda_t$ dentro un intervallo limitato. Sotto queste ipotesi
l'errore locale scende a $O(\Delta_t^3)$, a condizione che $\lambda_t$ resti
vicino a $1/2$ (precisamente, $\lambda_t = 1/2 + O(\Delta_t)$). Se la
condizione non vale, il metodo resta del prim'ordine, con una costante che
cresce come $\lvert 1/2 - \lambda_t \rvert$ e che ai due estremi
$\lambda_t \in \{0, 1\}$ vale quanto quella di Eulero.

Secondo gli stessi autori, però, imporre quella condizione peggiora i
risultati. A 440 milioni di parametri la perplessità, che è tanto migliore
quanto più è bassa, vale 15,72 con il peso appreso, 15,76 con il peso fisso a
$1/2$ e 15,81 con la regola di Eulero (una cifra per riga, senza barre
d'errore). Il second'ordine dà quindi un vantaggio rispetto a Eulero, ma
minore di quello che si ottiene lasciando scegliere il peso al modello.

La trasformazione bilineare di S4 approssima l'esponenziale di $\mathbf{A}$,
mentre qui il trapezio agisce sul termine d'ingresso, che dipende dai dati, e la
transizione resta esponenziale. La transizione resta però esatta solo finché
$A_t$ non dipende dal token: in Mamba-3, dove ne dipende, l'articolo approssima
separatamente i due integrali, e il second'ordine riguarda soltanto il termine
d'ingresso.

Secondo l'articolo, ne segue che la **convoluzione causale corta** (*short
causal convolution*) posta prima dell'SSM, presente come stabilizzatore in
tutti i blocchi Mamba precedenti, diventa opzionale. Insieme a un termine di
bias esplicito su $\mathbf{B}$ e $\mathbf{C}$, infatti, la discretizzazione più
fine recupera l'effetto di mescolamento locale che quel filtro forniva.
Gli autori avvertono che i due oggetti restano distinti: la convoluzione corta
agisce su $x_t$ fuori dalla ricorrenza, mentre la discretizzazione agisce sul
prodotto $\mathbf{B}_t x_t$ dentro la ricorrenza. La discretizzazione e i bias
funzionano insieme, e l'articolo li toglie uno alla volta: con la
discretizzazione nuova ma senza i bias la qualità cala, e senza nessuno dei due
cala ancora di più.

`````

Il peso $\lambda_t$, un numero fra zero e uno, stabilisce quanto contano i due
estremi dell'intervallo. La {numref}`fig-trapezio-e-il-peso` confronta tre pesi
su un solo passo di una curva di prova: la figura non misura Mamba-3, ma la
regola di quadratura che Mamba-3 usa. Spostando il peso dalla metà verso uno
dei due estremi, l'errore cresce quasi allo stesso modo nei due versi, e il
minimo cade quasi a metà. Il peso zero, che guarda soltanto il campione
precedente, sbaglia quanto il peso uno di Mamba-2, a meno di un decimo.

```{figure} ../figures/trapezio-e-il-peso.svg
:name: fig-trapezio-e-il-peso
:alt: "Due grafici affiancati. A sinistra, un passo solo di una curva di prova: una curva che sale, e l'area sotto di lei, tinta, è quello che entra davvero, 0,380. Tre righe orizzontali la attraversano, e ciascuna è l'altezza con cui un peso stima quella stessa area: la riga bassa, in teal, è il peso 0, che guarda solo il campione di prima e dà 0,164; quella di mezzo, in ocra, è il peso un mezzo, il trapezio della geometria, e dà 0,368; quella alta, in terracotta, è il peso 1, cioè il conto di Mamba-2, e dà 0,573. Le due righe estreme stanno una tutta sotto e una tutta sopra la curva; quella di mezzo la taglia, e il pezzo che avanza da una parte compensa quello che manca dall'altra. Un segmento tratteggiato in ocra unisce i due estremi della curva: è il trapezio della geometria, e racchiude la stessa area della riga di mezzo. A destra, lo scarto quadratico medio su 120 punti di partenza al variare del peso fra zero e uno: una conca. Vale 0,146 al peso zero, 0,030 al peso un mezzo e 0,156 al peso uno, e un trattino segna il minimo vero, che cade a 0,48. I due estremi sbagliano quasi uguale, e il fondo della conca sbaglia quasi cinque volte meno di tutti e due."
:width: 100%

La figura usa una curva di prova, costruita apposta, con un passo tenuto largo
perché la differenza sia visibile. A sinistra la quantità che entra in un
passo, e le tre altezze con cui tre pesi diversi la stimano; a destra, per ogni
peso fra zero e uno, lo scarto medio su 120 punti di partenza. La curva di
destra è una conca con il fondo quasi a metà, e i due estremi sbagliano quasi
allo stesso modo. Mamba-3, però, non tiene il peso sul fondo: secondo
l'articolo, fissarlo lì peggiora i risultati del modello rispetto al peso
lasciato libero, sia pure di poco. Il vantaggio del fondo dipende dal passo:
qui è di quasi cinque volte, e cresce al ridursi del passo, che il modello
sceglie token per token.
```

La seconda novità è la più concettuale, perché collega di nuovo gli SSM ai
Transformer.

`````{tab} Elementare

Nei modelli selettivi visti finora, Mamba e Mamba-2, lo stato è una collezione
di numeri che possono soltanto crescere o sbiadire: salgono di volume e poi si
spengono, come l'eco in una valle. La vasca di S4 sapeva anche ondeggiare,
perché i suoi numeri di partenza lo permettevano, ma per semplicità i modelli
selettivi avevano lasciato da parte questa possibilità. Mamba-3 la recupera: lo
stato può ruotare, oltre che affievolirsi. È come passare da una manopola del
volume a una lancetta che gira su un quadrante: oltre a «quanto forte», lo
stato dice ora anche «in che direzione punto».

La rotazione serve nei compiti in cui la risposta dipende dal *contare* o dal
*tenere il segno*: capire se il numero di parentesi aperte è pari o dispari,
contare qualcosa che si ripete a cicli (come le ore su un quadrante, dove dopo
il dodici si ricomincia), seguire uno stato che si alterna. Una memoria che sa
soltanto sbiadire fa fatica in questi compiti, mentre [una memoria che sa
ruotare può, letteralmente, «girare la lancetta» a ogni passo e ricordare in
quale punto del ciclo si trova]{.pt-matita}.

L'esempio delle parentesi lo mostra bene. Se a ogni parentesi la lancetta fa
mezzo giro, dopo un numero pari di parentesi è tornata al punto di partenza, e
dopo un numero dispari si trova dalla parte opposta del quadrante. Le due
situazioni si distinguono a colpo d'occhio, mentre una memoria che può soltanto
affievolirsi non ha modo di tenerle separate. Questo compito si chiama *state
tracking*, cioè tenere traccia dello stato, ed è storicamente un punto debole
delle ricorrenze lineari.

Qui si ritrova il legame con i Transformer. Dentro un modello ogni parola è una
fila di numeri, che si può immaginare come una freccia. Anche i Transformer,
per indicare in quale punto della frase si trova una parola, fanno ruotare la
sua freccia di un angolo che cresce con la posizione. Nei Transformer, però, la
rotazione viene aggiunta apposta dall'esterno, e l'angolo dipende soltanto da
quanto si è andati avanti nel testo. In Mamba-3 la rotazione nasce dal modo in
cui la memoria evolve, e l'angolo dipende anche da ciò che si sta leggendo.

`````

`````{tab} Superiore

Mamba-3 riporta nel modello selettivo le **transizioni a valori complessi**,
che S4 aveva (nella sua forma normale più basso rango), che Mamba riservava
all'audio e che Mamba-2 aveva abbandonato a favore del caso reale
{cite}`lahoti2026mamba3`. La dinamica dello stato diventa una moltiplicazione
per un numero complesso, che ha un modulo (il decadimento, come prima) e una
fase (una rotazione). Nel piano complesso moltiplicare per $e^{i\theta}$
equivale a ruotare di un angolo $\theta$, e ripetendo il passo lo stato
percorre un cerchio.

Per la parità basterebbe un autovalore reale negativo, $-1$, che inverte il
segno a ogni passo. Grazzi e colleghi {cite}`grazzi2025unlocking` dimostrano
che una ricorrenza lineare a precisione finita, con autovalori della
transizione tutti positivi come l’$e^{\Delta_t a} \in (0,1)$ di Mamba-2, non
risolve la parità. Dimostrano anche che per contare modulo $3$ serve che una
transizione, o un prodotto di transizioni, abbia un autovalore non reale: una
matrice triangolare a elementi reali non basta. La rotazione soddisfa questa
condizione: [con angolo $2\pi/m$ lo stato torna al punto di partenza ogni $m$
passi, e quindi conta modulo $m$]{.pt-matita}, cosa che un fattore reale,
anche negativo, sa fare solo per $m = 2$. L'articolo documenta un netto
miglioramento sui compiti di state tracking.

Il legame con i Transformer è preciso: l'articolo mostra che l'SSM complesso
equivale a un **RoPE dipendente dai dati** applicato alle matrici $\mathbf{B}$ e
$\mathbf{C}$. L'equivalenza vale già con la discretizzazione di Eulero: in
questo caso un SSM complesso di stato $N/2$ è un SSM reale di stato $N$ con
transizione a blocchi di rotazioni $2\times 2$, scalate dal decadimento.

RoPE (la *Rotary Position Embedding* {cite}`su2024roformer` della
{doc}`struttura del Transformer </Transformers/architettura>`) codifica la
posizione ruotando query e chiave di un angolo proporzionale all'indice del
token; nel prodotto scalare le due rotazioni si compongono, e ai punteggi
arriva soltanto la distanza fra le posizioni. In Mamba-3 accade lo stesso, con
due differenze: le rotazioni si applicano alle controparti SSM di chiave e query
($\mathbf{B}$ e $\mathbf{C}$), e l'angolo dipende dai dati oltre che dalla
posizione, perché dall'ingresso dipendono sia il passo $\Delta$ sia la parte
immaginaria della transizione. È l'ennesimo ponte fra le due famiglie: la
codifica posizionale rotazionale dei Transformer riemerge, spontaneamente, come
la fase di una dinamica di stato complessa.

Con un esperimento di controllo, l'articolo verifica che a contare sia davvero
la dipendenza dai dati. L'esperimento misura un'accuratezza riscalata, che vale
100 quando la risposta è sempre giusta e 0 al livello di una risposta data a
caso.
Sulla parità e sull'aritmetica modulare senza parentesi Mamba-3 arriva a 100 e
a 98,5; con un RoPE standard, ad angoli fissi, scende a 1,6 e a 20,7, e
Mamba-2 si ferma a 0,9 e a 47,8 {cite}`lahoti2026mamba3`. La rotazione da sola,
quindi, non basta: serve che l'angolo dipenda dalla parola letta.

`````

La terza novità è più ingegneristica.

`````{tab} Elementare

Ogni canale ha il suo pezzo di memoria e, a ogni parola, ci scrive una voce e ne
rilegge una. Mamba-3 gli fa scrivere e rileggere più voci per ogni parola
(nell'articolo, quattro) sullo stesso pezzo di memoria, che non diventa più
grande. Il vantaggio dipende dal modo in cui lavorano le schede grafiche:
portare i dati dalla memoria alla pressa richiede più tempo che stamparli, e
quindi per ogni carico portato conviene dare più colpi utili. Il risultato
pratico è una qualità un po’ migliore senza rallentare la generazione:
l'attesa fra una parola prodotta e la successiva resta quasi la stessa.

`````

`````{tab} Superiore

Mamba-2 e i suoi predecessori sono, nella loro forma base, sistemi a singolo
ingresso e singola uscita (**SISO**): ogni canale evolve con un proprio stato,
indipendente dagli altri, e $\mathbf{B}_t$ e $\mathbf{C}_t$ sono vettori.
Mamba-3 propone una formulazione MIMO (*multi-input multi-output*, come per S5),
in cui più ingressi e più uscite condividono lo stesso stato attraverso matrici
$\mathbf{B}$ e $\mathbf{C}$ che non sono più vettori ma hanno rango maggiore.

In formule, scrivendo lo stato come nella dualità e usando per brevità la
discretizzazione di Eulero, la ricorrenza SISO di una testa è $\mathbf{S}_t =
a_t\, \mathbf{S}_{t-1} + \Delta_t\, \mathbf{x}_t \mathbf{B}_t^\top$, con
$\mathbf{S}_t \in \mathbb{R}^{P\times N}$, $\mathbf{x}_t \in \mathbb{R}^{P}$ e
$\mathbf{B}_t \in \mathbb{R}^{N}$. Nel MIMO di rango $R$ si ha invece
$\mathbf{x}_t \in \mathbb{R}^{P\times R}$ e $\mathbf{B}_t \in
\mathbb{R}^{N\times R}$ (e lo stesso vale per $\mathbf{C}_t$). Il termine di
scrittura $\mathbf{x}_t\mathbf{B}_t^\top$ diventa allora una somma di $R$
prodotti esterni, cioè un prodotto fra matrici. Lo stato resta $P \times N$, le
operazioni del passo crescono di un fattore $R$, e la quantità di byte letti,
dominata dallo stato, resta quasi invariata.

Il MIMO aumenta così l’intensità aritmetica, cioè il numero di operazioni per
ogni byte letto dalla memoria, e un'intensità più alta tiene occupati i tensor
core. Per un passo di decodifica SISO l'intensità vale circa 2,5 operazioni per
byte, mentre per saturare i tensor core di una H100 in mezza precisione ne
servono circa 295; con il MIMO cresce linearmente con $R$ (nell'articolo,
$R = 4$). Il guadagno pratico riportato è una qualità migliore senza un
aumento apprezzabile della latenza di decodifica, cioè senza rallentare la
generazione token per token {cite}`lahoti2026mamba3`.

`````

## Da S4 a Mamba-3: cosa è cambiato

S4 è un SSM invariante nel tempo. La sua matrice $\mathbf{A}$ è inizializzata
con HiPPO, perché lo stato ricordi a lungo, e ha una struttura (normale più
basso rango) che permette di calcolare il filtro $\bar{\mathbf{K}}$ in tempo
quasi lineare. Poiché i parametri non dipendono dall'ingresso, la stessa
funzione si calcola come ricorrenza o come convoluzione; per la stessa ragione,
però, il modello non può scegliere che cosa ricordare.

Mamba-1 rende $\Delta_t$, $\mathbf{B}_t$ e $\mathbf{C}_t$ funzioni
dell'ingresso. Il sistema diventa così selettivo, ma perde il filtro unico, e
si addestra con uno scan parallelo eseguito nella memoria veloce della GPU,
senza usare i tensor core.

Mamba-2 restringe la transizione a uno scalare per l'identità,
$\bar{\mathbf{A}}_t = a_t\mathbf{I}$. Sotto questa condizione l'SSM calcola la
stessa funzione di un'attenzione lineare mascherata (la dualità SSD); per
questo si scrive a blocchi come prodotto di matrici sui tensor core, e
può avere uno stato molto più grande, organizzato in teste. È il gradino su cui
le due strade, quella dall'attenzione e quella dai sistemi dinamici, si
incontrano.

Mamba-3 conserva l'impianto e cambia tre elementi della ricorrenza: una
discretizzazione esponenziale-trapezoidale con peso $\lambda_t$ appreso, che
rende opzionale la convoluzione corta; transizioni a valori complessi,
equivalenti a un RoPE dipendente dai dati su $\mathbf{B}$ e $\mathbf{C}$, che
permettono di contare; la formulazione MIMO, che a parità di stato esegue più
calcoli per ogni byte letto. [L'idea comune a tutti questi modelli è comprimere
il passato in uno stato di dimensione fissa]{.pt-matita}, e ogni versione
cambia qualcosa: che cosa si scrive nello stato, come lo si calcola, che cosa
lo stato può rappresentare.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Mamba-2 nasce da un problema pratico. Dentro la scheda grafica c'è una pressa
  specializzata, che sa fare un'operazione sola, moltiplicare tabelle di
  numeri, e in cui si concentra quasi tutta la potenza disponibile. Lo scan di
  Mamba-1, fatto di operazioni minute, la lasciava spenta.
- La dualità stato-attenzione (Dao e Gu, 2024) è il ponte esplicito con il
  capitolo sull'attenzione. Se si sceglie la versione più semplice dello stato,
  in cui tutti i canali di una testa sbiadiscono allo stesso ritmo, un SSM
  esegue lo stesso calcolo di un'attenzione senza softmax che guarda solo
  all'indietro. In quell'attenzione ogni confronto fra due parole è pesato da
  quanto il ricordo è sopravvissuto fra l'una e l'altra. Le due famiglie si
  incontrano su quel gradino, e fuori da lì restano soltanto parenti; sul
  gradino, lo stesso calcolo si fa passo dopo passo oppure riempiendo la grande
  tabella dei confronti.
- È lo stesso gradino che nello «zoo» delle ricorrenze dell'attenzione lineare
  portava già il nome di Mamba-2: le due strade, quella dall'attenzione e quella
  dai sistemi dinamici, si incontrano lì.
- Quella rinuncia (i canali di uno stesso gruppo dimenticano tutti alla stessa
  velocità) è una perdita vera, che gli autori di Mamba-2 giudicano piccola, e
  dà ai calcoli la forma che la pressa accetta: tutto diventa moltiplicazione
  di tabelle. Le operazioni non diminuiscono, ma sono di un tipo che la
  macchina esegue meglio. In più la memoria si organizza a gruppi (le teste,
  come nell'attenzione), e il pezzo di memoria di ogni canale può diventare
  molto più capiente.
- Mamba-3 (Lahoti et al., 2026) conserva l'impianto e ne raffina la dinamica
  con tre modifiche. La prima riguarda il calcolo sull'intervallo, che tiene
  conto di tutti e due gli estremi invece del solo valore di adesso, con un peso
  deciso volta per volta dal modello. A metà e metà la stima è la più precisa;
  fissare il peso lì dà già risultati migliori dei rettangoli, e lasciarlo
  libero li migliora ancora un poco. Il piccolo filtro che stava prima del
  nucleo selettivo diventa così opzionale, perché la stima con due estremi
  mescola già i campioni vicini, purché si aggiunga anche il numero fisso sul
  rubinetto e sull'ago. Con la seconda modifica lo stato, oltre a sbiadire, sa
  ruotare come una lancetta su un quadrante, e questo serve per contare e
  tenere il segno. Con la terza, ogni canale scrive e rilegge più voci a ogni
  parola sullo stesso pezzo di memoria, e ne risulta una qualità migliore
  senza rallentare la generazione. Le differenze misurate sono piccole.
- L'arco S4 → Mamba → Mamba-2 → Mamba-3 va da un sistema che tratta ogni parola
  con la stessa regola e ricorda a lungo, a uno che sceglie che cosa ricordare,
  a uno riconciliato con l'attenzione e veloce, a uno raffinato nel modo in cui
  la memoria evolve. L'idea resta sempre la stessa: comprimere il passato in un
  riassunto che non cresce mai.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Mamba-2 nasce da un problema pratico: lo scan di Mamba-1 non usa i tensor
  core della GPU, cioè l'hardware dedicato al prodotto di matrici, e lascia
  inutilizzata gran parte della potenza di calcolo.
- La State Space Duality (Dao e Gu, ICML 2024) è il ponte esplicito con il
  capitolo sull'attenzione. Un SSM con $\mathbf{A} = a\mathbf{I}$, cioè con
  transizione discreta $\bar{\mathbf{A}}_t = a_t \mathbf{I}$ (uno scalare per
  l'identità), calcola la stessa funzione di un'attenzione lineare mascherata,
  $\mathbf{Y} = (\mathbf{M} \odot \mathbf{C}\mathbf{B}^\top)\mathbf{X}$, con
  maschera causale $\mathbf{M}$ $1$-semiseparabile (l'articolo la chiama
  $\mathbf{L}$; qui $L$ è la lunghezza). La stessa funzione ha una forma
  lineare e ricorrente, di costo $O(L)$, e una forma quadratica, quella
  dell'attenzione. Fuori da questa classe le due famiglie si intersecano
  soltanto: un SSM generale ha una matrice $N$-semiseparabile che non si
  fattorizza così, e la softmax non ha un SSM equivalente.
- È lo stesso gradino (il decadimento scalare $\alpha_t \mathbf{I}$) che
  occupava la riga «Mamba-2» nello «zoo» delle ricorrenze lineari: le due
  strade, quella dall'attenzione e quella dai sistemi dinamici, si incontrano
  su quella riga.
- La restrizione $\mathbf{A} = a\mathbf{I}$ (diagonale con tutti gli elementi
  uguali, mentre Mamba-1 aveva valori distinti) è una perdita di espressività
  che gli autori giudicano piccola. In cambio il calcolo diventa quasi
  interamente moltiplicazione di matrici, con costo
  $O(L\,Q\,(N+P) + L\,N\,P)$ a blocchi di lunghezza $Q$: le operazioni non
  sono meno di quelle della ricorrenza pura, ma vengono eseguite sui tensor
  core. Ne seguono la struttura multi-head e uno stato molto più grande (da
  $N=16$ a $64$–$256$ e oltre).
- Mamba-3 (Lahoti et al., ICLR 2026, Oral) raffina la dinamica con tre
  modifiche. La prima è la discretizzazione esponenziale-trapezoidale, una
  combinazione convessa degli estremi con peso $\lambda_t$ dipendente dai dati,
  di cui il trapezio classico è il caso $\lambda_t=1/2$ ed Eulero il caso
  $\lambda_t=1$. È una famiglia di metodi e non un metodo solo: il
  second'ordine vale solo se $\lambda_t$ resta vicino a $1/2$, e fuori di lì si
  torna al prim'ordine, con la costante di Eulero ai due estremi. A 440 milioni
  di parametri la perplessità è 15,72 con il peso appreso, 15,76 a $1/2$ e
  15,81 con Eulero. Insieme a un bias esplicito su $\mathbf{B}$ e $\mathbf{C}$,
  questa discretizzazione rende opzionale la convoluzione causale corta. La
  seconda modifica è lo stato complesso con aggiornamenti rotazionali, che S4
  aveva, Mamba riservava all'audio e Mamba-2 aveva abbandonato: migliora lo
  *state tracking* e ha un legame formale con il RoPE dipendente dai dati su
  $\mathbf{B}$ e $\mathbf{C}$. La terza è la formulazione MIMO, che dà più
  qualità senza aumentare la latenza di decodifica. I modelli valutati
  arrivano fino a 1,5 miliardi di parametri, con una cifra per configurazione e
  senza barre d'errore.
- L'arco S4 → Mamba → Mamba-2 → Mamba-3 va da un modello invariante nel tempo
  a lungo raggio a uno selettivo, poi a uno riconciliato con l'attenzione e
  veloce, infine a uno raffinato nella dinamica; l'idea resta sempre quella di
  comprimere il passato in uno stato di dimensione fissa.
```

`````
