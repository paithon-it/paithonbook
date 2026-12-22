---
titolo_ricerca: "World model: un modello in scala ridotta del mondo"
descrizione: "Che cos'è un world model: un modello in scala ridotta della
  realtà, in cui immaginare costa meno che provare. La scommessa di LeCun e
  quattro risposte."
---
# World Model

```{image} ../figures/aperture/world-models.png
:class: pt-apertura only-light
:width: 100%
:alt: Un gatto acquattato su un tavolino sta per saltare su una mensola, e un arco a puntini traccia il salto che ha già immaginato.
```

```{image} ../figures/aperture/world-models-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un gatto acquattato su un tavolino sta per saltare su una mensola, e un arco a puntini traccia il salto che ha già immaginato.
```

Un gatto di casa ha molto più senso comune, e capisce il mondo molto meglio,
di qualunque modello di linguaggio. Questa affermazione non viene da uno
scettico qualsiasi: è di Yann LeCun, premio Turing 2018 e uno dei padri del
deep learning, che la ripete da anni in conferenze e interviste, con poche
variazioni.
Mentre mezzo mondo si stupiva di ciò che i grandi modelli di linguaggio sanno
scrivere, uno dei ricercatori da cui quei modelli discendono indicava un gatto.

La provocazione è calcolata, e merita di essere presa sul serio. Che cosa sa
fare un gatto? Non risolve integrali e non scrive sonetti, ma salta su un mobile
calcolando la traiettoria giusta al primo tentativo, prevede da
quale parte sbucherà il gomitolo rotolato sotto il divano e, se una mossa gli è
riuscita male, non la ripete identica.

Qualcosa di simile si osserva nei bambini piccolissimi. A pochi mesi di vita un
neonato si stupisce se un giocattolo, nascosto dietro uno schermo, non c'è più
quando lo schermo viene abbassato; entro il primo anno si stupisce se un
oggetto resta sospeso a mezz'aria invece di cadere. Lo stupore si misura
confrontando per quanto tempo il bambino guarda la scena impossibile e per
quanto tempo guarda una scena possibile: è il metodo della **violazione
dell'aspettativa** (*violation of expectation*). Questa misura rivela che il
bambino si aspettava qualcosa, ma non dice da dove venga la sua attesa.

Al bambino nessuno ha spiegato la permanenza degli oggetti o la gravità, e
nessuno gli ha mostrato milioni di esempi etichettati. Gli psicologi dello
sviluppo discutono però quanta parte di quell'attesa venga dall'osservazione e
quanta sia già presente alla nascita: secondo alcuni, i primi sistemi con cui il
bambino si rappresenta gli oggetti sono innati {cite}`spelke2007core`. LeCun
scommette sulla prima ipotesi: osservando il mondo, il bambino costruirebbe
dentro di sé qualcosa che gli permette di *aspettarsi* ciò che accadrà, cioè un
modello.

Il gatto che calcola il salto e il bambino che guarda lo schermo fanno la
stessa cosa: prevedono, e a ogni istante il mondo dice loro se la previsione
era giusta. Questo segnale è ricchissimo e gratuito, perché nessuno deve
prepararlo, ed è proprio il genere di informazione attorno a cui ruota il
{doc}`dibattito sul rinforzo </AutoSupervisione/dibattito-rl>`. Una macchina
può ricevere lo stesso insegnamento se possiede un **world model** (modello del
mondo), cioè un sistema che impara da solo ad aspettarsi ciò che accadrà e poi
confronta l'attesa con ciò che accade davvero. Le ricerche in questa direzione
sono in corso, e resta una questione aperta in che misura il world model sia il
pezzo che manca all'intelligenza artificiale.

In questo capitolo vediamo a che cosa serve un modello del mondo, come lo si
costruisce e quali discussioni suscita.

## Un modello in scala ridotta della realtà

L'idea è molto più antica del deep learning. La mette per iscritto nel 1943
Kenneth Craik, filosofo e psicologo scozzese, in un libro breve e incisivo,
*The Nature of Explanation* {cite}`craik1943nature`. Se un organismo porta
nella propria testa «un "modello in scala ridotta" della realtà esterna e delle
proprie possibili azioni», scrive Craik, allora può «provare diverse
alternative, concludere quale sia la migliore e reagire alle situazioni future
prima che si presentino».

Craik morì due anni dopo, a trentun anni, ma quella pagina è considerata
l'atto di nascita dei *modelli mentali* nelle scienze cognitive. Resta anche
la definizione più limpida di world model: un simulatore interno che serve a
prevedere ciò che accadrà («cosa succede se lascio il bicchiere?») e, di
conseguenza, a pianificare senza dover provare tutto nel mondo reale.

La parola «simulatore» ha due sensi. Nel primo indica un programma scritto a
mano: il simulatore di volo su cui si esercitano i piloti, ad esempio, lo hanno
scritto ingegneri che vi hanno tradotto in equazioni il comportamento
dell'aria, ed è anch'esso un modello del mondo nel senso di Craik. Nel secondo
senso, quello della letteratura che descriviamo, «world model» indica un
simulatore *appreso*, che ricava le proprie regole dai dati e resta sempre una
copia approssimata della realtà. I due simulatori servono allo stesso scopo
(esercitarsi senza conseguenze), ma sbagliano per ragioni diverse: [un
simulatore scritto a mano sbaglia dove le sue equazioni semplificano la realtà,
uno appreso nelle situazioni che i dati non gli hanno mai mostrato]{.pt-matita}.
La {doc}`sezione sui mondi in miniatura </WorldModels/mondi-in-miniatura>`
descrive quale forma prendano questi errori.

`````{tab} Elementare

Anche tu usi già un simulatore di questo tipo. Quando giochi a scacchi, ad
esempio, prima di toccare un pezzo ragioni così: «se sposto la torre lì, lui la
mangia con l'alfiere... allora no». In questo modo scarti la mossa sbagliata
prima di giocarla, e la partita non ne risente. Quando parcheggi, giri il
volante e *vedi già* l'arco che descriverà il paraurti: se l'auto immaginata
finisce sul marciapiede, correggi la manovra prima che ci finisca l'auto vera.

Chiediti però che cosa ti serve per prevedere quell'arco. Dal finestrino vedi
l'immagine intera del cortile in cui parcheggi, ma di quell'immagine conservi
soltanto tre cose: dove finisce il muro, quanto spazio resta, dove si trova la
bici. Il colore delle persiane, che per la manovra non conta niente, lo
trascuri. Da un'occhiata sola, poi, non sapresti dire se quella bici è ferma
o ti sta venendo addosso: lo sai perché la segui con lo sguardo da qualche
secondo. Il ricordo di ciò che hai visto fino a quel momento conta quanto
l'immagine.

Il modello del mondo è questo: un cinema interiore in cui puoi provare il
futuro senza subirne le conseguenze. Non è perfetto (a volte la manovra che
nella tua testa riusciva finisce comunque con una strisciata), ma ogni volta
che la realtà ti smentisce il cinema interiore si aggiorna, e la previsione
successiva è un po’ migliore.

`````

`````{tab} Superiore

Adottiamo il linguaggio della {doc}`sezione sui processi decisionali di Markov
</ReinforcementLearning/mdp-valore>`. L'ambiente è un MDP con dinamica
$P(s' \mid s, a)$: gli algoritmi di pianificazione (value iteration, policy
iteration) assumevano che fosse nota, mentre Q-learning e DQN la aggiravano,
imparando i valori direttamente dall'esperienza. Un world model è la terza
via: una stima appresa della dinamica,

$$
p_\theta(s_{t+1} \mid s_t, a_t),
$$

dove $s_t$ e $a_t$ sono lo stato e l'azione al tempo $t$, $s_{t+1}$ è lo stato
successivo e $\theta$ sono i parametri, tipicamente di una rete neurale, stimati
a partire dalle transizioni osservate. Spesso si apprende anche un modello della
ricompensa, $r_\theta(s_t, a_t)$. Un modello di questo tipo consente tre
operazioni: la predizione, che genera traiettorie future (*rollout*) senza
interagire con l'ambiente; la pianificazione, che cerca fra le traiettorie
immaginate quella con il ritorno più alto; la simulazione di alternative («e se
agissi diversamente?»).

L'ultima operazione richiede una precisazione presa dalla teoria della
causalità. Ripetere la simulazione a partire da $s_t$ con un'altra azione è,
nel lessico di Pearl, un *intervento* nel modello. Il controfattuale in senso
stretto («che cosa *sarebbe* successo in *quella* traiettoria») richiederebbe
invece di cambiare soltanto l'azione e di ripetere la simulazione con la stessa
realizzazione del rumore esogeno di quella traiettoria, senza estrarla di
nuovo. Le due operazioni coincidono quando la dinamica è deterministica.

Nel mondo reale, però, lo stato non è osservabile. Si osservano pixel, suoni,
letture di sensori: un'osservazione $\mathbf{x}_t$ ad alta dimensione e piena
di dettagli irrilevanti. Per questo i world model moderni apprendono due
oggetti distinti. Il primo è un codice compatto della singola osservazione,
$\mathbf{z}_t$, che nel caso più semplice è l'uscita $f_\phi(\mathbf{x}_t)$ di
un encoder appreso; il secondo è una memoria $\mathbf{h}_t$ che riassume la
storia precedente. La memoria serve perché un solo fotogramma non contiene, ad
esempio, le velocità: è $\mathbf{h}_t$ a conservarle, ed è la memoria di cui
parla la {doc}`sezione sui mondi in
miniatura </WorldModels/mondi-in-miniatura>`.

Lo stato del modello è quindi la coppia $(\mathbf{z}_t, \mathbf{h}_t)$, e la
dinamica si scrive $p_\theta(\mathbf{z}_{t+1} \mid \mathbf{z}_t, a_t,
\mathbf{h}_t)$. Nell'RSSM (*recurrent state-space model*, il modello ricorrente
a spazio di stati adottato dai Dreamer) i due oggetti mantengono gli stessi
nomi: $\mathbf{h}_t$ è deterministico, mentre $\mathbf{z}_t$ è stocastico,
perché l'encoder ne dà una distribuzione, condizionata anche a $\mathbf{h}_t$.
Quali informazioni debbano entrare in $\mathbf{z}_t$, e quali sia giusto
lasciare fuori, è una delle domande centrali dell'intero campo.

`````

## Immaginare costa meno che provare

La prima ragione per volere un world model riguarda l’**efficienza nei
campioni** (*sample efficiency*), che si misura dal numero di interazioni con
l'ambiente necessarie per imparare un compito: meno interazioni servono, più il
metodo è efficiente. Il {doc}`capitolo sul Deep Reinforcement
Learning </DeepReinforcementLearning/overview>` ha mostrato quanto possa essere
bassa. Il DQN raggiungeva il livello di un collaudatore umano professionista su
molti dei 49 giochi Atari del confronto, ma solo dopo decine di milioni di
fotogrammi per titolo, pari a più di un mese di gioco ininterrotto; il
collaudatore con cui veniva confrontato si era esercitato per circa due ore su
ogni gioco {cite}`mnih2015human`.

Per descrivere questa differenza la letteratura usa da decenni due termini
{cite}`sutton2018reinforcement`. I metodi *model-free* imparano i valori o la
strategia direttamente dall'esperienza, e ogni aggiornamento richiede
interazioni reali con l'ambiente. I metodi *model-based* imparano anche un
modello di come l'ambiente risponde alle azioni, e lo usano per pianificare o
per generare esperienza simulata, che richiede soltanto calcolo.

`````{tab} Elementare

Nessuna compagnia aerea fa esercitare i piloti sulle emergenze (un motore in
fiamme, una raffica durante l'atterraggio) con un aereo vero. Si usa il
simulatore, dove un errore non ha conseguenze e la stessa situazione si può
ripetere cento volte in un pomeriggio. Il DQN di quel capitolo è un allievo
senza simulatore: tutto ciò che impara lo impara schiantandosi nel gioco vero,
e per questo gli servono quelle decine di milioni di fotogrammi, partite su
partite per settimane. A te non ne servono tante: dopo qualche pallina persa a
*Breakout* hai già in testa un piccolo *Breakout* tascabile («se la racchetta è
qui e la pallina scende lì, la manco»), e lì dentro ripassi le mosse senza
perdere palline vere. Chi possiede un simulatore interno ricava così, da ogni
esperienza vera, decine di esperienze immaginate.

Un simulatore appreso, però, sbaglia, e i suoi errori si accumulano un passo
dopo l'altro. Il *Breakout* tascabile sbaglia di poco: dopo un rimbalzo la
pallina immaginata è quasi dove sarà nel gioco vero, ma dopo cinque rimbalzi
quel «quasi» è diventato mezzo schermo, e la racchetta che avevi preparato
aspetta nel posto sbagliato. Non tutti gli errori crescono in questo modo.
L'aereo del simulatore di volo, lasciato a sé stesso, torna in assetto da solo:
in un mondo che si comporta così, lo scarto fra previsione e realtà si
riassorbe invece di crescere. L'errore più grave è un
altro: se nel tuo *Breakout* mentale il muro ha un buco che nel gioco vero non
c'è, ti alleni a infilarci la pallina e diventi bravissimo in un gioco che non
esiste.

`````

`````{tab} Superiore

Un metodo model-free (Q-learning, DQN, policy gradient) apprende direttamente
$Q(s, a; \theta)$ oppure $\pi_\theta(a \mid s)$. Ogni aggiornamento richiede
interazioni reali, e l'efficienza nei campioni è notoriamente il suo punto
debole. Un metodo model-based apprende prima $p_\theta(s_{t+1} \mid s_t, a_t)$
e poi lo usa in due modi. Può pianificare, cercando azioni buone dentro il
modello come la value iteration faceva sul modello vero; oppure può generare
esperienza sintetica su cui addestrare valori e policy. Il secondo uso è quello
dell'architettura Dyna di Sutton, che già nel 1990 alternava passi vissuti e
passi immaginati {cite}`sutton1990integrated`, e che la {doc}`sezione sul
reinforcement learning basato su
modello </DeepReinforcementLearning/model-based>` tratta per esteso.

Il limite di questo approccio è il *model bias*, l'errore sistematico del
modello appreso. Supponiamo che la dinamica vera sia $L$-Lipschitz nello stato
e che il modello, deterministico come la dinamica, sbagli al più di $\epsilon$
in ogni stato visitato dal rollout immaginato. A parità di azioni, lo scarto
$e_k$ fra stato immaginato e stato vero soddisfa allora
$e_k \le \epsilon + L\,e_{k-1}$ con $e_0 = 0$, e quindi
$e_k \le \epsilon \sum_{i=0}^{k-1} L^{i}$. La maggiorazione cresce
esponenzialmente per $L > 1$ e linearmente per $L = 1$, mentre per $L < 1$
resta sotto $\epsilon/(1-L)$. La derivazione, con i suoi limiti, è svolta nella
sezione appena citata.

C'è poi un problema più grave: una policy ottimizzata dentro il modello impara
a sfruttarne i difetti (*model exploitation*) e ottiene ritorni immaginari, che
nell'ambiente vero non si realizzano. Per questo gran parte della ricerca sui
world model studia quanta fiducia concedere alle traiettorie immaginate e per
quanti passi seguirle.

`````

Una seconda ragione per volere un world model è meno legata al numero di
interazioni, e più profonda. Il **senso comune** che LeCun attribuisce al gatto
consiste in un repertorio di previsioni, più che in un elenco di fatti: le cose
non sostenute cadono, ciò che è nascosto continua a esistere, i liquidi si
versano, gli oggetti spinti si muovono. È la **fisica intuitiva** (*intuitive
physics*) che il neonato costruisce guardando, senza etichette. Il segnale da
cui impara è la sorpresa, nell'accezione introdotta dall’{doc}`apertura del
capitolo sull'auto-supervisione </AutoSupervisione/overview>`: quanto l'evento
che poi accade era improbabile per il modello che il bambino si è fatto del
mondo.

Si tratta di un apprendimento auto-supervisionato, perché nessuno fornisce il
bersaglio: il bersaglio è il futuro stesso, che arriva da solo. Se il senso
comune è fatto così, [per darlo a una macchina bisogna costruirla in modo che
impari a prevedere il mondo, non a memorizzarlo]{.pt-matita}.

## La scommessa di LeCun (e chi non è d'accordo)

Nel 2022 LeCun pubblica in rete un documento di una sessantina di pagine,
*A Path Towards Autonomous Machine Intelligence* {cite}`lecun2022path`, aperto
ai commenti di chiunque. Il documento non riporta risultati sperimentali: è un
programma di ricerca, cioè il progetto di come andrebbe costruita una macchina
capace di agire in autonomia nel mondo. Quella macchina è composta da moduli
che si passano il lavoro: uno percepisce, uno ricorda, uno propone l'azione,
uno pianifica provando le alternative. Al centro c'è un modello del mondo,
appreso dall'osservazione e senza etichette.

La tesi di LeCun ha un lato costruttivo, che descrive come *dovrebbe* essere
fatta un'intelligenza artificiale che capisce il mondo, e un lato polemico: i
modelli di linguaggio autoregressivi, addestrati soltanto a prevedere la parola
successiva, non basteranno, per quanto grandi possano diventare. A questa tesi
LeCun ha legato anche la propria carriera: alla fine del 2025 ha lasciato Meta,
dove nel 2013 aveva fondato il laboratorio di ricerca FAIR, per avviare una
società dedicata ai world model.

Lo stesso programma relega l'apprendimento per rinforzo al ruolo di «ciliegina
sulla torta» {cite}`lecun2016cake`: la torta è ciò che si impara osservando il
mondo, la ciliegina è il premio. L'argomento di LeCun si basa sulla quantità di
informazione portata dal segnale, che è lo stesso criterio con cui il dibattito
sul rinforzo ha valutato questa tesi e le obiezioni che ha ricevuto. Chi impara
per tentativi riceve una correzione poverissima, come un «bravo» a fine
giornata, mentre chi prevede il mondo ne riceve una a ogni istante. Da qui
nasce [la proposta di sostituire i tentativi con la pianificazione dentro un
modello del mondo]{.pt-matita}.

`````{tab} Elementare

L'accusa di LeCun è questa: un LLM scrive come chi detta una storia una parola
alla volta, senza poter mai tornare indietro a correggere ciò che è già stato
scritto. Ogni parola è una scommessa basata sulle precedenti. Se una scommessa
introduce uno sbaglio (un personaggio che cambia nome, un bicchiere che cade
verso l'alto), le parole successive costruiscono sopra lo sbaglio, e più la
storia è lunga, più è probabile che deragli. Ammettiamo che vada storta una
parola su cento. Novantanove racconti su cento superano indenni la prima
parola, novantanove su cento di quelli superano la seconda, e così via per
cinquecento volte: dopo cinquecento parole, di cento racconti così ne resta in
piedi meno di uno.

Secondo LeCun, a un sistema di questo tipo manca il cinema interiore del gatto.
Non immagina la scena, non prova le alternative nella propria testa e non ha
mai visto cadere un bicchiere: ha soltanto letto miliardi di frasi, e sceglie
la parola più plausibile da aggiungere a quelle già scritte.

Questa, però, è una *posizione* nel dibattito scientifico, non una verità
assodata. Altri ricercatori rispondono che, per prevedere bene la parola
successiva in tutti i testi del mondo, bisogna in qualche misura aver imparato
molto del mondo che quei testi descrivono; e fanno notare che nel frattempo i
modelli continuano a migliorare. Inoltre i modelli, prima di ogni parola,
rileggono ciò che hanno scritto: non possono cancellarlo, ma capita che si
accorgano di uno sbaglio e lo correggano nella frase successiva, e in quel caso
la catena non si spezza. La prova più netta che il dibattito abbia prodotto è
un esperimento condotto su un gioco da tavolo, pensato per decidere la
questione con i dati invece che con gli slogan e descritto nella {doc}`sezione
sui simulatori e il dibattito
</WorldModels/simulatori-e-dibattito>`. Chi abbia ragione resta ancora da
stabilire.

`````

`````{tab} Superiore

Un LLM autoregressivo {cite}`brown2020language` fattorizza la probabilità di
una sequenza come $P(w_1, \dots, w_n) = \prod_{t=1}^{n} P(w_t \mid w_{<t})$, e
genera il testo campionando un token alla volta. L'argomento che LeCun ripete
nei seminari è di natura moltiplicativa. Supponiamo che a ogni token la
probabilità di uscire dall'insieme delle continuazioni accettabili sia $p$,
sempre la stessa e indipendente da quanto è già stato scritto, e che l'errore
non sia recuperabile. Allora la probabilità che una sequenza di $n$ token resti
accettabile decade come $(1-p)^n$: con $p = 0{,}01$ e $n = 500$ resta appena
$0{,}99^{500} \approx 0{,}007$, meno dell’1%.

Le obiezioni colpiscono proprio queste ipotesi. Gli errori non sono né
indipendenti né irrecuperabili (empiricamente, i modelli si correggono), e
quindi $p$ non è la stessa in ogni punto della sequenza; inoltre nulla
garantisce che sia un limite fisso, perché la loss per token cala al crescere
della scala e dell'addestramento {cite}`kaplan2020scaling`. Esperimenti di
sondaggio (*probing*) indicano inoltre che un GPT a 8 strati, addestrato
soltanto su sequenze di mosse dell'Otello (20 milioni di partite sintetiche),
sviluppa una rappresentazione interna dello stato della scacchiera, e che
intervenire su di essa cambia le mosse proposte {cite}`li2023emergent`. Si
tratta di un world model implicito, per quanto rudimentale, emerso dalla sola
predizione del token successivo in un mondo di 64 caselle con regole fisse. Le
misure e i limiti di questo risultato sono discussi nella {doc}`sezione sui
simulatori e il dibattito </WorldModels/simulatori-e-dibattito>`.

La proposta alternativa di LeCun {cite}`lecun2022path` consiste nel predire non
nello spazio dei token o dei pixel, ma in uno spazio di rappresentazioni
astratte, con architetture *joint-embedding* addestrate come modelli a energia.
La {doc}`sezione sulla JEPA </WorldModels/jepa>` la studia nel linguaggio del
{doc}`capitolo sui modelli a energia </ModelliEnergia/overview>`.

`````

## Quattro risposte alla stessa domanda

Come si fornisce a una macchina un modello del mondo, e che cosa deve
contenere? La ricerca ha dato quattro risposte, che vengono da tradizioni
diverse.

La prima risposta sono i mondi in miniatura. Nel 2018 David Ha e Jürgen
Schmidhuber addestrano un agente a schivare palle di fuoco in un livello di
*Doom*, e lo addestrano *dentro il suo stesso sogno*. Con questo nome indicano
la simulazione del gioco che il programma si è costruito da solo, osservando
partite giocate a caso. A far proseguire la partita sognata è una rete
ricorrente, che legge un fotogramma compresso alla volta e conserva un
riassunto di ciò che ha visto; la policy dell'agente si addestra dentro questa
simulazione, senza toccare il gioco vero.

Dal 2020 questa linea di ricerca porta ai Dreamer di Danijar Hafner e colleghi.
DreamerV3, pubblicato su *Nature* nel 2025 {cite}`hafner2023mastering`, ottiene
un diamante in *Minecraft* senza dimostrazioni umane; secondo gli autori è il
primo algoritmo a riuscirci partendo da zero, con alcune condizioni che la
sezione sui mondi in miniatura precisa. Dreamer 4, nel settembre dello stesso
anno, raggiunge lo stesso risultato senza mai giocare durante l'addestramento.
Impara il modello del mondo da registrazioni di partite giocate da persone, e
la strategia in due tempi: prima per imitazione su quelle registrazioni, poi
per rinforzo soltanto dentro il modello {cite}`hafner2025training`.

La seconda risposta è la via di LeCun: prevedere nello spazio delle
rappresentazioni invece che in quello dei pixel, cioè prevedere un riassunto di
ciò che accadrà e non ogni punto dello schermo. Le architetture che seguono
questa via si chiamano JEPA (*Joint-Embedding Predictive Architecture*,
architettura predittiva a rappresentazioni congiunte). In una JEPA un encoder
riassume la parte osservata, un secondo encoder riassume la parte da prevedere,
e un predittore stima il secondo riassunto a partire dal primo, nello stesso
spazio. Le versioni principali sono tre: I-JEPA per le immagini, V-JEPA per i
video e V-JEPA 2, che in una variante condizionata alle azioni guida un braccio
robotico. Una JEPA è un modello a energia nel senso del {doc}`capitolo dedicato
</ModelliEnergia/overview>`, e ne eredita il pericolo principale, il collasso:
le due reti possono accordarsi per assegnare a qualunque osservazione lo stesso
riassunto. La {doc}`sezione sulle JEPA </WorldModels/jepa>` spiega come lo si
eviti.

La terza risposta, l’inferenza attiva, viene da un'altra disciplina, le
neuroscienze teoriche. La sua tesi è che percezione, azione e apprendimento
minimizzino la stessa quantità, l’energia libera variazionale, che è un limite
superiore della sorpresa di ciò che si osserva. Ognuno di questi processi la
riduce a modo suo: la percezione aggiorna le credenze, l'azione cambia le
osservazioni, l'apprendimento cambia il modello, più lentamente. Ne risulta un
sistema senza una ricompensa definita a parte, perché le preferenze
dell'organismo sono contenute nei priori del modello, accanto alle sue
aspettative.

L'ultima risposta sono i simulatori generativi di video. Ne fanno parte Sora di
OpenAI, presentato nel febbraio 2024 come un passo verso «simulatori di mondo»
{cite}`brooks2024video`, e la famiglia Genie di Google DeepMind, che dal 2024
genera ambienti in cui si può giocare {cite}`bruce2024genie`. Questi sistemi
pongono una domanda che resta del tutto aperta: generare video plausibili
significa aver capito la fisica, o soltanto saperla imitare?

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un world model è un cinema interiore: un simulatore dell'ambiente che la
  macchina si costruisce. Le serve per prevedere che cosa succederà, scegliere
  la mossa e provare alternative senza subirne le conseguenze nel mondo vero.
  L'idea del «modello in scala ridotta della realtà» è di Kenneth Craik (1943).
- Chi non ha un simulatore impara schiantandosi nel mondo vero; chi lo ha si
  allena nella propria immaginazione, come i piloti prima di salire su un
  aereo. La seconda strada richiede molta meno esperienza: il programma che
  impara i giochi Atari senza simulatore ha bisogno di più di un mese di gioco
  per titolo, mentre alla persona con cui è confrontato bastavano un paio d'ore
  di pratica. Il limite è che, se il simulatore è impreciso, ci
  si allena a vincere un gioco che non esiste; e in un mondo che non torna da
  solo in equilibrio, l'imprecisione si accumula tanto più quanto più lontano si
  prova a guardare.
- Il senso comune è un repertorio di previsioni, più che un elenco di fatti: le
  cose non sostenute cadono, ciò che è nascosto continua a esistere. I bambini
  lo costruiscono guardando, anche se è discusso quanto ne abbiano già alla
  nascita. Nessuno etichetta niente: a insegnare è il futuro, e la lezione
  arriva quando il mondo smentisce la previsione.
- Per LeCun un modello che prevede una parola alla volta non basta: serve un
  sistema che immagini il mondo, e non soltanto il racconto del mondo. È una
  posizione autorevole dentro un dibattito aperto, non un verdetto. Altri
  ricercatori sostengono che quei modelli, per prevedere bene le parole, si
  siano già costruiti al loro interno un modello del mondo, per quanto
  rudimentale.
- La stessa proposta ridimensiona l'apprendimento per tentativi e premi: per
  LeCun è «la ciliegina sulla torta», e al suo posto va messa la pianificazione
  dentro un modello del mondo. Il motivo non è il disprezzo, ma la quantità di
  informazione: chi impara per tentativi riceve una correzione pochissimo
  informativa, una specie di «bravo» a fine giornata, mentre chi prevede il
  mondo viene corretto a ogni istante.
- Resta aperta una domanda: chi sa girare il filmato giusto ha capito come
  funziona il mondo, o è soltanto bravissimo a imitarlo?
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un world model è un simulatore interno *appreso* dell'ambiente,
  $p_\theta(s_{t+1} \mid s_t, a_t)$, che serve a prevedere, a pianificare e a
  provare azioni diverse senza eseguirle davvero. L'idea del «modello in scala
  ridotta della realtà» risale a Kenneth Craik (1943).
- Un metodo model-free prova le azioni nel mondo, uno model-based
  nell'immaginazione. Il secondo promette di ridurre le interazioni necessarie
  (il DQN usa decine di milioni di fotogrammi per gioco, mentre al collaudatore
  umano con cui è confrontato bastano circa due ore di pratica), ma introduce
  il *model bias*. Con dinamica deterministica $L$-Lipschitz ed errore del
  modello al più $\epsilon$ negli stati immaginati, lo scarto dopo $k$ passi è
  maggiorato da $\epsilon \sum_{i<k} L^{i}$: la maggiorazione è esponenziale
  per $L > 1$ e limitata da $\epsilon/(1-L)$ per $L < 1$.
- Il senso comune è un repertorio di previsioni (la fisica intuitiva) che i
  bambini costruiscono osservando, senza etichette. È un apprendimento
  auto-supervisionato, in cui il bersaglio è il futuro stesso. Gli esperimenti
  di violazione dell'aspettativa misurano l'attesa, non la sua origine, e la
  quota innata è oggetto di discussione.
- Per LeCun {cite}`lecun2022path` gli LLM autoregressivi non bastano: serve un
  world model che predica in uno spazio di rappresentazioni. È una posizione
  autorevole dentro un dibattito aperto, non un consenso; altri ricercatori
  vedono negli LLM dei world model impliciti già in formazione.
- La stessa proposta relega il reinforcement learning al ruolo di «ciliegina
  sulla torta» {cite}`lecun2016cake`, in favore del controllo predittivo basato
  su modello. L'argomento riguarda la quantità di informazione nel bersaglio
  (uno scalare per episodio, contro ordini di grandezza in più nel
  pre-addestramento) e l'assegnazione del credito lungo la traiettoria; la
  {doc}`sezione sul dibattito attorno al rinforzo
  </AutoSupervisione/dibattito-rl>` lo quantifica, dando spazio alle obiezioni.
- Il percorso del capitolo: mondi in miniatura (Ha & Schmidhuber, la linea
  Dreamer fino a Dreamer 4) → JEPA (I-JEPA, V-JEPA, V-JEPA 2) → inferenza
  attiva (percezione, azione e apprendimento come minimizzazione della stessa
  energia libera, con le preferenze nei priori invece che in una ricompensa) →
  simulatori video generativi e dibattito. Il linguaggio dell'energia su cui
  poggia la JEPA è quello del capitolo sui modelli a energia, e questa
  «energia» non è la stessa dell'inferenza attiva, come la sezione
  sull'inferenza attiva dichiara esplicitamente.
```

`````
