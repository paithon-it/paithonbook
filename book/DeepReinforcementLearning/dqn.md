---
titolo_ricerca: "DQN: la rete che gioca ad Atari dai pixel"
descrizione: "Come funziona la Deep Q-Network: la rete al posto della tabella,
  perché poteva divergere, gli accorgimenti per stabilizzarla e il limite della
  sovrastima."
---
# Deep Q-Network (DQN)

Il risultato ottenuto nel 2013 su *Breakout* veniva da un unico programma,
messo alla prova su sette videogiochi Atari, da *Pong* a *Space Invaders*. In
tre di quei sette giochi (*Breakout*, *Enduro* e *Pong*) il programma superava
un giocatore umano esperto {cite}`mnih2013playing`, e due anni dopo la sua
versione definitiva finì sulla copertina di *Nature* {cite}`mnih2015human`.
Quel programma si chiama Deep Q-Network, in breve DQN.

Il {doc}`Q-learning </ReinforcementLearning/q-learning>` impara una funzione
$Q(s,a)$, che stima quanto convenga, nel lungo periodo, compiere l'azione $a$
quando ci si trova nello stato $s$. I suoi valori stanno in una tabella, con
una riga per ogni stato e una colonna per ogni azione. La tabella funziona
finché gli stati sono pochi, ma non con le schermate di un videogioco. Come
mostra il calcolo nell’{doc}`apertura del capitolo <overview>`, anche con i
fotogrammi ridotti a $84\times84$ pixel in scala di grigi il numero delle
schermate possibili ha quasi diciassettemila cifre: per scrivere una tabella
così non basterebbero tutti gli atomi dell'universo. Al posto della tabella
serve quindi una funzione che generalizzi, cioè che assegni valori simili a
stati simili, anche a quelli che non ha mai visto.

## Dalla tabella alla rete

L'idea di DQN è semplice: [abbandonare la tabella e usare al suo posto una
rete neurale]{.pt-matita}.

`````{tab} Elementare

La tabella del Q-learning è come uno schedario: c'è un cartellino per ogni
schermata possibile del gioco, e su ciascun cartellino è scritto quanto vale
ogni mossa. Si è visto però che uno schedario così non si può compilare. Al
suo posto si mette allora un *esperto*, che guarda la schermata e dice in un
colpo solo il valore di tutte le mosse, senza esaminarle una per volta.
L'esperto sa farlo anche con schermate che non ha mai visto, perché ha
imparato a riconoscere le somiglianze. Quell'esperto è la rete neurale.

Dentro la rete ci sono dei numeri, più di un milione e mezzo nella rete di
DQN, che stabiliscono come una schermata si trasforma nei valori delle mosse.
Questi numeri si chiamano pesi, e sono l'unica cosa che cambia mentre la rete
impara: addestrare la rete vuol dire correggerli un poco alla volta, finché i
valori non diventano sensati.

`````

`````{tab} Superiore

Approssimiamo la funzione valore di stato-azione ottima con una rete neurale di
parametri $\theta$:

$$
Q(s, a; \theta) \approx Q^{*}(s, a).
$$

La rete riceve in ingresso lo stato $s$ (i pixel) e restituisce un
vettore con un valore $Q$ per ciascuna azione ammissibile: un solo passaggio
in avanti dà i valori di tutte le azioni, senza valutare la rete una volta per
azione. La rete è dunque un approssimatore di funzione (*function
approximator*): invece di memorizzare ogni caso singolarmente, sfrutta la
struttura che le immagini hanno in comune e generalizza a stati mai visti.

`````

Lo stato entra nella rete da un lato e attraversa una rete convoluzionale, che
ne estrae le caratteristiche visive; dal lato opposto escono i valori delle
azioni ({numref}`fig-dqn`).

```{figure} ../figures/schema-dqn.svg
:name: fig-dqn
:alt: Lo schermo di un gioco stile Breakout entra in una rete convoluzionale con volumi decrescenti, seguita da uno strato denso, e produce una barra di valore Q per ciascuna delle quattro azioni possibili.
:width: 95%

Lo schema di DQN. Lo schermo di gioco attraversa gli strati convoluzionali
e uno strato denso; in uscita c'è un valore $Q$ per ogni azione, e l'agente
sceglie l'azione con il valore più alto.
```

## Perché poteva divergere: la triade fatale

L'idea di usare una rete al posto della tabella non era nuova. Già nel 1992 il
programma TD-Gammon stimava i valori con una rete, addestrata su partite di
backgammon che giocava contro sé stesso; nella versione descritta tre anni
dopo, giocava quasi alla pari con i più forti giocatori del mondo
{cite}`tesauro1995temporal`.

Il Q-learning con una rete, al contrario, era noto per la sua instabilità:
invece di assestarsi, i valori stimati potevano crescere senza fermarsi. In
casi particolari il metodo funzionava già. Nel 1992 Long-Ji Lin aveva
introdotto la memoria di replay, un archivio delle esperienze passate da cui
la rete torna ad allenarsi {cite}`lin1992self`; e funzionava anche il *Neural
Fitted Q-iteration* di Martin Riedmiller, che aggiorna la rete su lotti di
esperienze {cite}`riedmiller2005neural`. Mancava invece un metodo affidabile
su problemi grandi, che partisse dai pixel.

TD-Gammon e il Q-learning differiscono in un punto che conta per la stabilità.
TD-Gammon aggiornava i valori della stessa policy con cui stava giocando, e in
questo caso si parla di apprendimento *on-policy*; il Q-learning invece gioca
in un modo e ne impara un altro. Ogni tanto, di proposito, sceglie un'azione a
caso per esplorare, ma il bersaglio verso cui corregge la stima non usa il
valore di quell'azione: usa il valore della *migliore* fra le azioni
disponibili nello stato successivo.

La policy che raccoglie i dati ($\varepsilon$-greedy) e quella di cui si
stimano i valori (greedy) sono quindi due policy diverse, e si parla di
apprendimento *off-policy*. L'apprendimento off-policy è comodo, perché
permette di imparare da qualunque partita, anche se giocata male o giocata da
altri molto tempo prima.

L'instabilità non dipendeva dalla sfortuna, né da un tasso di apprendimento
regolato male (il *learning rate*, che stabilisce di quanto si spostano i pesi
a ogni correzione). La sua causa si può descrivere con una precisione
sorprendente, e va capita prima dei due accorgimenti con cui il metodo è
diventato praticabile.

`````{tab} Elementare

Accanto al cabinato di un videogioco c'è un osservatore con un taccuino:
guarda giocare e, per ogni schermata, annota un voto che dice quanto la
situazione promette bene. Nel compilare il taccuino ha tre abitudini.

La prima è che non tiene un foglio per ogni schermata, ma giudica per
somiglianza: perde un po’ di precisione sulla singola schermata, e in cambio
ha un voto anche per quelle che non ha mai visto. Questa abitudine è
l’approssimazione.

La seconda è che non aspetta la fine della partita. Supponiamo che una mossa
faccia guadagnare $1$ punto e che lui valuti $7$ la schermata a cui la mossa
porta: scrive subito la somma dei due numeri, contando il secondo per nove
decimi, e ottiene $7{,}3$. È il bersaglio verso cui correggerà il voto della
schermata di partenza. Correggere un voto usando un altro voto si chiama
bootstrapping, ed è ciò che distingue le {doc}`differenze temporali
</ReinforcementLearning/q-learning>`, il TD, dai metodi Monte Carlo, che per
calcolare il voto aspettano la fine della partita.

La terza è che osserva partite giocate a caso, da un esploratore, ma scrive i
voti come se a giocare fosse un campione. Questa abitudine è l'apprendimento
off-policy.

Ciascuna abitudine è utile, e con due sole di esse il taccuino si può tenere
in ordine. [Tutte e tre insieme, però, espongono a un rischio: i voti possono
crescere senza fermarsi]{.pt-matita}. Non succede per forza, ed esistono
taccuini più complicati, costruiti apposta, che lo evitano. Il pericolo però
c'è, e Richard Sutton e Andrew Barto, autori del manuale classico della
materia, chiamano **triade fatale** la combinazione delle tre abitudini.

Per vedere la triade all'opera basta il gioco più semplice possibile,
costruito da Baird e noto come **controesempio di Baird**: ha sette schermate,
e in nessuna si guadagna mai un punto. La risposta giusta è quindi zero
dappertutto, e il taccuino potrebbe scriverla alla perfezione: basterebbe
mettere a zero i pochi numeri con cui calcola i voti. Quei numeri, invece di
assestarsi sullo zero, continuano a crescere senza fine.

Quando l'osservatore corregge il voto di una schermata, per somiglianza si
spostano anche i voti delle schermate vicine, e in genere è un vantaggio. Il
bersaglio che aveva usato, però, è il voto di una schermata vicina, proprio
uno di quelli che ha appena spostato. Così ogni correzione sposta il
bersaglio che l'aveva decisa, e la correzione successiva insegue un bersaglio
che si è già mosso: i voti si rincorrono a vicenda.

Di solito, però, questa rincorsa si spegne, e la ragione sta nella frequenza
con cui l'osservatore vede ciascuna schermata. Se le partite che guarda sono
giocate come le giocherebbe lui, le schermate frequenti gli passano davanti
spesso e quelle rare di rado, nelle stesse proporzioni in cui contano
davvero. Sono allora le schermate frequenti a decidere come va a finire, e la
rincorsa si smorza.

Nel 1997 due studiosi, John Tsitsiklis e Benjamin Van Roy, hanno dimostrato
che le cose vanno così, ma soltanto per il taccuino più semplice: quello in
cui il voto di una schermata è una somma di contributi, uno per ogni elemento
che si vede (tanto per la pallina in quel punto, tanto per la racchetta in
quell'altro). Per una rete a molti strati non è riuscito a dimostrarlo
nessuno, e si conoscono anzi casi in cui i voti crescono senza fermarsi anche
quando le partite sono giocate come le giocherebbe l'osservatore.

La terza abitudine toglie questa protezione. Le partite che l'osservatore
guarda sono giocate in un altro modo, e quindi certe schermate gli passano
davanti molto più spesso di quanto capiterebbe se giocasse lui, altre quasi
mai.
L'osservatore corregge con insistenza dove non serve, la rincorsa non si
smorza più, e i voti salgono invece di assestarsi.

`````

`````{tab} Superiore

La **triade fatale** (*deadly triad*) {cite}`sutton2018reinforcement` è la
coesistenza dei tre elementi seguenti:

1. approssimazione di funzione, cioè una rappresentazione parametrica che
   generalizza fra stati invece di trattarli come voci indipendenti;
2. bootstrapping, cioè bersagli che contengono stime correnti (TD,
   programmazione dinamica) invece dei soli ritorni osservati;
3. addestramento off-policy, cioè una distribuzione degli aggiornamenti
   diversa da quella indotta dalla policy che si sta valutando.

Con due soli dei tre elementi l'instabilità si può evitare. [Con tutti e tre
il pericolo di divergenza c'è]{.pt-matita}, e la
divergenza si osserva già nel problema della sola predizione, senza controllo
né miglioramento della policy. Né dipende dall'incertezza sull'ambiente: si
manifesta identica nella programmazione dinamica, dove il modello è noto per
intero.

La divergenza, tuttavia, non è inevitabile. I metodi *Gradient-TD* e i metodi
*Emphatic-TD* combinano tutti e tre gli elementi con garanzie di convergenza,
nel caso dell'approssimazione lineare {cite}`sutton2018reinforcement`. I primi
scendono lungo il gradiente dell'errore di Bellman proiettato, e per farlo
richiedono un secondo vettore di parametri con il suo passo; i secondi
riponderano gli aggiornamenti.

Il controesempio di Baird mostra la divergenza nella sua forma minima. Il
problema ha sette stati e due azioni, la ricompensa è sempre nulla e
$\gamma = 0{,}99$; la policy di comportamento visita gli stati in modo
uniforme, mentre la policy bersaglio concentra tutta la massa su uno solo di
essi. La funzione valore vera è identicamente zero ed è rappresentabile
esattamente con i parametri disponibili; ciononostante, il TD semi-gradiente
fa divergere i pesi. Il fattore decisivo è la distribuzione degli
aggiornamenti: è uniforme sugli stati, mentre la policy bersaglio visiterebbe
gli stati in proporzioni del tutto diverse.

L'aggiornamento semi-gradiente non è il gradiente di alcuna funzione
obiettivo, perché si deriva rispetto alla stima ma non rispetto al bersaglio,
che pure dipende dai parametri. Questa osservazione, però, non basta a
spiegare la divergenza: con un approssimatore lineare e sotto la distribuzione
on-policy lo stesso aggiornamento converge, come dimostrarono Tsitsiklis e Van
Roy nel 1997 {cite}`tsitsiklis1997analysis`. Per il TD semi-gradiente, le
garanzie di convergenza note si fermano tuttavia a quel caso, lineare e
on-policy; con approssimatori non lineari come le reti neurali si conoscono
controesempi di divergenza perfino on-policy.

Sutton e Barto esaminano poi i tre elementi uno per uno, per stabilire a quale
si possa rinunciare. All’approssimazione no, perché senza di essa il metodo
non si estende ai problemi grandi. Al bootstrapping sì, usando Monte Carlo, a
scapito dell'efficienza computazionale (bisogna conservare tutto fino alla
fine dell'episodio) e dell'efficienza nell'uso dei dati. Anche all’off-policy
si può rinunciare, sostituendo il Q-learning con SARSA; si perde però la
possibilità di imparare da un archivio di esperienze raccolte da altri, che è
la premessa della memoria di replay.

`````

## Due accorgimenti per non far esplodere l'addestramento

[DQN conserva tutti e tre gli elementi della triade, senza rinunciare a
nessuno]{.pt-matita}, e con due accorgimenti riesce a farli convivere.

### Experience replay

`````{tab} Elementare

Un agente che impara dai fotogrammi *nell'ordine in cui li vive* è come uno
studente che rilegge cento volte di seguito la stessa pagina: i fotogrammi
consecutivi si somigliano troppo, e la rete finisce per fissarsi su ciò che ha
appena visto.

La **memoria di replay** è un grande quaderno di appunti: l'agente annota ogni
esperienza che vive e, per allenarsi, pesca a caso fra quelle del quaderno,
anche le più vecchie. Così [mescola situazioni lontane nel tempo e impara in
modo più equilibrato]{.pt-matita}, e usa ogni esperienza molte volte invece di
una sola.

`````

`````{tab} Superiore

Ogni transizione $(s, a, r, s')$ viene salvata in un buffer $\mathcal{D}$, che
tipicamente ne contiene un milione. I pesi si aggiornano su *minibatch*
campionati uniformemente da $\mathcal{D}$, e non sull'ultima transizione. In
questo modo [si rompe la correlazione temporale tra campioni
consecutivi]{.pt-matita}, che violerebbe l'ipotesi di indipendenza su cui si
basa la discesa stocastica del gradiente. Inoltre, poiché ogni transizione
viene riusata in molti aggiornamenti, l'efficienza nell'uso dei dati aumenta
enormemente.

`````

### Rete-target

`````{tab} Elementare

Il secondo problema è che la rete insegue un bersaglio che lei stessa sposta a
ogni passo, come chi cerca di colpire la propria ombra. Per questo si tengono
due copie della rete: una impara di continuo, l'altra è "congelata", fornisce
il bersaglio e viene aggiornata soltanto ogni tanto. Così [il bersaglio resta
fermo abbastanza a lungo perché la rete che impara riesca a
raggiungerlo]{.pt-matita}.

`````

`````{tab} Superiore

Si mantiene una **rete-target** (*target network*) con parametri $\theta^{-}$,
che ogni $C$ passi vengono sostituiti da una copia dei parametri $\theta$. La
rete con parametri $\theta$, detta **rete online**, sceglie le azioni e si
aggiorna a ogni passo, minimizzando l'errore quadratico sull'equazione di
Bellman:

$$
\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim U(\mathcal{D})}
\left[\big(\, r + \gamma\,(1-d) \max_{a'} Q(s', a'; \theta^{-}) - Q(s, a;
\theta)\,\big)^2\right].
$$

Qui $r$ è la ricompensa immediata, $\gamma\in[0,1)$ il fattore di sconto,
$d\in\{0,1\}$ vale $1$ quando $s'$ è terminale (e in tal caso non resta alcun
valore futuro da aggiungere), e il termine
$y = r + \gamma\,(1-d)\max_{a'} Q(s', a'; \theta^{-})$ è il bersaglio,
calcolato con i pesi congelati $\theta^{-}$. [Congelare i pesi attenua la
retroazione (*feedback*) instabile in cui il bersaglio si muove insieme alla
stima]{.pt-matita}: secondo Mnih e colleghi, divergenza e oscillazioni
diventano molto meno probabili.

Due dettagli del lavoro su *Nature* modificano questa perdita
{cite}`mnih2015human`. Il primo riguarda il gradiente, nel quale l'errore
$\delta = y - Q(s,a;\theta)$ viene troncato all'intervallo $[-1,1]$
(*clipping*). Il troncamento equivale a usare la perdita di Huber, quadratica
per $|\delta| \le 1$ e lineare oltre, e fa sì che un errore di cento
contribuisca al gradiente quanto un errore di uno. Il secondo riguarda le
ricompense, troncate a $-1$, $0$, $+1$ perché lo stesso tasso di apprendimento
vada bene su giochi con scale di punteggio diversissime; lo svantaggio è che
non si distingue più una ricompensa piccola da una grande.

Nel lavoro $\varepsilon$ scende da $1$ a $0{,}1$ nel primo milione di
fotogrammi, e ogni azione viene ripetuta per quattro fotogrammi. Un
«fotogramma» del lavoro è quindi un passo dell'agente: i $50$ milioni
dell'addestramento sono $200$ milioni di fotogrammi dell'emulatore, circa $38$
giorni di gioco a sessanta fotogrammi al secondo.

`````

I due accorgimenti spezzano lo stesso tipo di legame, quello fra grandezze che
si susseguono nel tempo. La memoria di replay lo spezza fra un'esperienza e la
successiva, estraendo le esperienze a caso invece che nell'ordine in cui sono
state vissute; la rete-target lo spezza fra la stima e il bersaglio che la
guida, tenendo fermo il bersaglio mentre la stima si muove
({numref}`fig-dqn-stabilita`).

```{figure} ../figures/dqn-stabilita.svg
:name: fig-dqn-stabilita
:alt: "Animazione: a sinistra la memoria di replay, ventiquattro celle disposte in ordine di arrivo, di cui a ogni passo se ne accendono quattro pescate a caso, sparpagliate nella memoria invece che una di fila all'altra: sono il minibatch. A destra il valore Q di una stessa coppia stato-azione: la curva della rete che impara sale a ogni passo, mentre la scaletta della rete-target resta ferma per tre passi e poi scatta a raggiungerla."
:width: 95%

I due accorgimenti all'opera nello stesso addestramento. A sinistra la memoria
di replay: le esperienze vi entrano in ordine di arrivo, e il piccolo gruppo
su cui la rete si aggiorna (il *minibatch*) viene estratto a caso. A destra lo
stesso valore $Q$ calcolato dalla rete che impara, che si muove a ogni passo,
e dalla rete-target, che resta ferma per un numero fisso di passi (nel disegno
tre) e poi scatta a raggiungerla. La figura è in scala ridotta: in un
addestramento vero le esperienze in memoria sono un milione, e quelle estratte
a ogni aggiornamento sono trentadue.
```

Resta da vedere quale elemento della triade ciascuno dei due accorgimenti
attenui, e la risposta è meno simmetrica di quanto sembri. La rete-target
attenua il bootstrapping, cioè la correzione di una stima per mezzo di
un'altra stima, perché ora quest'altra stima resta ferma per un po’ e si
lascia raggiungere.

La memoria di replay, invece, non ne attenua nessuno, e stabilizza
l'addestramento per un'altra via: spezza il legame fra un'esperienza e la
successiva, che non è uno dei tre elementi. Sull'apprendimento off-policy
agisce semmai nel verso opposto, perché estrarre da un milione di esperienze
memorizzate vuol dire allenarsi su partite giocate da versioni vecchie della
policy, più lontane da quella attuale. Anzi, lo presuppone: senza un
bersaglio che valuti una policy diversa da quella che ha raccolto i dati,
un'esperienza vecchia non si potrebbe riusare affatto.

Il primo elemento, la rete al posto della tabella, resta intatto: è proprio
per poterlo usare che si è fatto tutto il resto.

In PyTorch la rete si costruisce in poche righe. I fotogrammi arrivano ridotti
a $84\times84$ pixel in scala di grigi e impilati quattro alla volta, perché
da una sola immagine ferma non si capisce in che direzione si muova la
pallina.

I tre strati convoluzionali usano filtri $8\times8$ con stride $4$, $4\times4$
con stride $2$ e $3\times3$ con stride $1$, senza padding. Come nella
{doc}`sezione sulle reti convoluzionali </DeepLearning/reti-convoluzionali>`,
un filtro $k\times k$ con stride $s$ riduce un lato di $n$ pixel a $\lfloor
(n-k)/s\rfloor + 1$, e quindi il lato passa da $84$ a $20$, poi a $9$, poi a
$7$. Restano così $7\times7$ posizioni per ciascuno dei $64$ filtri
dell'ultimo strato, e ciascun filtro rileva un tratto dell'immagine (un bordo
verticale, la pallina, e così via). Da qui viene il `64 * 7 * 7` del primo
strato denso, quello in cui ogni numero in ingresso è collegato a
ogni numero in uscita.

```python
from torch import nn

def crea_q_network(n_azioni):
    # ingresso (4, 84, 84): 4 fotogrammi impilati (per cogliere il movimento)
    return nn.Sequential(
        nn.Conv2d(4, 32, kernel_size=8, stride=4),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512),
        nn.ReLU(),
        nn.Linear(512, n_azioni),  # un valore Q per azione, nessuna attivazione
    )

rete_q = crea_q_network(n_azioni=4)            # Breakout ha quattro azioni
print(f"pesi da imparare: {sum(p.numel() for p in rete_q.parameters())}")
```

```text
pesi da imparare: 1686180
```

Il bersaglio si calcola con la rete-target. Quando la partita si chiude nello
stato successivo (uno stato *terminale*), non ci sono ricompense future da
aggiungere, e il bersaglio è la sola ricompensa:

```{code-block} python
:class: pt-non-eseguibile

import torch

# minibatch: 32 esperienze pescate a caso dalla memoria di replay
s, a, r, s_next, fine = replay.campiona(batch=32)

with torch.no_grad():                              # il bersaglio non si corregge
    # il voto migliore nella situazione seguente, secondo la COPIA CONGELATA
    q_next = target_net(s_next).max(dim=1).values
# gamma (fra 0 e 1) dice quanto conta il futuro rispetto al presente
bersaglio = r + gamma * q_next * (1 - fine)        # se finisce qui, resta solo r
```

## Atari: giocare partendo dai pixel

[Dal punto di vista storico, l'aspetto più rilevante è ciò che la rete
riceve in ingresso: l'immagine, cioè i quattro fotogrammi impilati, e
nient'altro]{.pt-matita}.
La rete non riceve alcuna informazione sulle regole del gioco, né alcuna
grandezza scelta e calcolata a mano da un programmatore, quelle che in gergo
si chiamano *feature* (ad esempio la «distanza fra pallina e racchetta» o il
«numero di mattoni rimasti»).

Inoltre, da un gioco all'altro l'algoritmo non cambiava: lo stesso programma
ha imparato i 49 titoli del confronto con il collaudatore umano, raccontato
nell’{doc}`apertura del capitolo <overview>`. Gli *iperparametri* (i valori che
si fissano prima dell'addestramento e non si imparano) erano gli stessi per
tutti, scelti una sola volta con qualche prova su cinque di quei giochi. Il
lavoro su *Nature* presenta DQN come il primo agente capace di eccellere in
compiti così diversi partendo da dati sensoriali grezzi.

## Il massimo sovrastima i valori

Nel bersaglio di DQN c'è un'operazione che sembra innocua e non lo è: il
massimo sui valori delle azioni. Capire perché il massimo porti a sovrastimare
i valori serve per due ragioni. La prima è che il fenomeno va contro
l'intuizione, perché prendere il massimo è proprio l'operazione che si vuole
fare; la seconda è che lo stesso difetto torna identico nella
{doc}`sezione sul controllo continuo <controllo-continuo>`, con un rimedio
simile.

`````{tab} Elementare

Hai otto mosse fra cui scegliere, e per ciascuna un voto approssimativo:
giusto *in media*, ma ogni volta alterato da un errore, in più o in meno. Tu
scegli sempre il voto più alto. Il più alto degli otto, però, di solito non è
quello della mossa migliore, ma quello della mossa a cui l'errore ha dato la
spinta più grande verso l'alto.

[Prendere il massimo di voti approssimativi, insomma, non dà il massimo dei
valori veri: dà qualcosa di sistematicamente più grande]{.pt-matita}.

Di quanto sia più grande si può anche calcolare. Supponiamo che le otto mosse
valgano tutte $5$, e che ogni voto sbagli di una quantità qualsiasi fra $-1$ e
$+1$, con ogni valore dell'intervallo ugualmente probabile. Fra otto errori
estratti in questo modo, il più grande sta quasi sempre vicino al bordo alto, e
un ragionamento con il righello dice quanto vicino.

Otto punti gettati a caso su un segmento lo dividono, in media, in nove pezzi
uguali, e il punto più alto lascia sopra di sé un solo pezzo, un nono del
segmento. Qui il segmento va da $-1$ a $+1$ ed è lungo $2$, quindi il più alto
degli otto errori sta in media a $2/9$ dal bordo, cioè a $1 - 2/9 = 7/9$,
circa $+0{,}78$, invece che a $0$. La formula $(8-1)/(8+1)$ dà lo stesso
valore. In media, quindi, il voto più alto degli otto non vale $5$, ma
$5{,}78$.

In generale, di quanto il voto si gonfi dipende da due cose: dal numero di
mosse fra cui si sceglie e dall'ampiezza degli errori. Con due mosse sole e gli
stessi errori di prima, la gonfiatura scende a $1/3$; con otto mosse ed errori
ampi il doppio, raddoppia e sale a $1{,}56$. Il voto gonfiato
diventa poi il bersaglio dell'aggiornamento successivo, e così la gonfiatura
non resta dov'era, ma si propaga da un voto all'altro.

Il rimedio si chiama **Double DQN**, e divide fra due reti un lavoro che prima
faceva una rete sola. In DQN la stessa rete decide qual è la mossa migliore
*e* dice quanto vale; in Double DQN la rete che sta imparando dice quale mossa
scegliere, e la rete-target dice quanto vale quella mossa. L'essenziale è che
i due ruoli stiano su reti diverse: l'errore che ha fatto *sembrare* buona
quella mossa non è lo stesso errore che poi ne *misura* il valore, e così la
fortuna non viene contata due volte. I ruoli, però, non sono intercambiabili:
a dire *quanto vale* deve essere la rete-target, altrimenti si perde il
bersaglio fermo che serviva a impedire ai voti di crescere senza fermarsi.

Double DQN attenua il difetto, ma non lo elimina. Le due reti non sono
indipendenti: una è la copia dell'altra com'era qualche passo prima, e questa
parentela lascia passare una parte della gonfiatura. E quando le mosse non
valgono tutte allo stesso modo, la correzione tende a esagerare nel verso
opposto, e i voti diventano leggermente più bassi del vero, invece che più
alti.

`````

`````{tab} Superiore

La sovrastima non richiede che le singole stime siano distorte: a produrla è
l'incontro fra il rumore e la convessità del massimo, descritto dalla
disuguaglianza di Jensen. Per stime $\hat Q$ non distorte vale infatti

$$
\mathbb{E}\big[\max_a \hat Q(s,a)\big] \;\ge\; \max_a \mathbb{E}\big[\hat Q(s,a)\big]
= \max_a Q(s,a),
$$

e il divario cresce con il numero di azioni e con la varianza dell'errore. In
particolare, la disuguaglianza è stretta ogni volta che il rumore può cambiare
l'azione che risulta migliore, mentre con stime esatte si ridurrebbe a
un'uguaglianza. [Basta quindi un errore di stima a media nulla perché il
bersaglio sia sistematicamente sovrastimato]{.pt-matita}, e il bootstrapping
propaga poi la sovrastima all'indietro, da uno stato a quelli che lo
precedono.

Consideriamo il caso più semplice, che si può calcolare per intero. Siano
uguali gli $m$ valori veri, e siano gli errori $\epsilon_a$ indipendenti e
distribuiti uniformemente in $[-1,1]$. Il loro massimo ha allora funzione di
ripartizione $F(x) = \big((x+1)/2\big)^m$ su $[-1,1]$, e quindi

$$
\mathbb{E}\Big[\max_a \epsilon_a\Big] = 1 - \int_{-1}^{1}
\Big(\frac{x+1}{2}\Big)^{m} dx = 1 - \frac{2}{m+1} = \frac{m-1}{m+1},
$$

che vale $1/3$ con due azioni e $7/9 \approx 0{,}78$ con otto, e raddoppia se
gli errori hanno ampiezza doppia. È il Teorema 2 di van Hasselt e colleghi,
dimostrato nell'appendice della versione estesa del loro lavoro
{cite}`vanhasselt2016deep`, e mostra che la sovrastima cresce con il numero di
azioni anche quando l'ampiezza degli errori è fissata.

Il **Double DQN** disaccoppia la scelta dell'azione dalla sua valutazione
{cite}`vanhasselt2016deep`. Il bersaglio di DQN usa $\theta^{-}$ per
entrambe; quello di Double DQN affida la scelta alla rete online $\theta$ e
la valutazione alla rete-target $\theta^{-}$:

$$
y^{\text{Double}} = r + \gamma\, Q\Big(s',\;
\arg\max_{a'} Q(s', a'; \theta);\ \theta^{-}\Big).
$$

Rispetto al bersaglio $y = r + \gamma \max_{a'} Q(s',a';\theta^{-})$ di DQN,
la differenza sta tutta nei parametri che compaiono dentro l’$\arg\max$, e nel
codice del bersaglio cambia quindi soltanto il calcolo di `q_next`:

```{code-block} python
:class: pt-non-eseguibile

with torch.no_grad():
    # la rete online sceglie l'azione, la rete target ne dice il valore
    a_star = online_net(s_next).argmax(dim=1, keepdim=True)
    q_next = target_net(s_next).gather(1, a_star).squeeze(1)
bersaglio = r + gamma * q_next * (1 - fine)
```

Le due reti, però, non si possono scambiare a piacere. Affidare la scelta a
$\theta^{-}$ e la valutazione a $\theta$ conserverebbe il disaccoppiamento, e
quindi una parte della correzione, ma rimetterebbe nel bersaglio i pesi che si
stanno aggiornando, rinunciando al congelamento che era servito a
stabilizzarlo.

Gli autori sono prudenti sul risultato: l'algoritmo «riduce le sovrastime
osservate», ma non le elimina. Il disaccoppiamento annullerebbe il bias
soltanto con due stimatori indipendenti, e qui il secondo non lo è. La
rete-target è infatti una copia ritardata del primo, scelta perché era il
candidato già disponibile, e il lavoro stesso avverte che il disaccoppiamento
non è completo.

Il correttivo, inoltre, non è neutro: quando i valori veri delle azioni non
sono tutti uguali, lo stimatore doppio tende a sostituire la sovrastima con una
lieve sottostima.

`````

Il calcolo delle otto mosse si può ripetere estraendo gli errori a caso, un
milione di volte per ciascun caso, e prendendo la media del massimo:

```python
import numpy as np

rng = np.random.default_rng(0)
for mosse, ampiezza in ((8, 1), (2, 1), (8, 2)):
    # valori veri tutti uguali: cio' che il massimo trova in piu' e' errore
    errori = rng.uniform(-ampiezza, ampiezza, size=(1_000_000, mosse))
    gonfiatura = errori.max(axis=1).mean()
    formula = ampiezza * (mosse - 1) / (mosse + 1)
    print(f"{mosse} mosse, errori fra -{ampiezza} e +{ampiezza}: "
          f"il massimo gonfia di {gonfiatura:.2f} (formula {formula:.2f})")
```

```text
8 mosse, errori fra -1 e +1: il massimo gonfia di 0.78 (formula 0.78)
2 mosse, errori fra -1 e +1: il massimo gonfia di 0.33 (formula 0.33)
8 mosse, errori fra -2 e +2: il massimo gonfia di 1.56 (formula 1.56)
```

## Replay con priorità e dueling network

A partire da DQN la ricerca ha sviluppato un'intera famiglia di migliorie. Due
di queste sono entrate nell'uso quasi quanto il Double DQN, e ciascuna porta
un'idea: la prima cambia quali esperienze si estraggono più spesso dalla
memoria di replay, la seconda il modo in cui si scompone il valore di
un'azione.

`````{tab} Elementare

Il quaderno degli appunti si ripassa pescando a caso, e pescare a caso vuol
dire che un'esperienza banale conta quanto una sorprendente. Uno studente vero
non fa così: ripassa più spesso le pagine su cui l'ultimo compito è andato
peggio. È il **replay con priorità**: ogni esperienza porta un segnalibro, tanto
più grande quanto più la rete ha sbagliato, l'ultima volta, nel valutarla, e
la pesca favorisce i segnalibri grandi. Quanto favorirli si può regolare, e se
la preferenza si azzera si torna alla pesca a caso. Le esperienze appena
vissute entrano con il segnalibro più grande, così nessuna viene dimenticata
senza essere mai stata ripassata.

Chi ripassa quasi soltanto le pagine su cui sbaglia, però, si fa un'idea
distorta del libro intero, e il rimedio è contare un po’ meno i ripassi pescati
di proposito, rispetto a quelli che sarebbero usciti pescando a caso.

La seconda idea divide il voto in due domande: quanto è buona la situazione, e
quanto aggiunge ciascuna mossa. Su un rettilineo vuoto, ad esempio, la
situazione è buona qualunque piccola correzione tu dia al volante: conta che il
rettilineo è tranquillo, e lo sarebbe per chiunque. La rete **a due rami**
impara separatamente le due risposte e alla fine le somma.

La somma, però, lascia una libertà di troppo: "la strada vale 10 e la sterzata
non aggiunge niente" e "la strada vale 7 e la sterzata aggiunge 3" danno lo
stesso voto, e niente dice quale delle due divisioni sia quella giusta. Alla
rete si impone quindi una regola: i contributi delle mosse devono compensarsi
fra loro, tanto verso l'alto quanto verso il basso, e ciò che resta è il
giudizio sulla situazione.

Con i due rami separati, [quel giudizio si affina a ogni passaggio, anche
quando sulle singole mosse non c'è niente da imparare]{.pt-matita}, e così è
già pronto quando arriva la curva in cui le mosse tornano a contare.

`````

`````{tab} Superiore

Il **replay con priorità** (*prioritized experience replay*)
{cite}`schaul2016prioritized` sostituisce il campionamento uniforme dal buffer
con la distribuzione

$$
P(i) = \frac{p_i^{\alpha}}{\sum_k p_k^{\alpha}},
\qquad p_i = |\delta_i| + \epsilon,
$$

dove $\delta_i$ è l'ultimo errore TD misurato sulla transizione $i$, $\epsilon$
è una piccola costante che impedisce a un errore sceso a zero di escludere per
sempre quella transizione, e $\alpha \ge 0$ regola l'intensità della priorità
($\alpha = 0$ riporta al campionamento uniforme). Le transizioni nuove entrano
nel buffer con priorità massima.

Il campionamento non uniforme distorce però la distribuzione degli
aggiornamenti, e la si corregge con un peso di *importance sampling* $w_i =
\big(N\, P(i)\big)^{-\beta}$, dove $N$ è il numero di transizioni in memoria.
Il peso si normalizza rispetto al massimo del minibatch, e $\beta$ viene
portato verso $1$ nel corso dell'addestramento, man mano che la correzione
diventa più importante.

La **dueling network** {cite}`wang2016dueling` divide la testa della rete in
due rami, che stimano il valore dello stato $V(s)$ e il vantaggio delle azioni
$A(s,a)$, e li ricompone in

$$
Q(s,a) \;=\; V(s) + \Big(A(s,a) - \tfrac{1}{|\mathcal{A}|}
\sum_{a'} A(s,a')\Big),
$$

dove $|\mathcal{A}|$ è il numero di azioni. La sottrazione della media rende
identificabile la scomposizione: senza di essa una costante potrebbe passare
da $V$ ad $A$ lasciando $Q$ invariata.

Il guadagno di questa scomposizione è che [ogni aggiornamento allena $V$,
qualunque azione contenga il minibatch]{.pt-matita}. In particolare, negli
stati in cui le azioni sono più o meno equivalenti, che in molti giochi sono
numerosi, la rete impara comunque qualcosa che le servirà altrove.

Insieme al Double DQN e ad altre tre migliorie (i ritorni a più passi, la
stima di un'intera distribuzione dei ritorni al posto della sola media,
l'esplorazione tramite rumore nei pesi), queste due tecniche confluiscono in
**Rainbow** {cite}`hessel2018rainbow`. Lo studio di ablazione di quel lavoro,
che rimuove una miglioria alla volta, indica il replay con priorità e i
ritorni a più passi come quelli la cui rimozione peggiora di più l'insieme.

`````

## I limiti

Oltre alla sovrastima dovuta al massimo, che il Double DQN attenua senza
eliminarla, DQN ha tre limiti principali, che hanno orientato la ricerca
successiva.

- Il consumo di dati. La versione di *Nature* usa $50$ milioni di passi
  dell'agente per ogni gioco, cioè circa $38$ giorni di gioco ininterrotto,
  mentre il collaudatore umano con cui è confrontata si era allenato circa due
  ore per gioco.
- Le azioni devono essere poche e distinte, cioè *discrete*: si possono
  contare una per una, come le voci di un menu. Prendere il massimo vuol dire
  esaminarle tutte, e questo è possibile con le poche scelte di un joystick, ma
  non quando lo spazio delle azioni diventa continuo. In quel caso servono i
  metodi a {doc}`gradiente di policy <policy-gradient>`, estesi poi al
  {doc}`controllo continuo <controllo-continuo>`.
- Le ricompense rade. In certi giochi il punteggio arriva solo dopo lunghe
  sequenze di mosse esatte, e lì DQN sostanzialmente fallisce, perché senza un
  segnale di ricompensa non ha nulla verso cui orientarsi. Il caso più
  celebre, *Montezuma's Revenge*, apre la
  {doc}`sezione sull'esplorazione <esplorazione-e-ricompensa>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- DQN sostituisce lo schedario, che aveva un cartellino per ogni schermata,
  con una rete neurale: la rete guarda i pixel e dice in un colpo solo quanto
  vale ciascuna mossa, anche su schermate mai viste prima.
- Per anni un'idea così si è rivelata instabile, e per una ragione precisa, la
  triade fatale: una rete al posto della tabella, stime corrette a partire da
  altre stime, e una strategia imparata mentre se ne gioca un'altra. Con due
  qualunque dei tre elementi l'instabilità si può evitare; con tutti e tre, i
  valori possono crescere senza fermarsi. Non succede per forza (DQN li
  conserva tutti e tre), ma il pericolo c'è: il controesempio di Baird lo
  mostra su sette schermate in cui non si guadagna mai nulla, dove il sistema
  saprebbe rappresentare alla perfezione la risposta giusta ("tutto vale
  zero"), eppure i numeri crescono lo stesso.
- Due accorgimenti rendono stabile DQN. Il primo è il quaderno degli appunti,
  che si chiama memoria di replay: ogni esperienza viene annotata e poi
  ripescata a caso, così l'agente mescola situazioni lontane invece di
  rileggere cento volte la stessa pagina. Il secondo è la rete-target, che
  tiene fermo il bersaglio abbastanza a lungo perché lo si possa raggiungere.
  Nessuno dei tre elementi della triade sparisce: la rete-target attenua il
  bootstrapping (correggere una stima guardandone un'altra), mentre il
  quaderno toglie un difetto che nella triade non c'era, il rileggere la
  stessa pagina. Sull'off-policy, semmai, il quaderno agisce nel verso
  opposto, perché i ricordi vengono da partite più vecchie, giocate in un
  altro modo.
- Scegliere sempre il voto più alto gonfia i voti: fra tante stime alterate da
  un errore, la più alta è quasi sempre una stima fortunata, non quella della
  mossa migliore. Il Double DQN attenua il difetto facendo dire *quale mossa*
  alla rete che impara e *quanto vale* alla rete-target; non lo elimina,
  perché una rete è la copia dell'altra di qualche passo prima.
- Due migliorie portano un'idea ciascuna: si ripassa più spesso ciò che ha
  sorpreso (contando un po’ meno i ripassi pescati di proposito, per non farsi
  un'idea distorta), e si giudica la situazione separatamente dalle mosse,
  così da imparare anche dove le mosse non contano.
- Il risultato storico del 2015: un solo programma, con le stesse impostazioni
  per tutti i giochi, raggiunge il livello di un collaudatore umano
  professionista su molti giochi Atari partendo dai soli pixel. Restano i
  limiti: servono quantità enormi di partite, le mosse devono essere poche e
  distinte, e dove il punteggio arriva di rado l'agente non ha nulla verso cui
  orientarsi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- DQN sostituisce la tabella $Q$ con una rete neurale $Q(s,a;\theta)$ che
  associa ai pixel dello stato i valori delle azioni.
- Il Q-learning con una rete era instabile per una ragione precisa, la triade
  fatale: approssimazione di funzione, bootstrapping e apprendimento
  off-policy, insieme, possono far divergere i valori. Con due soli dei tre
  elementi l'instabilità si può evitare; con tutti e tre il pericolo c'è, e il
  controesempio di Baird lo mostra su sette stati con ricompense tutte nulle,
  dove la soluzione esatta è rappresentabile e i pesi divergono ugualmente. La
  divergenza però non è inevitabile: Gradient-TD ed Emphatic-TD combinano i
  tre elementi con garanzie di convergenza nel caso lineare.
- Due accorgimenti rendono stabile DQN: la memoria di replay (*experience
  replay*, un buffer di transizioni campionate a caso) e la rete-target (un
  bersaglio congelato). Nessuno dei tre elementi della triade sparisce,
  e uno solo viene attenuato: la rete-target attenua il bootstrapping; la
  memoria di replay decorrela i campioni, e presuppone l'apprendimento
  off-policy invece di attenuarlo.
- Il $\max$ nel bersaglio produce una sovrastima perché il rumore incontra una
  funzione convessa, non perché le stime siano distorte: per la disuguaglianza
  di Jensen $\mathbb{E}[\max_a \hat Q] \ge \max_a \mathbb{E}[\hat Q]$, stretta
  solo se il rumore può cambiare l'azione che risulta migliore, e non per
  qualunque stima aleatoria. Il Double DQN fa scegliere l'azione a $\theta$ e
  la fa valutare a $\theta^{-}$: *riduce* il bias ma non lo annulla, perché i
  due stimatori non sono indipendenti.
- Il replay con priorità campiona con
  $P(i)\propto(|\delta_i|+\epsilon)^{\alpha}$ e corregge il bias con pesi di
  importance sampling; la dueling network ricompone $Q = V + (A - \bar A)$ e
  allena $V$ a ogni aggiornamento. Insieme al Double DQN e ad altre tre
  migliorie, queste due tecniche confluiscono in Rainbow.
- Il risultato storico (Mnih et al., 2015): il livello umano su molti giochi
  Atari, partendo dai soli pixel. Restano i limiti dell'efficienza nell'uso dei
  dati, delle azioni discrete e delle ricompense rade.
```
`````
