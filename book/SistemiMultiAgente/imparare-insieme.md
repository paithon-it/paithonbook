---
titolo_ricerca: "Apprendimento multi-agente: ambienti che imparano"
descrizione: "Perché addestrare più agenti insieme è difficile: ambiente non
  stazionario, attribuzione del merito, addestramento centralizzato, self-play e
  curriculum."
---
# Imparare insieme: quando l'ambiente impara anche lui

Negli anni Venti il biologo marino Umberto D'Ancona raccolse e mise a confronto
i registri dei mercati ittici dell'alto Adriatico (Venezia, Trieste e Fiume)
per gli anni dal 1905 al 1923, e vi trovò un fatto che non sapeva spiegare.
Durante la Grande Guerra, quando la pesca si era quasi fermata, la quota dei
pesci predatori (squali, razze) sul totale del pescato era cresciuta parecchio;
finita la guerra, era tornata a scendere. Con la pesca ridotta si erano
avvantaggiati soltanto i pesci che si nutrono degli altri.

D'Ancona sottopose il problema a Vito Volterra, di cui nel 1926 sarebbe
diventato genero. Volterra rispose quello stesso anno, nelle memorie
dell'Accademia dei Lincei, con *Variazioni e fluttuazioni del numero
d'individui in specie animali conviventi*. La sua risposta consisteva in due
equazioni, una per le prede e una per i predatori, che descrivono con quale
velocità ciascuna popolazione cresce o diminuisce. In ciascuna delle due compare
anche l'altra popolazione, perché i predatori crescono quando le prede sono
molte e le prede diminuiscono quando i predatori sono molti. Oggi sono note come
equazioni di Lotka-Volterra, perché alle stesse equazioni era arrivato prima di
lui Alfred Lotka, partendo dallo studio delle reazioni chimiche oscillanti.

Le equazioni rispondevano al quesito di D'Ancona, ma la loro conseguenza più
importante è un'altra: [le due popolazioni non si fermano mai su un valore di
equilibrio, e continuano a girarvi attorno all'infinito]{.pt-matita}. Se si
riportano gli anni su un piano, con le prede in orizzontale e i predatori in
verticale, i punti disegnano un anello chiuso, che ripassa sempre dal punto di
partenza. Ciascuna popolazione insegue l'altra, e l'altra nel frattempo si è
spostata. Le stesse orbite ricompariranno, sotto altro nome, nel gioco di
sasso, carta e forbici.

Le topologie, i costi e i protocolli sono modi di *progettare* il
coordinamento: stabiliscono chi parla con chi, con quali messaggi e con quale
regola di decisione. Il coordinamento, però, può anche non essere progettato da
nessuno: allora gli agenti devono impararlo per tentativi e ricompense, come il
bambino in bicicletta del
{doc}`capitolo sul reinforcement learning </ReinforcementLearning/mdp-valore>`.
Quando più agenti imparano insieme, la prima conseguenza è che le garanzie di
convergenza viste in quel capitolo non valgono più.

## Non stazionarietà: il terreno si muove sotto i piedi

Il reinforcement learning classico si fonda su un'ipotesi precisa: l'ambiente è
un processo decisionale di Markov **stazionario**, cioè la transizione $P(s'
\mid s, a)$ e la ricompensa $r(s, a)$ non cambiano nel tempo. In altri termini,
le regole del mondo sono fisse (la stessa mossa nella stessa situazione segue
sempre la stessa legge di transizione), e sono fissi anche i premi (la stessa
azione nella stessa situazione riceve sempre, in media, lo stesso premio).
Sotto questa ipotesi si dimostra che il Q-learning tabellare converge al valore
ottimo, e quindi a una strategia ottima, purché ogni mossa venga provata
abbastanza spesso in ogni situazione. [Se l'ambiente cambia mentre l'agente
impara, la dimostrazione non vale più]{.pt-matita}.

`````{tab} Elementare

Per andare al lavoro hai due strade: il viale grande oppure una scorciatoia fra
le case. Provi la scorciatoia per un mese intero, annoti i tempi e scopri che
ti fa risparmiare dieci minuti. Non è un'impressione: l'hai misurato trenta
volte.

Il mese dopo la stessa scorciatoia ti fa risparmiare cinque minuti, il terzo
mese nessuno, e il quarto ci metti più tempo che sul viale. La strada non è
cambiata, non ci sono lavori in corso e la sfortuna non c'entra: anche gli
altri automobilisti hanno un navigatore, e hanno imparato la stessa cosa che
avevi imparato tu. Quando eri l'unico a saperlo la scorciatoia era vuota;
adesso che lo sanno tutti, sulla scorciatoia c'è la coda.

Hai misurato bene e hai fatto trenta prove, eppure il risultato non vale più.
Un agente che impara da solo può fidarsi di ciò che ha misurato ieri, perché il
mondo di ieri è uguale a quello di oggi. Quando anche gli altri imparano, la
misura di ieri descrive un mondo che non esiste più, perché quel mondo è fatto
in buona parte proprio degli altri, e gli altri sono cambiati.

`````

`````{tab} Superiore

Il quadro formale è il gioco stocastico definito nell’{doc}`apertura del
capitolo <overview>`, con $N$ agenti, uno spazio di stati $\mathcal{S}$, uno
spazio di azioni per ciascun agente, una transizione $P(s' \mid s, a)$ che
dipende dall'azione congiunta $a = (a^1, \dots, a^N)$ e una ricompensa $r^i$
per ciascun agente. Dal punto di vista del solo agente $i$, il processo
osservato ha transizione

$$
P^i_t(s' \mid s, a^i) \;=\; \sum_{a^{-i}}
\Big(\textstyle\prod_{j \ne i} \pi^j_t(a^j \mid s)\Big)\, P(s' \mid s, a),
$$

dove $a^{-i}$ è l'azione congiunta di tutti gli agenti tranne $i$, $\pi^j_t$ è
la policy dell'agente $j$ al passo di addestramento $t$ e $a = (a^i, a^{-i})$.
La transizione vera $P$ è fissa, quella indotta $P^i_t$ no, come indica il
pedice: cambia ogni volta che gli altri agenti aggiornano i propri
parametri. Di conseguenza l'agente $i$ non si trova in un MDP. Rispetto al suo
stato la proprietà di Markov non vale, perché per prevedere $s'$ non bastano
$(s, a^i)$: servirebbe sapere anche a che punto dell'addestramento si trovano
gli altri.

Con la proprietà di Markov cade anche la garanzia di convergenza del Q-learning
tabellare. La dimostrazione tratta l'algoritmo come un'approssimazione
stocastica di un operatore di Bellman fisso: l'operatore è una contrazione di
fattore $\gamma$ con un unico punto fisso, e l'iterazione converge da qualunque
inizializzazione, purché ogni coppia stato-azione sia visitata infinite volte e
i passi soddisfino le condizioni di Robbins-Monro. Se $P^i_t$ varia,
l'operatore cambia a ogni passo, e con esso si sposta il punto fisso che
l'iterazione insegue. In pratica la stessa coppia $(s, a^i)$ restituisce
ritorni diversi non soltanto per la stocasticità di $P$, ma anche perché
l'avversario di oggi non è quello di ieri; e il campione estratto dal buffer di
*experience replay* descrive una partita che non si sta più giocando. Il
capitolo sul deep reinforcement learning aveva già elencato le fragilità di
quella famiglia di algoritmi (campioni correlati, bersaglio mobile, la *deadly
triad*). Il caso multi-agente le aggrava tutte, perché il bersaglio si muove
per una ragione in più.

`````

A questa difficoltà se ne aggiunge una seconda, inevitabile nei sistemi reali:
quasi mai un agente vede lo stato globale. Ad esempio, il difensore non vede
l'attaccante alle sue spalle, il drone non vede l'altro lato del capannone,
l'agente che scrive il codice non vede la conversazione dell'agente che ha
letto la specifica. Ciascuno decide sulla base di un'osservazione parziale e
deve dedurre il resto, compreso ciò che gli altri stanno per fare.

`````{tab} Elementare

Una squadra di soccorso entra senza radio in un capannone pieno di fumo.
Ciascun soccorritore vede tre metri davanti a sé e nient'altro, e non può
chiedere niente a nessuno. Tutto ciò che la squadra farà va deciso prima di
entrare, sotto forma di un piano completo: non «vai a destra», ma «se davanti
a te vedi una porta chiusa vai a destra, se vedi una scala scendi, se non vedi
niente prosegui», per ogni cosa che ciascuno potrebbe trovarsi davanti.

Contiamo quanti piani diversi si potrebbero scrivere nel caso più piccolo che si
possa immaginare: due soccorritori, due sole cose che ciascuno può vedere, due
sole cose che può fare e tre passi in tutto.

Il piano di un soccorritore deve dire che cosa fare al primo passo, e lì il
caso è uno solo, perché non ha ancora visto niente. Al secondo passo deve dire
che cosa fare per ciascuna delle due cose che può aver visto, e i casi sono
due. Al terzo deve prevedere ogni combinazione di due osservazioni di fila,
cioè le due del primo passo per le due del secondo, e i casi sono quattro. Uno
più due più quattro fa sette decisioni in tutto, e ciascuna è una scelta fra
due azioni: per contare i piani bisogna moltiplicare il due per sé stesso sette
volte, e si ottengono 128 piani diversi. Per due soccorritori insieme le coppie
di piani sono 128 per 128, cioè 16.384.

Il numero può sembrare piccolo, ma cresce molto in fretta con i passi.
Portiamoli da tre a cinque: le decisioni per soccorritore diventano uno più due
più quattro più otto più sedici, cioè trentuno. Il due va quindi moltiplicato
per sé stesso trentuno volte, e i piani per una persona sola sono poco più di
due miliardi. Le coppie da confrontare sono due miliardi per due miliardi, cioè
oltre quattro miliardi di miliardi, e il caso è ancora minimo: due
soccorritori, due cose da vedere, due da fare, cinque passi.

Provarli tutti, dunque, è impossibile, e un computer più veloce non
cambierebbe le cose. I teorici della complessità hanno dimostrato che per questo
problema non esiste un modo di trovare la soluzione esatta in tempo utile, e
che non basta nemmeno accontentarsi di una risposta approssimata con la
garanzia di sbagliare poco, perché anche quella resta fuori portata
{cite}`oliehoek2016concise`. Non resta che ripiegare su risposte approssimate
senza garanzia.

`````

`````{tab} Superiore

Il modello che riunisce le due difficoltà (più agenti che imparano, ciascuno
con un'osservazione parziale, e una ricompensa comune) è il **Dec-POMDP**,
definito dalla tupla $(N, \mathcal{S}, \{\mathcal{A}^i\}, P, R, \{\Omega^i\},
O, \gamma)$. I suoi elementi sono gli agenti, gli stati, le azioni di ciascuno,
la transizione $P(s' \mid s, a)$ sull'azione congiunta, una ricompensa unica
$R(s,a)$ per tutta la squadra, gli insiemi di osservazioni $\Omega^i$ e la
funzione $O(o \mid a, s')$, che dà la probabilità di ricevere le osservazioni
$o = (o^1, \dots, o^N)$ {cite}`oliehoek2016concise`; $\gamma$ è il solito
fattore di sconto. La policy dell'agente $i$ non è una funzione dello stato, ma
della sua storia di osservazioni, $\pi^i(a^i \mid \bar{o}^i)$, perché nessuna
osservazione locale è markoviana. Il modello, inoltre, non prevede alcun canale
di comunicazione esplicito: gli agenti si influenzano solo in modo implicito,
con azioni che cambiano lo stato e quindi le osservazioni altrui, e il
coordinamento deve essere interamente contenuto nelle policy fissate in
anticipo. La comunicazione esplicita richiede un'estensione, il Dec-POMDP-Com,
in cui i messaggi sono azioni con un costo.

La generalità del modello rende il problema molto difficile, e lo si vede già
contando le policy. Una policy deterministica dell'agente $i$ a orizzonte $h$
assegna un'azione a ogni storia di osservazioni di lunghezza $0, \dots, h-1$; le
storie sono $(|\Omega^i|^h - 1)/(|\Omega^i| - 1)$, e le policy sono quindi
$|\mathcal{A}^i|^{(|\Omega^i|^h - 1)/(|\Omega^i| - 1)}$. Il numero dei profili
congiunti è il prodotto di questi numeri su $i$: cresce in modo doppiamente
esponenziale in $h$ ed esponenziale in $N$. Con due agenti,
$|\mathcal{A}^i| = |\Omega^i| = 2$ e $h = 5$ si ottengono
$2^{62} \approx 4{,}6 \cdot 10^{18}$ profili.

Questa cifra non esagera la difficoltà: risolvere esattamente un Dec-POMDP a
orizzonte finito è un problema **NEXP-completo**, già con due soli agenti. Per
confronto, lo stesso problema è P-completo per un MDP e PSPACE-completo per un
POMDP: partendo dall'MDP si sale di un gradino con l'osservazione parziale e di
un altro con la decentralizzazione. A differenza di quanto accade con NP, qui
non interviene alcuna congettura: dal teorema di gerarchia temporale segue
$\mathrm{P} \subsetneq \mathrm{NEXP}$, quindi un problema NEXP-completo non può
appartenere a P, ed è dimostrato che un algoritmo polinomiale esatto non
esiste. Né basta accontentarsi di un'approssimazione: anche calcolare una
soluzione entro un errore assoluto fissato resta NEXP-difficile
{cite}`oliehoek2016concise`.

`````

Un Dec-POMDP (il problema di più agenti che decidono ciascuno in base alla
propria osservazione parziale, con una ricompensa comune), quindi, si risolve
esattamente soltanto nei casi più piccoli. I metodi principali (la baseline
controfattuale, l'addestramento centralizzato, la fattorizzazione del valore,
il self-play) lo approssimano ciascuno in un modo diverso, e di ciascuno va
dichiarata l'ipotesi su cui si fonda.

## Chi è stato bravo?

Il problema dell'assegnazione del merito (*credit assignment*) si pone già nel
reinforcement learning con un agente solo, ma in un'altra forma. Lì il problema
è temporale: il
premio arriva alla fine della partita, e bisogna capire quale mossa se lo sia
guadagnato. La prima risposta consiste nel distribuire il premio all'indietro
sulle mosse della partita, dando meno peso a quelle più lontane nel tempo (lo
sconto $\gamma$).

La risposta è stata poi raffinata nell'architettura **attore-critico** della
{doc}`sezione sui gradienti di
policy </DeepReinforcementLearning/policy-gradient>`. L'attore è la policy che
sceglie le mosse; il critico stima quanto valga la situazione $s$ in cui ci si
trova, cioè il valore $V(s)$. Il critico non sceglie niente e fa da termine di
paragone: l'attore viene così corretto in base al *vantaggio* («hai preso due
in più di quanto ci si aspettasse») e non in base al ritorno grezzo («hai preso
otto»).

Con più agenti, all'assegnazione del merito nel tempo se ne aggiunge una **fra
compagni**, e la domanda diventa un'altra: la squadra ha vinto, ma chi è stato
bravo?

`````{tab} Elementare

Il lavoro di gruppo a scuola, quando il voto è uno solo per tutti, pone la
stessa domanda. Cinque studenti scrivono insieme una relazione e prendono otto,
e ognuno dei cinque porta a casa lo stesso otto: chi ha scritto metà del testo,
chi ha corretto le note e chi ha mandato tre messaggi e poi è sparito.

Per un agente che impara, lo stesso otto arriva dopo ogni sua azione. L'agente
sparito registra «quello che ho fatto ha fruttato otto», ma lo registra
qualunque cosa abbia fatto: stare fermo, scrivere una riga a caso, andarsene.
Un voto uguale per tutte le azioni non insegna niente, come quello di un
professore che dà otto a chiunque. L'agente non impara a essere pigro:
semplicemente non impara nulla.

L'altra metà del problema riguarda chi lavora sul serio. Chi ha scritto metà
del testo vorrebbe capire quali delle sue scelte hanno alzato il voto, ma il
voto dipende anche dal merito (o dalla colpa) degli altri quattro, che nel
frattempo stanno cambiando a loro volta. Il suo contributo c'è, ma è coperto
dal rumore di ciò che fanno i compagni, e più i compagni sono numerosi, meno si
distingue.

`````

`````{tab} Superiore

Con una ricompensa comune, $r^i = r$ per ogni $i$, il gradiente di policy
dell'agente $i$ è

$$
\nabla_{\theta^i} J \;=\; \mathbb{E}\Big[\textstyle\sum_t
\nabla_{\theta^i} \log \pi^i_{\theta^i}(a^i_t \mid o^i_t)\; G_t\Big],
$$

dove $\theta^i$ sono i parametri dell'agente $i$, $\pi^i_{\theta^i}$ la sua
policy, $o^i_t$ la sua osservazione al passo $t$ (per brevità la policy dipende
qui da questa sola, e non da tutta la storia $\bar{o}^i$) e $G_t$ il ritorno
scontato della squadra. Il fattore di sinistra riguarda soltanto $i$, quello di
destra riguarda tutti: l'aggiornamento dei parametri di $i$ viene moltiplicato
per un numero a cui hanno contribuito anche gli altri $N-1$ agenti.

Quantifichiamo l'effetto su un modello dichiaratamente di comodo: lo stimatore
così com'è, senza alcuna baseline, e un ritorno che si scompone in contributi
indipendenti $G = \sum_j g^j$, con $\mathrm{Var}(g^j) = \sigma^2$ per ogni $j$.
Il segnale che interessa all'agente $i$ è $g^i$, mentre il rumore che lo
disturba è la somma dei contributi degli altri, di varianza $(N-1)\sigma^2$. Il
rapporto segnale-rumore, misurato in deviazioni standard, vale

$$
\frac{\sigma}{\sigma\sqrt{N-1}} \;=\; \frac{1}{\sqrt{N-1}}
$$

Il fattore $\nabla_{\theta^i}\log\pi^i$ moltiplica allo stesso modo il termine
utile e il resto, e nel rapporto si semplifica. Se i contributi dei compagni
hanno media zero e non dipendono dalle mosse di $i$, la parte che portano nel
gradiente ha media zero e varianza
$(N-1)\,\sigma^2\,\mathbb{E}\|\nabla_{\theta^i}\log\pi^i\|^2$. Sotto queste
ipotesi, dunque, il rapporto è inversamente proporzionale alla radice del
numero di compagni: con nove compagni (dieci agenti in tutto) il segnale utile
vale un terzo del rumore che lo copre, e con cento compagni un decimo.

Il modello additivo è il caso *facile*, quello in cui il merito sarebbe in
linea di principio separabile. Già in questo caso lo stimatore ingenuo è
sommerso dal rumore, e nei casi in cui i contributi si intrecciano la
situazione non migliora. È il fenomeno del **passeggero a scrocco** (*free
rider*) in forma di gradiente. Nessuno bara, ma l'informazione che
distinguerebbe il contributo utile da quello passivo non arriva a
destinazione.

Contro questo rumore esiste un rimedio parziale ma diretto, la **baseline
controfattuale**. Invece di moltiplicare il gradiente per il ritorno di tutti,
si sottrae al valore dell'azione congiunta quello che la squadra avrebbe
ottenuto in media se $i$ avesse estratto di nuovo la propria mossa dalla sua
policy, lasciando fisse le mosse degli altri:

$$
A^i\big(s, a^1,\dots,a^N\big) \;=\; Q\big(s, a^1,\dots,a^N\big)
\;-\; \sum_{b}\pi^i\big(b \mid \bar{o}^i\big)\,
Q\big(s, (a^{-i}, b)\big),
$$

dove $s$ è lo stato globale, disponibile solo in addestramento, $a^{-i}$ sono
le azioni di tutti tranne $i$, $\bar{o}^i$ è la storia locale di $i$ e la somma
corre sulle sue azioni possibili $b$. È l'idea di COMA
{cite}`foerster2018counterfactual`, che trasporta il vantaggio dell'architettura
attore-critico dall'asse temporale a quello strutturale.

Il beneficio è più limitato di quanto la formula lasci credere. Il termine
sottratto non dipende da $a^i$, quindi è una baseline legittima, che non altera
il valore atteso del gradiente, e rimuove la parte del ritorno che $i$
otterrebbe comunque, cioè il rumore quantificato poco fa. In generale, però,
$A^i$ resta una funzione anche delle azioni $a^{-i}$, perché il valore
congiunto non si scompone: soltanto nel modello additivo di comodo la
differenza si riduce al solo $g^i$, misurato rispetto alla sua media. In
definitiva la baseline controfattuale non introduce distorsione nel gradiente e
di solito ne riduce la varianza, ma non isola il contributo di $i$.

`````

La contromisura più ovvia, dare a ciascun agente un premio proprio, sposta
il problema invece di risolverlo. I premi individuali scritti a mano, infatti,
espongono al *reward hacking* descritto nella {doc}`sezione su esplorazione e
ricompensa </DeepReinforcementLearning/esplorazione-e-ricompensa>`: l'agente
trova il modo di far salire il proprio punteggio senza fare ciò per cui il
punteggio era stato pensato, e inseguendo il proprio numero può danneggiare la
squadra in perfetta buona fede.

La strada che ha funzionato è quella opposta: [tenere un premio solo per la
squadra e ricavarne il merito di ciascuno, invece di stabilirlo in
anticipo]{.pt-matita}. Le vie per farlo sono due.

La prima misura il merito **per differenza**: confronta il risultato effettivo
con quello che si sarebbe ottenuto in media se un membro della squadra, al
posto della mossa che ha fatto, ne avesse fatta una a caso fra quelle che fa di
solito, e tutti gli altri avessero giocato come hanno giocato. Per un lavoro di
gruppo con un voto solo, equivale a chiedersi che voto avrebbe preso in media
lo stesso lavoro se uno dei membri avesse scritto la sua parte come gli capita
di solito, mentre gli altri scrivevano la loro come l'hanno scritta. Le
ricompense di questo tipo si chiamano *difference rewards* e le hanno proposte
David Wolpert e Kagan Tumer, sia con la media sia con una sola mossa di
confronto fissata in anticipo, prima che il metodo COMA le portasse dentro
l'architettura attore-critico. Il rumore dovuto ai compagni si abbassa; il
merito del singolo, però, non viene isolato, perché il risultato effettivo
dipende comunque anche dalle scelte dei compagni.

La seconda via consiste nell'imparare a **scomporre il risultato**, cioè a
stimare il contributo di ciascuno partendo dal solo premio di squadra, e porta
con sé anche un modo di addestrare gli agenti insieme per poi farli giocare in
modo indipendente. È lo stesso problema che la {doc}`sezione sulle topologie
<topologie>` aveva lasciato aperto, cioè attribuire una colpa lungo un
organigramma. La differenza è che qui il merito si può ricostruire, perché c'è
un punteggio, e il suo valore medio si può derivare: si può calcolare di quanto
cambierebbe modificando ciascun parametro. Nell'organigramma, invece, la catena
era fatta di riassunti in linguaggio naturale, e nessuno di questi metodi vi si
può trasferire.

## Addestramento centralizzato, esecuzione decentralizzata

Gli agenti di questi metodi imparano dentro un simulatore, un mondo
artificiale costruito al computer, in cui la stessa situazione si può rigiocare
mille volte senza causare danni. Poiché il simulatore è nostro, durante
l'addestramento possiamo ispezionarlo a piacimento e vedere la situazione
completa, le mosse di tutti, perfino informazioni che nessun agente potrà mai
osservare. Usarle è legittimo, perché il simulatore le mette a disposizione, e
questa disponibilità è un'ipotesi esplicita del metodo. In partita, però,
ciascun agente ha soltanto la propria osservazione.

Il principio che ne discende si chiama **CTDE**, addestramento centralizzato ed
esecuzione decentralizzata (*centralized training, decentralized execution*), e
la sua regola fondamentale è che [l'informazione privilegiata si usa soltanto
nelle parti del sistema che in partita non serviranno]{.pt-matita}. In pratica
il critico serve ad addestrare l'attore, e poi viene scartato. Alla fine
dell'addestramento deve restare una sola cosa, la regola con cui ciascun agente
sceglie la propria azione a partire dalla propria osservazione, e soltanto da
quella. Se restasse un componente che ha bisogno di sapere anche che cosa
vedono gli altri, in partita non potrebbe funzionare.

`````{tab} Elementare

Nel calcio succede la stessa cosa. In allenamento l'allenatore ha la ripresa
dall'alto, vede tutti e ventidue i giocatori insieme e può dire al terzino:
«quel passaggio era sbagliato, il tuo compagno stava arrivando alle tue
spalle». La domenica il terzino ha soltanto i suoi occhi, e l'allenatore resta
a bordo campo. Nessuno lo trova scorretto: la ripresa dall'alto serviva
*prima* della partita.

Il primo metodo, che nei lavori di ricerca si chiama MADDPG, funziona così. Ogni
agente è formato da due parti. L'attore è il giocatore in campo, che guarda
solo la propria zona e decide; il critico, cioè chi dà i voti, è il suo
allenatore, che è presente solo in allenamento e ha la ripresa: la situazione
completa e la mossa di ciascuno. Quando giudica un passaggio sa già
dove stava correndo il compagno, e per questo il suo voto non perde valore
appena il compagno cambia abitudini: il terreno sotto i piedi si muove molto
meno.

Un terreno che si muove molto meno, però, non è un terreno fermo. Il voto
riguarda come va a finire l'azione, e questo dipende da come giocheranno gli
altri da quel momento in poi: se il centravanti impara a smarcarsi, lo stesso
identico passaggio merita un voto più alto. Il metodo basta a far funzionare
l'addestramento in pratica, ma non a garantirne il successo.

La ripresa dall'alto ha poi un limite legato al numero dei giocatori. Il critico
deve farsi un'idea di ogni combinazione di azioni, e le combinazioni si
moltiplicano a ogni giocatore in più: con una squadra di calcio ci si riesce,
ma con mille droni non c'è stagione abbastanza lunga per vederle tutte.

Il secondo metodo, che si chiama QMIX, serve quando il premio è uno solo per
tutta la squadra, il risultato della partita. L'allenatore impara a dare un
voto a ogni giocatore, calcolato soltanto su ciò che quel giocatore vede, come
una pagella del lunedì. Impara inoltre una regola per comporre le pagelle nel
voto di squadra, con un vincolo che sembra innocuo: se sale la pagella di un
giocatore, il voto di squadra non può scendere. Grazie a questo vincolo, la
domenica nessuno ha bisogno di consultarsi: ciascuno fa la mossa che alza la
propria pagella, e così porta al massimo anche il voto di squadra. Non è l'unica
regola che lo permette, ma è quella che si impara più facilmente.

Il vincolo ha un limite, che si può mostrare con quattro numeri. Due giocatori
devono salire insieme sulla stessa fascia, e ciascuno sceglie per conto suo se
salire a destra (A) o a sinistra (B). Il punteggio di squadra è dato da questa
tabella:

|  | l'altro fa A | l'altro fa B |
|:--|:--:|:--:|
| **io faccio A** | 2 | 0 |
| **io faccio B** | 0 | 1 |

La soluzione migliore è che salgano tutti e due a destra, e vale due. Ora prova
a dare le pagelle. Se la pagella del primo dice che A è meglio di B, il vincolo
pretende che, qualunque cosa faccia il secondo, spostare il primo da B ad A non
faccia scendere il punteggio di squadra. Ma quando il secondo sceglie B la
tabella dice il contrario: «io A, l'altro B» vale zero e «io B, l'altro B»
vale uno. Lo stesso accade, scambiando i ruoli, se è il secondo a preferire
A. Resta il caso in cui tutti e due preferiscono B, e allora il vincolo pretende
che «B, B» valga almeno quanto «A, A»: ma uno è meno di due, e la richiesta è di
nuovo falsa. In qualunque modo si diano le pagelle, la tabella non si può
ricostruire esattamente.

È il caso in cui bisogna accordarsi su una convenzione, tutti a destra o tutti a
sinistra, e la mossa giusta per ciascuno dipende da quella dell'altro. Il
ragionamento appena fatto dice soltanto che con questo metodo il punteggio non
si può riprodurre esattamente: QMIX può comunque avvicinarsi, e non è detto che
i due giocatori finiscano per scegliere male, ma sono questi i giochi in cui il
metodo rischia di sbagliare.

`````

`````{tab} Superiore

**MADDPG** {cite}`lowe2017multi` è la realizzazione canonica del principio.
Ogni agente $i$ ha un attore deterministico $\mu^i_{\theta^i}(o^i)$, che riceve
soltanto la propria osservazione, e un critico

$$
Q^i_{\phi^i}\big(x,\, a^1, \dots, a^N\big),
$$

dove $x$ raccoglie l'informazione di stato disponibile in addestramento (nel
caso più semplice, la concatenazione delle osservazioni di tutti) e
$a^1, \dots, a^N$ sono le azioni di tutti gli agenti. L'attore è
decentralizzato, il critico è centralizzato e viene scartato alla fine
dell'addestramento. L'attore si aggiorna con il gradiente deterministico
calcolato sul critico centralizzato,

$$
\nabla_{\theta^i} J(\mu^i) \;=\; \mathbb{E}_{x, a \sim \mathcal{D}}\Big[
\nabla_{\theta^i}\mu^i_{\theta^i}(o^i)\;
\nabla_{a^i} Q^i_{\phi^i}(x, a^1, \dots, a^N)\big|_{a^i = \mu^i(o^i)}\Big],
$$

e il critico minimizza, rispetto ai propri parametri $\phi^i$, l'errore
quadratico $\big(Q^i_{\phi^i}(x, a^1, \dots, a^N) - y^i\big)^2$ fra la propria
stima e il bersaglio

$$
y^i \;=\; r^i + \gamma\, Q'^{\,i}\big(x', a'^1, \dots, a'^N\big)
\big|_{a'^j = \mu'^j(o'^j)},
$$

dove $\mathcal{D}$ è il buffer delle transizioni già giocate, $x'$ e $o'^j$ sono
lo stato e le osservazioni al passo successivo, e $Q'$ e $\mu'$ sono le reti
target, copie dei parametri aggiornate con un ritardo
{cite}`lowe2017multi`. Nel bersaglio compaiono le policy di tutti gli agenti,
ed è da qui che entra la non stazionarietà residua.

Il motivo per cui questa costruzione attenua la non stazionarietà si esprime
con un'uguaglianza:

$$
P\big(s' \mid s, a^1, \dots, a^N, \pi^1, \dots, \pi^N\big)
\;=\; P\big(s' \mid s, a^1, \dots, a^N\big),
$$

cioè, se si condiziona alle azioni di tutti, la transizione non dipende più
dalle policy, e quindi non cambia quando le policy cambiano. La non
stazionarietà colpirebbe invece un critico decentralizzato, che vede solo $a^i$
e dovrebbe marginalizzare sulle altre azioni usando le policy correnti.

Questa uguaglianza afferma meno di quanto sembri, ed è facile trarne una
conclusione sbagliata. Stazionario per costruzione è il nucleo di transizione
condizionato all'azione congiunta; il critico, invece, deve stimare
$Q^i(x, a^1, \dots, a^N)$, che è un valore atteso lungo la traiettoria futura,
e quella traiettoria è generata dalle policy $\pi^{-i}$ dal passo successivo in
poi. Se si tengono $P$ e $r$ identiche e si cambia soltanto la policy
dell'avversario, il valore da stimare cambia a parità di ingresso. Per
verificarlo basta scrivere un passo della ricorsione: il valore atteso a partire
dallo stato successivo è una media sulle azioni che gli altri giocheranno in
quello stato, pesate con le loro policy correnti, e sono proprio queste policy
a cambiare. La transizione resta ferma, ma il bersaglio si sposta.

Nel lavoro originale MADDPG affianca al critico centralizzato gli *ensemble* di
policy: ogni agente allena $K$ sotto-policy e a ogni episodio ne estrae una a
caso, in modo che gli altri non possano adattarsi a un solo avversario. È una
contromisura esplicita alla non stazionarietà residua, e non servirebbe se
questa fosse stata eliminata «per costruzione». Le reti target, invece, non
provano nulla né in un senso né nell'altro: MADDPG le eredita da DDPG, dove
esistono già con un agente solo, perché anche lì il bersaglio $r + \gamma\,Q'$
verrebbe altrimenti calcolato con la stessa rete che si sta aggiornando.

Le garanzie di convergenza del reinforcement learning a un agente solo, quindi,
non valgono nemmeno qui, anche se è facile crederle ripristinate. Il Q-learning
converge perché itera un operatore di Bellman fisso; qui l'operatore si sposta
insieme alle policy altrui, e per gli algoritmi CTDE una dimostrazione analoga
non esiste. Che questi algoritmi funzionino in pratica è un'affermazione
diversa, e va tenuta distinta.

Il metodo ha due limiti. Il primo riguarda la scala: l'ingresso del critico
cresce linearmente in $N$, ma lo spazio delle azioni congiunte da coprire cresce
come $|\mathcal{A}|^N$, e con esso il numero di campioni necessari. È questo il
vero limite di scala del metodo, e la dimensione dell'ingresso non lo rivela.
Il secondo limite è che serve un critico per agente non appena le ricompense
non coincidono, cioè in ogni scenario competitivo o misto.

Il termine di paragone dell'intera famiglia è l’**independent Q-learning**
{cite}`tan1993multi`: ogni agente esegue il Q-learning sulla propria
$Q^i(\bar{o}^i, a^i)$ e tratta gli altri come parte dell'ambiente, ignorando
così la non stazionarietà di $P^i_t$. Il metodo non ha garanzie, eppure resta
una base di confronto sorprendentemente robusta, e il lavoro su QMIX lo usa
proprio in questo ruolo. Un passo più avanti si colloca **VDN**
{cite}`sunehag2018value`, che apprende le $Q^i$ dalla sola ricompensa di
squadra imponendo $Q_{tot} = \sum_i Q^i$: la somma rende banale il calcolo
dell'argmax congiunto, ma restringe la classe delle funzioni rappresentabili a
quelle additive.

**QMIX** {cite}`rashid2018qmix` allarga questa classe e affronta così, nel caso
puramente cooperativo, anche l'assegnazione strutturale del merito. Ogni agente
stima un'utilità $Q^i(\bar{o}^i, a^i)$ sulla sola storia locale, e una rete di
miscelazione compone le utilità nel valore di squadra $Q_{tot}$ sotto il
vincolo

$$
\frac{\partial Q_{tot}}{\partial Q^i} \;\ge\; 0 \qquad \forall i,
$$

cioè $Q_{tot}$ è monotona non decrescente in ciascuna utilità individuale. In
pratica i pesi della rete di miscelazione sono vincolati a essere non negativi,
e li genera una *hypernetwork* che riceve lo stato globale $s$, disponibile solo
in addestramento. La monotonia è una condizione sufficiente, ma non necessaria,
per decentralizzare l'esecuzione, come osserva lo stesso lavoro: la classe delle
$Q_{tot}$ il cui argmax si decompone è più ampia, e altri metodi la coprono
meglio, pur essendo più difficili da addestrare. Che la monotonia basti si
vede dal fatto che implica

$$
\arg\max_{a} Q_{tot}(\bar{o}, a) \;=\;
\Big(\arg\max_{a^1} Q^1(\bar{o}^1, a^1), \;\dots,\;
\arg\max_{a^N} Q^N(\bar{o}^N, a^N)\Big),
$$

dove $a = (a^1, \dots, a^N)$ è l'azione congiunta. Massimizzare individualmente
equivale quindi a massimizzare globalmente, e il $\max$ sull'azione congiunta,
che richiederebbe $|\mathcal{A}|^N$ valutazioni, si calcola in $N|\mathcal{A}|$
operazioni: in esecuzione nessun agente deve consultare gli altri. La proprietà
espressa da questa uguaglianza ha preso il nome di IGM (*Individual-Global-Max*)
in QTRAN, uno degli altri metodi appena citati, dove additività e monotonia
compaiono come due sue condizioni sufficienti {cite}`son2019qtran`.

Il vincolo impedisce di rappresentare esattamente certi valori, ma non
impedisce di per sé di scegliere l'azione migliore. Per dimostrare la prima
parte basta un gioco a due agenti con due azioni ciascuno. Poniamo
$Q_{tot}(A,A)=2$, $Q_{tot}(A,B)=Q_{tot}(B,A)=0$, $Q_{tot}(B,B)=1$, e
supponiamo che esista una $f$ monotona con
$Q_{tot}(a^1,a^2) = f\big(Q^1(a^1), Q^2(a^2)\big)$. Se
$Q^1(A) \ge Q^1(B)$, la monotonia nel primo argomento dà
$Q_{tot}(A,B) \ge Q_{tot}(B,B)$, cioè $0 \ge 1$, che è falso; quindi
$Q^1(A) < Q^1(B)$. Per simmetria vale anche $Q^2(A) < Q^2(B)$. Ma allora la
monotonia nei due argomenti insieme dà $Q_{tot}(A,A) \le Q_{tot}(B,B)$, cioè
$2 \le 1$, di nuovo falso. Nessuna $f$ monotona rappresenta dunque quella
matrice.

Il lavoro originale giunge alla stessa conclusione: una funzione valore in cui
la mossa migliore di un agente dipende dalle mosse degli altri allo stesso passo
non si fattorizza in modo appropriato, e QMIX non la può rappresentare
perfettamente (*cannot be represented perfectly*, scrivono gli autori), anche se
la approssima meglio di VDN {cite}`rashid2018qmix`. Il coordinamento su una
convenzione comune ne è l'esempio tipico. Il risultato, però, afferma soltanto
che la miscelazione monotona non riproduce quel valore, non che l'argmax
decomposto scelga male. Se scelga male dipende da quale approssimazione
monotona trovi l'addestramento, e il risultato non lo stabilisce; per questo
avvicinarsi di più a quel valore, pur senza riprodurlo, è comunque utile.

`````

Esiste anche un terzo approccio, che interessa più come lezione di metodo che
come tecnica. **MAPPO** {cite}`yu2022surprising`, cioè PPO multi-agente, non
introduce nulla di nuovo. Riprende PPO (*proximal policy optimization*),
l'algoritmo dei {doc}`gradienti di
policy </DeepReinforcementLearning/policy-gradient>` che a ogni aggiornamento
impedisce a un agente di cambiare troppo il proprio modo di giocare. A ciascun
agente lascia il proprio attore, che vede solo la propria parte dell'ambiente,
e affianca agli attori un unico critico per tutta la squadra, che in
addestramento vede tutto. Il titolo del lavoro dichiara la sorpresa: un metodo
semplice, con gli iperparametri ben regolati, regge il confronto con
architetture costruite appositamente per il caso multi-agente. La messa a punto
è fatta di accorgimenti ordinari: riportare i punteggi su una scala comune, non
riutilizzare troppe volte gli stessi dati prima di scartarli, aggiornare la
policy poco alla volta. Il risultato va letto insieme alla regola prudente
della {doc}`sezione sul costo del coordinamento
<costo-del-coordinamento>`: prima di concludere che serva il metodo complicato,
si misura fin dove arriva quello semplice, messo a punto con cura.

## Self-play e curriculum

Il programma di dama di Arthur Samuel, con cui si apre il {doc}`capitolo sul
machine learning </MachineLearning/overview>`, arrivò a giocare meglio del suo
autore, e il meccanismo che glielo permise è ancora quello di oggi. Il
programma valutava una posizione con una formula che sommava alcune
caratteristiche (quanti pezzi ho io, quanti ne ha l'avversario, chi controlla il
centro), ciascuna moltiplicata per un peso che ne indicava l'importanza. Per
addestrarlo Samuel ne teneva due copie, che chiamava alpha e beta (nomi senza
legami con la potatura alfa-beta della ricerca nei giochi).
Alpha correggeva i propri pesi dopo ogni mossa, e ogni tanto scartava le
caratteristiche che sembravano inutili, sostituendole con altre prese da una
lista di riserva; beta teneva la propria formula ferma per tutta la partita.

Così alpha cambia *durante* la partita, mentre beta, che resta fermo finché la
partita non è finita, è un avversario stabile contro cui misurarsi. Quando
alpha vinceva, la sua formula passava a beta e si ricominciava. Quando invece
perdeva, alpha riceveva un segno nero, e raggiunto un certo numero di segni neri
(di solito tre) la sua formula veniva alterata di proposito, azzerando il peso
della caratteristica più importante. Samuel spiega la ragione di questo guasto
provocato: se il programma si è fermato su un modo di giocare che sembra buono
soltanto perché non ne ha provati altri, l'unico modo di accorgersene è
costringerlo a cambiare. In tutto questo il programma non aveva un maestro:
giocava contro una versione di sé ferma un passo indietro.

Questa scala di avversari sempre più forti, in cui la formula vincente di alpha
passa a beta e diventa l'avversario da battere all'iterazione successiva, si
chiama **curriculum**, nel senso in cui la parola indica un programma di studi:
una successione di esercizi ordinati dal più facile al più difficile, invece
del problema intero proposto subito. Yoshua Bengio e colleghi hanno studiato il
curriculum nel 2009 come tecnica di addestramento generale
{cite}`bengio2009curriculum`, misurandone l'effetto su compiti lontani dai
giochi: riconoscere forme geometriche e indovinare la parola successiva in un
testo.

Giocare contro copie di sé si chiama **self-play**, e il suo pregio principale è
il curriculum che si genera da solo, più che il risparmio di partite umane. Un
avversario troppo forte, infatti, non insegna niente (perdi comunque, e non sai
dove hai sbagliato); uno troppo debole nemmeno (vinci comunque, e qualunque cosa
tu faccia va bene). L'avversario che insegna è quello appena più
bravo di te, e deve cambiare man mano che migliori. Progettare a mano questa
scala, per un gioco complesso, è fuori portata: nessuno sa scrivere l'esercizio
giusto per un giocatore di Go di livello intermedio. [Nel self-play la scala non
si progetta, ma si ottiene per costruzione]{.pt-matita}, perché
l'avversario è sempre forte quanto te, dato che è una copia di te. Nessuno dei
due vince troppo spesso, e le partite restano informative, almeno finché «più
bravo» vuol dire qualcosa.

Questa linea porta ad AlphaGo {cite}`silver2016mastering`, già descritto nella
sezione {doc}`MCTS e AlphaGo </DeepReinforcementLearning/mcts-alphago>`. In
AlphaGo una rete sceglie la mossa. Viene addestrata prima sulle partite dei
giocatori umani e poi affinata con il gradiente di policy contro una versione
precedente di sé, estratta ogni volta a caso da un archivio anziché essere
sempre l'ultima: in questo modo la rete non si adatta alla sola policy corrente
(è il giro in tondo che si vedrà nel gioco di sasso, carta e forbici). Una
seconda rete stima chi sta vincendo, e si addestra proprio sulle partite
generate in questo modo. La ricerca ad albero Monte Carlo, che prima di
muovere esplora come potrebbe proseguire la partita, usa la seconda rete per
valutare le posizioni e la prima, nella versione addestrata sulle sole partite
umane, per proporre le mosse. L'anno successivo la stessa squadra elimina
anche il punto di partenza umano: AlphaGo Zero {cite}`silver2017mastering`
parte dalle sole regole del gioco e da pesi casuali, e tutto il suo
addestramento è self-play. È la prova più chiara che le partite umane
accelerano l'addestramento, ma non ne sono un ingrediente necessario.

## Quando la scala non esiste

Il self-play ingenuo, che consiste nell'allenarsi sempre contro l'ultima
versione di sé, funziona benissimo quando «essere più bravi» è una relazione
transitiva: se A batte B e B batte C, allora A batte C. In molti giochi questa
proprietà non vale, e allora l'idea stessa di una classifica lineare della
bravura non corrisponde a niente.

`````{tab} Elementare

Tutti conoscono il caso più piccolo: sasso, carta e forbici. Il sasso batte le
forbici, le forbici battono la carta, la carta batte il sasso. Chi è il più
forte? La domanda non ha risposta, e non perché manchino i dati: semplicemente,
il più forte non esiste.

Guarda che cosa succede se ti alleni contro l'ultima versione di te stesso.
Cominci giocando sasso. La versione 2 impara a batterlo e gioca carta; la
versione 3 impara a battere la carta e gioca forbici; la versione 4 impara a
battere le forbici e gioca sasso, cioè fa la stessa cosa della versione 1. Dopo
tre generazioni sei tornato al punto di partenza, e continuerai a girare in
tondo per sempre.

Se misuri i progressi nel modo consueto, guardando quanto spesso la versione
nuova batte quella precedente, vedi il cento per cento di vittorie a ogni
generazione, per sempre: una linea che resta in cima e non scende mai, il
grafico più rassicurante che esista. Se invece metti la versione nuova contro
quella di due generazioni prima, la nuova perde sempre, e contro l'insieme di
tutte le versioni passate in media non guadagna niente. Il progresso era
un'illusione ottica prodotta dal metro di misura.

`````

`````{tab} Superiore

Il fenomeno si chiama **non transitività**. Consideriamo un gioco simmetrico a
somma zero, la cui matrice di payoff $\mathbf{A}$ è antisimmetrica ($A_{ij} =
-A_{ji}$, il guadagno di chi gioca $i$ contro chi gioca $j$). La relazione «$i$
batte $j$» può contenere cicli, e quando li contiene non esiste alcuna funzione
$f$ a valori reali (nessun punteggio di tipo Elo) tale che $A_{ij} > 0 \iff
f(i) > f(j)$: un ordine totale semplicemente non esiste. Il grado di ciclicità
di un gioco si può misurare. Ogni matrice antisimmetrica si scompone in modo
ortogonale in una parte transitiva, $A_{ij} = r_i - r_j$ per un punteggio $r$
di tipo Elo, e in una parte ciclica, che nessun punteggio cattura
{cite}`balduzzi2018reevaluating`; la scomposizione si estende ai giochi con
infinite strategie {cite}`balduzzi2019openended`. Quanto più pesa la parte
ciclica, tanto più il self-play ingenuo rischia di ciclare; in
sasso-carta-forbici la parte transitiva è nulla.

In questa notazione il self-play ingenuo è l'iterazione della miglior risposta
alla strategia corrente: si sceglie l'indice
$i_{t+1} \in \arg\max_i (\mathbf{A}\,\boldsymbol{\pi}_t)_i$ e si pone
$\boldsymbol{\pi}_{t+1} = \mathbf{e}_{i_{t+1}}$, il versore della strategia pura
corrispondente. In un gioco ciclico l'orbita di questa iterazione è un ciclo. La
quantità che si sta massimizzando, il guadagno contro $\boldsymbol{\pi}_t$,
resta massima a ogni passo, mentre la quantità che interessa davvero resta al
valore peggiore: è la sfruttabilità
$\varepsilon(\boldsymbol{\pi}) = \max_i (\mathbf{A}\,\boldsymbol{\pi})_i$, cioè
quanto ricava contro $\boldsymbol{\pi}$ il miglior avversario possibile. In
sasso-carta-forbici una strategia pura, qualunque sia, ha $\varepsilon = 1$.
L'unico equilibrio è la miscela uniforme, che ha $\varepsilon = 0$: nessuna
strategia pura la realizza, e non è nemmeno il limite della successione appena
descritta, che resta sempre su un vertice. Ciò che converge è la
**frequenza empirica** di una successione di strategie pure, e su questa si
basa il rimedio della popolazione.

Il rimedio consiste nel cambiare avversario: non l'ultima versione, ma la
popolazione di tutte le versioni passate. La miglior risposta alla media
empirica delle versioni precedenti è il **gioco fittizio** (*fictitious play*)
di Brown. Julia Robinson ha dimostrato che in un gioco a due giocatori e a
somma zero la sua frequenza empirica converge a un equilibrio di Nash
{cite}`robinson1951iterative`, anche se lentamente. Fuori dalla somma zero la
convergenza può mancare: Shapley ne dà un controesempio con tre strategie per
giocatore, in cui la frequenza gira attorno all'equilibrio senza raggiungerlo
{cite}`shapley1964topics`.

`````

Il programma confronta i due regimi: l'allenamento contro l'ultima versione di
sé e quello contro l'insieme di tutte le versioni passate.

```python
import numpy as np

# Gioco ciclico a somma zero. A[i, j] e' il guadagno di chi gioca i contro
# chi gioca j: +1 vittoria, -1 sconfitta, 0 pareggio.
#             sasso  carta  forbici
A = np.array([[  0,   -1,    +1],    # sasso
              [ +1,    0,    -1],    # carta
              [ -1,   +1,     0]])   # forbici
NOMI = ["sasso", "carta", "forbici"]


def miglior_risposta(q):
    """L'azione che rende di piu' contro un avversario distribuito come q."""
    return int(np.argmax(A @ q))


def pura(i):
    """La distribuzione concentrata su una sola azione."""
    e = np.zeros(3)
    e[i] = 1.0
    return e


# Self-play ingenuo: ogni versione e' la miglior risposta all'ULTIMA versione.
storia = [0, 1]                      # gen 1 gioca sasso, gen 2 e' la sua risposta
print("gen  gioca     vs gen-1  vs gen-2  vs le passate  sfruttabilita'")
for t in range(3, 9):
    nuova = miglior_risposta(pura(storia[-1]))
    popolazione = np.mean([pura(p) for p in storia], axis=0)
    print(f"{t:3d}  {NOMI[nuova]:9s} {A[nuova, storia[-1]]:+7.2f} "
          f"{A[nuova, storia[-2]]:+8.2f} {(A @ popolazione)[nuova]:+13.2f} "
          f"{np.max(A @ pura(nuova)):+14.2f}")
    storia.append(nuova)

# Contro una POPOLAZIONE: miglior risposta alla media di tutte le versioni.
freq = np.array([1.0, 0.0, 0.0])
for _ in range(2000):
    freq[miglior_risposta(freq / freq.sum())] += 1
p = freq / freq.sum()
print("\npopolazione dopo 2000 generazioni: "
      + " ".join(f"{n}={v:.3f}" for n, v in zip(NOMI, p)))
print(f"sfruttabilita' della popolazione:  {np.max(A @ p):+.3f}")
```

```text
gen  gioca     vs gen-1  vs gen-2  vs le passate  sfruttabilita'
  3  forbici     +1.00    -1.00         +0.00          +1.00
  4  sasso       +1.00    -1.00         +0.00          +1.00
  5  carta       +1.00    -1.00         +0.25          +1.00
  6  forbici     +1.00    -1.00         +0.00          +1.00
  7  sasso       +1.00    -1.00         +0.00          +1.00
  8  carta       +1.00    -1.00         +0.14          +1.00

popolazione dopo 2000 generazioni: sasso=0.326 carta=0.335 forbici=0.339
sfruttabilita' della popolazione:  +0.008
```

Le quattro colonne di numeri misurano quattro cose diverse. La prima è la
metrica che si guarda di solito, e mostra una linea piatta di vittorie: ogni
generazione batte la precedente, sempre. La seconda racconta la stessa storia
dal lato sfavorevole: contro la versione di due generazioni prima si perde
sempre. La terza dice che contro l'insieme delle versioni passate il
guadagno resta a zero, con qualche piccolo aumento nelle generazioni in cui
quell'insieme è sbilanciato.

La quarta colonna è la più severa. Riporta la **sfruttabilità** dell'agente
corrente, cioè quanto ricava contro di lui il miglior avversario possibile (più
è alta, più l'agente è facile da battere), e mostra che resta al massimo a ogni
generazione. Dopo sei generazioni il campione è fragile quanto il
primo giorno, e la colonna dei progressi non lo rivela.

Se ci si allena contro la media di tutte le versioni passate, invece che contro
l'ultima, in duemila generazioni la popolazione si stabilizza su un terzo di
sasso, un terzo di carta e un terzo di forbici. È l'equilibrio descritto
nell’{doc}`apertura del capitolo <overview>`, e la sua sfruttabilità scende
quasi a zero. Si noti che [a essere difficile da battere è la popolazione, non
un singolo giocatore]{.pt-matita}: il campione da schierare è l'insieme delle
versioni, e a ogni partita si scende in campo con una di esse, estratta a caso.

Su scala industriale, questa idea è la *league* di AlphaStar
{cite}`vinyals2019grandmaster`, il programma di DeepMind che gioca a
StarCraft II: una lega in cui convivono tre tipi di partecipanti.

Ci sono anzitutto gli agenti principali, i campioni che devono battere tutti.
Si allenano contro l'intera lega, ma non scelgono gli avversari a caso:
incontrano più spesso quelli che li stanno battendo. Ci sono poi gli
**sfruttatori** (*exploiters*), la parte meno intuitiva della lega: agenti
premiati *non* per essere forti in generale, ma per specializzarsi in una
singola strategia che neutralizza un avversario specifico. Ne esistono di due
tipi, quelli che cercano i punti deboli dei campioni del momento e quelli che
cercano i punti deboli della lega nel suo insieme, e servono a mettere il
campione davanti a debolezze che da solo non scoprirebbe mai. Infine ci sono le
versioni congelate di tutti questi agenti, che una volta entrate nella lega vi
restano per sempre.

La lega, però, ha un costo: ogni avversario in più richiede memoria, partite e
calcolo, e il ragionamento della {doc}`sezione sul costo del coordinamento
<costo-del-coordinamento>` si ripresenta qui, sul versante dell'addestramento.

Torniamo ai pesci dell'Adriatico. Le orbite chiuse che Volterra trovò nelle sue
due equazioni non sono una curiosità zoologica, e il loro legame con il gioco di
sasso, carta e forbici è più stretto di un'analogia. Nel self-play ingenuo la
popolazione salta di colpo da una *strategia pura* all'altra, cioè da un modo di
giocare sempre uguale a un altro sempre uguale: prima tutta sasso, poi tutta
carta. La si può anche far cambiare con continuità, aumentando a poco a poco la
quota di chi rende di più: è la **dinamica del replicatore** (*replicator
dynamics*), il modo standard di descrivere l'evoluzione di una popolazione di
strategie.

Secondo questa dinamica la quota di una strategia cresce quando la strategia
rende più della media della popolazione, e diminuisce quando rende meno. In
formula, se $x_k$ è la quota di giocatori che usano la strategia $k$, vale
$\dot{x}_k = x_k\,[(\mathbf{A}\mathbf{x})_k -
\mathbf{x}^\top\mathbf{A}\mathbf{x}]$. Il primo termine fra parentesi quadre è
il rendimento di quella strategia contro la popolazione, il secondo è il
rendimento medio; in un gioco simmetrico a somma zero la media
$\mathbf{x}^\top\mathbf{A}\mathbf{x}$ vale zero. In sasso-carta-forbici il
prodotto $x_1 x_2 x_3$ resta costante lungo il moto, quindi il punto gira su
una curva chiusa attorno all'equilibrio senza mai raggiungerlo. Un teorema
stabilisce inoltre che la dinamica del replicatore con $n$ strategie ha le
stesse orbite di un sistema di Lotka e Volterra con $n-1$ specie
{cite}`hofbauer1998evolutionary` ({numref}`fig-orbite-chiuse`).

```{figure} ../figures/orbite-che-non-cadono.svg
:name: fig-orbite-chiuse
:alt: "Due scene affiancate, e in ciascuna un punto percorre all'infinito un anello chiuso attorno a una crocetta, senza finirci mai dentro. A sinistra il piano di Volterra: in orizzontale quante prede ci sono, in verticale quanti predatori, e due anelli annidati girano in senso antiorario attorno alla crocetta dell'equilibrio, così che dove i predatori sono tanti le prede calano, e dove le prede sono tante i predatori aumentano. A destra un triangolo con i vertici «tutti sasso», «tutti carta» e «tutti forbici»: ogni punto dentro il triangolo dice quanta parte della popolazione gioca ciascuna mossa, la crocetta al centro è un terzo ciascuno, e anche qui i due anelli girano attorno al centro senza cadervi dentro. Su ciascun anello esterno una punta di freccia dice da che parte si gira."
:width: 100%

Le due orbite, ciascuna disegnata sul proprio piano. A sinistra le prede sono
in orizzontale e i predatori in verticale; a destra ogni punto del triangolo
rappresenta una popolazione di giocatori, e indica quanta parte di essa gioca
sasso, quanta carta e quanta forbici. In entrambi i casi il punto gira senza
cadere nel centro: l'equilibrio esiste, ma nessuno lo raggiunge.
```

Prede e predatori, sasso e carta: quando ciascuno insegue l'altro e l'altro nel
frattempo si sposta, il sistema non si ferma e continua a girare. Il salto da
una strategia all'altra del self-play ingenuo è la versione a scatti dello
stesso fenomeno, e a interrompere l'orbita è l'allenamento contro tutte le
versioni passate.

## Una GAN è un sistema multi-agente a due

Le GAN sono comparse brevemente nell’{doc}`apertura del capitolo <overview>`:
due reti che si addestrano l'una contro l'altra e che puntano a un equilibrio
invece che al fondo di una valle. Il {doc}`capitolo sulle GAN </GAN/overview>`
le descrive per esteso più avanti, e qui bastano i nomi delle due reti. La
prima, il generatore, produce esemplari falsi (di solito immagini) partendo da
un input casuale; la seconda, il discriminatore, esamina un esemplare e decide
se è vero o falso. Il generatore vince quando riesce a ingannare il
discriminatore, e il discriminatore vince quando smaschera il falso.

Descritta in questo modo, [una GAN è un sistema multi-agente con due soli
partecipanti]{.pt-matita}. Riconoscerlo non è un gioco di parole: spiega i
suoi guasti tipici meglio di quanto li spieghi la teoria delle reti neurali.

`````{tab} Elementare

Il traguardo di una GAN non è il fondo di una valle, perché ogni progresso di
una rete rende più difficile il lavoro dell'altra. Il traguardo è un
equilibrio: la situazione in cui a nessuna delle due reti conviene
cambiare mossa, se l'altra resta com'è.

Diamo alle due reti i nomi che si usano spesso quando si spiega una GAN a chi
comincia: il **falsario** è il generatore, che fabbrica i falsi, e il
**poliziotto** è il discriminatore, che cerca di riconoscerli. Dall'idea di
equilibrio si capiscono allora i due modi in cui l'addestramento di una GAN
fallisce, e sono due fenomeni già incontrati sotto un altro nome.

Il primo è l’**oscillazione**: le due reti girano in tondo invece di avvicinarsi
all'equilibrio, come i pesci dell'Adriatico e come sasso, carta e forbici. Il
falsario impara a battere il poliziotto di adesso; il poliziotto impara a
battere quel falsario; il falsario cambia di nuovo, e tutto ricomincia.
Ciascuno insegue l'altro, e l'altro nel frattempo si è spostato.

Il secondo somiglia all'allenarsi contro l'ultima versione di sé. Il falsario
scopre l'unica cosa che riesce a far passare per
vera agli occhi del poliziotto del momento (ad esempio un certo tipo di volto) e
comincia a produrre soltanto quella. Contro l'avversario corrente vince quasi
sempre, quindi il suo punteggio è ottimo, ma non sa più fare nient'altro.
Quando il poliziotto se ne accorge, il falsario passa a un altro tipo di volto
e il poliziotto lo insegue, come nel giro di sasso, carta e forbici. In
letteratura questo fenomeno si chiama **collasso delle mode** (*mode collapse*):
le «mode» sono i tipi diversi di immagine che il falsario dovrebbe saper
produrre, e il collasso è che di tutti quei tipi ne è rimasto uno solo. Al
collasso si arriva anche per altre strade, legate al modo in cui il falsario
viene premiato, e le descrive il capitolo sulle GAN.

Fra le contromisure ce n'è una che qui si riconosce subito, anche se il
capitolo sulle GAN non la elenca: mostrare al poliziotto anche i falsi prodotti
dalle versioni vecchie del falsario. È la lega di AlphaStar in miniatura, e ha
la stessa motivazione.

`````

`````{tab} Superiore

Nella formulazione minimax il generatore e il discriminatore condividono
un'unica funzione di valore: uno la minimizza, l'altro la massimizza, e il
gioco è a due giocatori e a somma zero. Il traguardo non è un minimo di
$\mathcal{L}$, ma un equilibrio di Nash, il punto in cui a nessuno dei due
conviene più deviare da solo.

Come mostra per intero la {doc}`sezione su come funziona una GAN
</GAN/come-funziona>`, questa formulazione non è quella che si usa. Con
la *loss* non-saturante, cioè la funzione obiettivo con cui le GAN si
addestrano in pratica, il gioco non è più a somma zero e non si può più
scrivere con un'unica funzione di valore. La lettura come sistema a due
giocatori resta valida; la somma zero è una proprietà della sola
versione minimax.

Letti in questa prospettiva, i guasti classici dell'addestramento avversario
smettono di sembrare anomalie di quella famiglia di modelli. L’**oscillazione**
è la stessa orbita di Volterra e del gioco di sasso, carta e forbici: il
generatore calcola la miglior risposta al discriminatore corrente, il
discriminatore la miglior risposta a quel generatore, e la coppia percorre un
ciclo invece di avvicinarsi all'equilibrio.

Il caso minimo è $\min_x \max_y\, xy$, con unico
equilibrio in $(0,0)$. La discesa-ascesa simultanea, $x \leftarrow x - \eta\,y$
e $y \leftarrow y + \eta\,x$, è una mappa lineare i cui autovalori $1 \pm i\eta$
hanno modulo $\sqrt{1+\eta^2} > 1$: a ogni passo la coppia ruota e si allontana
dall'equilibrio, per qualunque $\eta > 0$. Nel limite continuo la coppia
percorre cerchi chiusi, orbite dello stesso genere di quelle di Volterra (che
vicino all'equilibrio diventano ellissi); se invece i due giocatori si
aggiornano in alternanza, con $\eta < 2$, le orbite restano limitate ma non
convergono al centro. L'oscillazione appartiene dunque alla dinamica del
gradiente sui giochi, prima ancora che alle reti.

Il **collasso delle mode** è, in una delle sue forme, il self-play ingenuo visto
dall'altro lato. Il generatore si specializza sull'unica regione dello spazio
che inganna l'avversario corrente, ottiene contro di lui un tasso di successo
altissimo e perde il resto del supporto; quando il discriminatore lo raggiunge,
il generatore si sposta su un'altra regione, e ruota così fra le mode dei dati
senza mai coprirle insieme {cite}`metz2017unrolled`. Questo non è l'unico
meccanismo: la sezione su come funziona una GAN fa discendere il collasso anche
dall'ordine dei quantificatori nell'ottimizzazione alternata e dalla *loss*
non-saturante, che quasi non penalizza l'abbandono di una moda. Fra le
contromisure note ce n'è una che qui si riconosce immediatamente, e che il
capitolo sulle GAN non elenca: mostrare al discriminatore anche campioni
prodotti da versioni passate del generatore. È una lega in miniatura, con la
stessa motivazione.

`````

## Il critico che vede tutto

Realizzare il principio CTDE, cioè allenarsi guardando tutto e giocare
guardando poco, richiede poco codice. Lo scheletro di MADDPG, il primo dei
metodi descritti, ha un attore per ogni agente, che riceve la sola osservazione
di cui disporrà anche in partita, e accanto a ciascun attore un critico che
riceve invece le osservazioni e le azioni di tutti. Il resto è omesso
(l'archivio delle partite passate da cui si estraggono gli esempi, le copie
delle reti aggiornate in ritardo che tengono fermo il bersaglio mentre si
impara, i passi di addestramento veri e propri), perché l'unico scopo dello
scheletro è mostrare chi vede che cosa.

```python
import torch
from torch import nn


class Attore(nn.Module):
    """Decentralizzato: vede solo la propria osservazione, in addestramento
    come in esecuzione. E' l'unica parte che sopravvive alla fine."""

    def __init__(self, dim_oss, dim_azione):
        super().__init__()
        self.rete = nn.Sequential(
            nn.Linear(dim_oss, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, dim_azione), nn.Tanh(),   # azioni continue in [-1, 1]
        )

    def forward(self, oss):
        return self.rete(oss)


class CriticoCentralizzato(nn.Module):
    """Esiste solo in addestramento: riceve osservazioni e azioni di TUTTI,
    cosi' la transizione che vede non dipende piu' dalle policy altrui.
    (Il bersaglio da regredire, invece, dipende ancora dalle policy future
    degli altri.)"""

    def __init__(self, dim_oss, dim_azione, n_agenti):
        super().__init__()
        ingresso = n_agenti * (dim_oss + dim_azione)
        self.rete = nn.Sequential(
            nn.Linear(ingresso, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),                      # un solo numero: Q(x, a1..aN)
        )

    def forward(self, osservazioni, azioni):
        # due liste di N tensori (lotto, dim): si concatenano sull'asse features
        return self.rete(torch.cat(osservazioni + azioni, dim=1))


N, DIM_OSS, DIM_AZ, LOTTO = 3, 10, 2, 4

attori = nn.ModuleList([Attore(DIM_OSS, DIM_AZ) for _ in range(N)])
# un critico per agente: serve appena le ricompense non coincidono
critici = nn.ModuleList([CriticoCentralizzato(DIM_OSS, DIM_AZ, N) for _ in range(N)])

oss = [torch.randn(LOTTO, DIM_OSS) for _ in range(N)]   # cosa vede ciascuno
azioni = [attori[i](oss[i]) for i in range(N)]          # ognuno decide da solo

print(azioni[0].shape)             # torch.Size([4, 2])
print(critici[0](oss, azioni).shape)  # torch.Size([4, 1])
```

Due righe del codice riassumono tutta l'architettura. La prima,
`attori[i](oss[i])`, è l'esecuzione: ogni agente decide con la propria
osservazione e nient'altro, ed è questa la parte che gira sul robot, o dentro
il programma reale, a lavoro finito. La seconda, `critici[0](oss, azioni)`,
appartiene all'addestramento: il primo argomento è la lista di tutte le
osservazioni e il secondo la lista di tutte le azioni. In esecuzione, quel
critico non esiste più.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Quando più agenti imparano insieme, per ciascuno di loro il mondo non sta
  fermo, come la scorciatoia che faceva risparmiare dieci minuti finché eri
  l'unico a conoscerla e su cui adesso c'è la coda. La stessa mossa nella
  stessa situazione rende diversamente non per sfortuna, ma perché gli altri
  sono migliorati, e le garanzie di convergenza viste nel reinforcement
  learning, che presuppongono un mondo fisso, non valgono più.
- Se poi ciascuno vede solo la propria parte della scena, come la squadra di
  soccorso nel fumo e senza radio, tutto il coordinamento va deciso prima di
  entrare, e il numero dei piani da confrontare esplode: bastano due
  soccorritori, due cose da vedere, due da fare e cinque passi per superare i
  quattro miliardi di miliardi di coppie di piani. È dimostrato che non esiste
  un modo di risolvere davvero questo problema in tempo utile, e nemmeno di
  approssimarlo con la garanzia di sbagliare poco
  {cite}`oliehoek2016concise`: tutti i metodi si limitano ad approssimarlo
  senza garanzia.
- Al merito nel tempo (quale mossa della sequenza ha prodotto il premio) se ne
  aggiunge uno fra compagni. Con un voto solo per tutta la squadra, come nel
  lavoro di gruppo a scuola, chi è sparito registra lo stesso otto degli altri
  e quindi non impara niente, mentre chi ha lavorato vede il proprio contributo
  coperto dal rumore dei compagni, tanto più quanto più i compagni sono
  numerosi. Il rimedio è misurare ciascuno per differenza, chiedendosi che voto
  avrebbe preso in media lo stesso lavoro se lui, e soltanto lui, al posto
  della mossa che ha fatto ne avesse fatta una a caso fra quelle che fa di
  solito, mentre tutti gli altri giocavano come hanno giocato
  {cite}`foerster2018counterfactual`. Questa misura abbassa il rumore, ma non
  isola il merito del singolo.
- Il principio che funziona è CTDE: informazione privilegiata in allenamento,
  sola osservazione propria in partita, come l'allenatore che ha la ripresa
  dall'alto e il terzino che, la domenica, ha soltanto il proprio sguardo. Un
  critico che conosce le mosse di tutti dà giudizi che perdono valore molto
  più lentamente quando i compagni cambiano abitudini, ma continuano a
  perderlo, perché come andrà a finire dipende ancora da come giocheranno gli
  altri da quel momento in poi {cite}`lowe2017multi`. Se la ricompensa è una
  sola, si impara un voto per giocatore e una regola per comporre i voti, con
  il vincolo che alzare il proprio voto non possa far scendere quello di
  squadra {cite}`rashid2018qmix`, e così ciascuno sceglie da solo la mossa
  migliore. Lo svantaggio è che il voto di squadra non si riproduce più
  esattamente quando bisogna accordarsi su una convenzione comune (tutti a
  destra o tutti a sinistra), ed è in questi casi che il metodo rischia di
  sbagliare. Infine, un metodo semplice, regolato con cura, va misurato prima
  di sostituirlo con uno complicato {cite}`yu2022surprising`.
- Il pregio del self-play è che costruisce da solo l'esercizio giusto:
  l'avversario è sempre forte quanto te, perché è una copia di te. È la linea
  che va da AlphaGo {cite}`silver2016mastering` ad AlphaGo Zero
  {cite}`silver2017mastering`, che parte dalle sole regole del gioco.
- Dove però non esiste un giocatore più forte in assoluto, come in sasso, carta
  e forbici, allenarsi contro l'ultima versione di sé fa girare in tondo: si
  vince sempre contro la versione precedente, si perde sempre contro quella di
  due generazioni prima, e la curva dei progressi è un'illusione ottica
  prodotta dal metro di misura. Il rimedio è allenarsi contro l'insieme di
  tutte le versioni passate. È la *league* di AlphaStar
  {cite}`vinyals2019grandmaster`, con i campioni, gli specialisti premiati per
  trovare il punto debole di qualcuno e tutte le versioni congelate del
  passato.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Quando più agenti imparano insieme, per ciascuno l'ambiente non è
  stazionario: la transizione indotta $P^i_t$ dipende dalle policy degli altri,
  che cambiano. La stessa coppia $(s, a^i)$ rende diversamente non soltanto per
  effetto del rumore, ma anche perché l'avversario è migliorato, e la garanzia
  di convergenza del Q-learning, che presuppone un operatore di Bellman fisso,
  viene meno.
- Il quadro formale è il gioco stocastico, che con osservazione parziale
  diventa il Dec-POMDP {cite}`oliehoek2016concise`. Risolverlo esattamente a
  orizzonte finito è NEXP-completo già con due agenti (contro P-completo per un
  MDP e PSPACE-completo per un POMDP), e approssimarlo entro un errore assoluto
  fissato resta NEXP-difficile: tutti i metodi pratici sono approssimazioni.
- All'assegnazione temporale del merito se ne aggiunge una strutturale: con una
  ricompensa comune il gradiente del singolo agente è moltiplicato per il
  ritorno di tutti, e il suo contributo resta nascosto sotto quello dei
  compagni. Nel caso di comodo in cui i contributi si sommano e sono
  indipendenti, il rapporto fra segnale e rumore scende come $1/\sqrt{N-1}$ (un
  terzo con dieci agenti): è il passeggero a scrocco in forma di gradiente. Il
  rimedio è misurare ciascuno per differenza, confrontando il risultato
  effettivo con quello che si sarebbe ottenuto in media se quell'agente, e non
  gli altri, avesse sostituito la propria mossa con una qualsiasi fra quelle
  che gioca di solito. È la mossa di COMA {cite}`foerster2018counterfactual`,
  che di solito riduce quel rumore senza però isolare il contributo del
  singolo.
- Il principio che funziona è CTDE: informazione privilegiata in addestramento,
  sola osservazione locale in esecuzione. MADDPG {cite}`lowe2017multi` dà a
  ogni agente un critico che vede le azioni di tutti, e, condizionata a quelle,
  la transizione non dipende più dalle policy. Il bersaglio di regressione
  invece ne dipende ancora, perché è un valore atteso sul futuro, e contro
  questo residuo il lavoro originale allena più policy per agente e le estrae a
  caso; le garanzie di convergenza del caso a un agente solo, qui, non si
  trasferiscono. QMIX {cite}`rashid2018qmix` fattorizza $Q_{tot}$ in modo
  monotono ($\partial Q_{tot}/\partial Q^i \ge 0$), così l'argmax individuale
  coincide con quello congiunto (è la condizione IGM, per la quale la monotonia
  è sufficiente ma non necessaria {cite}`son2019qtran`). Lo svantaggio è che i
  giochi non monotoni, come l'accordo su una convenzione comune, non si
  rappresentano esattamente. MAPPO {cite}`yu2022surprising` ricorda infine che
  un metodo semplice e ben regolato va misurato prima di sostituirlo.
- Il pregio del self-play è che il curriculum si genera da solo, con un
  avversario che resta sempre al limite delle capacità dell'agente: è la linea
  che va da AlphaGo {cite}`silver2016mastering` ad AlphaGo Zero
  {cite}`silver2017mastering`, che parte dalle sole regole.
- Nei giochi non transitivi, come sasso-carta-forbici, non esiste un ordine
  della bravura (la parte ciclica della matrice dei guadagni misura quanto il
  gioco se ne allontana {cite}`balduzzi2018reevaluating`), e il self-play
  ingenuo cicla: vince sempre contro la versione precedente, perde sempre
  contro quella di due generazioni prima, e la sua sfruttabilità resta al
  massimo. Il rimedio è allenarsi contro una popolazione invece che contro
  l'ultima versione (il gioco fittizio, che converge nei giochi a due giocatori
  e a somma zero {cite}`robinson1951iterative`): è la *league* di AlphaStar
  {cite}`vinyals2019grandmaster`, con agenti principali, sfruttatori e tutte le
  versioni congelate del passato.
```

`````

Gli agenti considerati finora erano capaci di imparare. All'estremo opposto si
trovano i sistemi di agenti che non imparano a coordinarsi e seguono regole
locali fisse. Gli algoritmi nati da questi sistemi, e le società di agenti
linguistici simulate più di recente, sono descritti nella
{doc}`sezione su sciami e simulazioni <sciami-e-simulazioni>`.
