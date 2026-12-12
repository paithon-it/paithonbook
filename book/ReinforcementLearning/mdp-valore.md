---
titolo_ricerca: "Processi decisionali di Markov e Bellman"
descrizione: "Come si descrive una decisione sequenziale: stati, azioni, policy,
  ritorno scontato, funzioni valore, equazione di Bellman e value iteration."
---
# Processi decisionali di Markov e funzioni valore

Nella {doc}`sezione sui bandit <banditi>` l'agente agiva in un mondo immobile.
Davanti a lui c'era sempre la stessa fila di leve, e tirarne una non cambiava
in nulla la situazione del tiro successivo. Nel mondo reale le cose vanno
diversamente. Se ne accorge il bambino della panoramica quando passa dalla
camminata alla bicicletta: una pedalata storta non gli fa perdere soltanto un
punto, ma sposta la bicicletta, e ciò che potrà fare un istante dopo dipende da
ciò che ha fatto ora. Il bambino si ritrova così in una situazione creata dalle
sue stesse azioni.

Al modello dei bandit manca dunque la situazione, che cambia in seguito alle
azioni dell'agente. Per descriverla servono alcuni simboli in più, e con essi
il problema si presenta nella sua forma completa.

Lo strumento matematico che descrive questo problema è il **processo
decisionale di Markov** (*Markov Decision Process*, abbreviato in MDP),
formalizzato da Richard Bellman nel 1957 {cite}`bellman1957dynamic`. Su di esso
è costruito il manuale di Sutton e Barto {cite}`sutton2018reinforcement`.

## Il ciclo: stati, azioni, ricompense

A ogni istante l'agente si trova in uno stato e sceglie un’azione; l'ambiente
risponde portandolo in un nuovo stato e assegnandogli una ricompensa numerica.
Da lì il ciclo ricomincia.

`````{tab} Elementare

Un piccolo robot si muove in un labirinto diviso in caselle. Lo *stato* è la
casella in cui si trova, e le *azioni* sono i movimenti possibili (su, giù,
destra, sinistra). La *transizione* è la casella in cui il robot arriva dopo il
movimento, e la *ricompensa* è il punteggio che riceve: ad esempio $+10$ quando
raggiunge l'uscita e $-1$ per ogni passo, in modo che impari a uscire *in
fretta*. Il robot non conosce la mappa del labirinto, e la scopre muovendosi.

Siamo noi a scegliere i due numeri, il $+10$ dell'uscita e il $-1$ del passo,
e con questi numeri diciamo al robot che cosa vogliamo da lui. Se li
cambiamo, cambia anche il problema: per questo, ogni volta che comparirà un
labirinto nuovo, ne diremo le regole.

Un comando, poi, non produce sempre l'effetto voluto. Su un pavimento
scivoloso il comando «avanti» porta avanti nove volte su dieci e di traverso
una volta su dieci. La casella d'arrivo, allora, non è una sola: è un elenco
di caselle, ciascuna con accanto la frequenza con cui ci si finisce. Lo stesso
vale per il punteggio: se una casella bagnata a volte toglie un punto e altre
volte ne toglie tre, il numero che conta è la perdita media.

Nel mondo su cui faremo i calcoli, fatto di tre sole caselle, nulla slitta
e nulla varia: ogni movimento porta sempre nella stessa casella e dà sempre lo
stesso punteggio. È il caso più semplice, quello in cui l'elenco ha una riga
sola.

`````

`````{tab} Superiore

Un MDP è la quintupla

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, r, \gamma).
$$

Qui $\mathcal{S}$ è l'insieme degli stati e $\mathcal{A}$ quello delle azioni.
La dinamica dell'ambiente è descritta dalla **funzione di transizione**

$$
P(s' \mid s, a) = \Pr(S_{t+1} = s' \mid S_t = s,\ A_t = a),
$$

cioè dalla probabilità di passare nello stato $s'$ quando si esegue l'azione
$a$ nello stato $s$. La **ricompensa attesa** è

$$
r(s,a) = \mathbb{E}[\,R_{t+1} \mid S_t = s,\ A_t = a\,],
$$

indicata con la minuscola perché è una funzione deterministica dello stato e
dell'azione, a differenza della ricompensa aleatoria $R_{t+1}$, che l'ambiente
estrae a ogni passo. Sutton e Barto descrivono invece la dinamica con un'unica
distribuzione congiunta $p(s', r \mid s, a)$ dello stato successivo e della
ricompensa, dalla quale si ricavano
$P(s'\mid s,a) = \sum_r p(s', r \mid s, a)$ e
$r(s,a) = \sum_{s',r} r\, p(s', r \mid s, a)$.

Si noti che la lettera della ricompensa ha due usi diversi. Scritta con i suoi
argomenti,
$r(s,a)$ è sempre la ricompensa attesa; la $r$ senza argomenti che comparirà
nelle regole di aggiornamento di Monte Carlo e del Q-learning è invece la
ricompensa *osservata* in una singola transizione, cioè una realizzazione di
$R_{t+1}$. Chi confonde le due finisce per credere che l'agente conosca una
media che in realtà deve stimare.

Infine $\gamma \in [0,1]$ è il fattore di sconto. Le transizioni possono essere
stocastiche, cioè la stessa azione può condurre in stati diversi. Le
transizioni deterministiche, come quelle dell'MDP in miniatura della
{numref}`fig-mdp`, sono il caso particolare in cui $P(s'\mid s,a)$ vale $1$ su
un solo stato. Né $P$ né $r$ dipendono dal tempo $t$, e per questo l'MDP si
dice *stazionario*. L'ipotesi cade quando nell'ambiente ci sono {doc}`altri
agenti che a loro volta imparano </SistemiMultiAgente/imparare-insieme>`.

`````

## La proprietà di Markov

La **proprietà di Markov** prende il nome da Andrej Markov, il matematico russo
che fra Otto e Novecento studiò le sequenze di eventi in cui ciò che accade dopo
dipende soltanto dalla situazione presente. Per un MDP la proprietà richiede
che lo stato riassuma tutto ciò che serve a prevedere il seguito: noti lo stato
e l'azione correnti, la storia precedente non aggiunge nulla alla previsione
dello stato successivo e della ricompensa.

`````{tab} Elementare

Fotografa una partita a scacchi a metà. A un bravo giocatore basta la foto per
capire come può proseguire la partita, e quindi per decidere la mossa
successiva. Non gli serve sapere in che ordine i pezzi sono arrivati dove sono,
perché la posizione attuale contiene già tutto ciò che conta. Uno stato con
questa caratteristica si dice **markoviano**.

[Se la foto non basta, si allarga l'inquadratura fino a includere ciò che
manca]{.pt-matita}. Negli scacchi reali, per esempio, alla foto va aggiunta una
nota ("il re e la torre non hanno ancora mosso"), perché da questa informazione
dipende una mossa speciale, l'arrocco. Nell'arrocco il re si sposta di due case
verso la torre, e la torre lo scavalca e gli si ferma accanto; la mossa è
permessa solo se nessuno dei due si è mai mosso prima. Ciò che conta è che
tutto il necessario stia nella foto, e che nulla resti nascosto nella storia
della partita.

Allargare l'inquadratura, però, non è sempre possibile. In un gioco di carte le
mani degli altri giocatori sono coperte, e nessuna fotografia del tavolo potrà
mai mostrare che cosa tengono: guardando solo il tavolo, non si può
stabilire quale sia la scelta migliore. Chi gioca bene ricorda le carte già
uscite e da queste si fa un'idea di quali possano essere le carte coperte («con
quelle uscite, un asso ce l'ha una volta su tre»). Al posto di una situazione
sola tiene in mente tutte quelle possibili, ciascuna con la sua probabilità. In
questo modo si riesce a giocare comunque, anche se i calcoli sono molto più
lunghi e la certezza non arriva mai.

Quando invece alla foto manca soltanto il movimento, esiste un rimedio molto
più semplice: al posto dell'ultimo istante si guardano gli ultimi cinque o sei.
Da una sola fotografia non si capisce in che direzione stia andando una palla;
da sei fotogrammi consecutivi sì.

`````

`````{tab} Superiore

Formalmente si richiede che

$$
\Pr(S_{t+1}, R_{t+1} \mid S_t, A_t)
= \Pr(S_{t+1}, R_{t+1} \mid S_0, A_0, R_1, \dots, S_t, A_t).
$$

In altri termini, la distribuzione congiunta dello stato successivo e della
ricompensa, condizionata allo stato e all'azione correnti, non cambia se al
condizionamento si aggiunge l'intera traiettoria passata, ricompense comprese.
Questa invarianza è necessaria perché $r(s,a)$ sia ben definita e perché il
valore di uno stato dipenda soltanto dallo stato. Se l'osservazione disponibile
non soddisfa la proprietà, [si *arricchisce* lo stato, aggiungendo variabili o
una finestra di osservazioni recenti, finché la proprietà non vale]{.pt-matita}.
È ciò che farà il DQN, che impila quattro fotogrammi consecutivi di un
videogioco perché lo stato contenga anche le velocità.

Il caso in cui l'osservazione non basta è la regola più che l'eccezione, e per
questo ha un nome proprio. Quando l'agente non osserva lo stato, ma solo una sua
funzione parziale e rumorosa, il modello si chiama **POMDP** (*Partially
Observable MDP*). Oltre a stati, azioni e ricompense, un POMDP comprende un
insieme di osservazioni e una distribuzione $\Pr(o \mid s)$, che descrive che
cosa l'agente riesce a vedere. Sono POMDP, ad esempio, un robot con sensori
limitati, un sistema di raccomandazione che non conosce l'umore dell'utente e un
giocatore di poker che non vede le carte altrui.

In un POMDP, però, la policy ottima in generale non può dipendere solo
dall'osservazione corrente. La soluzione teorica consiste nel ragionare su una
distribuzione di probabilità sugli stati possibili, detta *belief state*
$\beta(s)$, che si aggiorna a ogni passo con il filtro bayesiano

$$
\beta'(s') \propto \Pr(o \mid s') \sum_{s} P(s' \mid s, a)\, \beta(s),
$$

dove $a$ è l'azione eseguita e $o$ l'osservazione ricevuta subito dopo; la
costante di proporzionalità normalizza la somma a $1$.

Il belief riassume l'intera storia senza perdere nulla di ciò che serve a
decidere, e per questo il POMDP si può riscrivere come un MDP il cui stato è il
belief. Lo spazio dei belief, però, è continuo anche quando gli stati sono pochi
(un simplesso di dimensione $|\mathcal{S}|-1$), e il problema diventa molto più
difficile.

Nella pratica, allora, si impila una finestra di osservazioni recenti, come fa
il DQN con i quattro fotogrammi, oppure si dota l'agente di una memoria, cioè
di una rete ricorrente il cui stato nascosto riassume in modo approssimato tutto
ciò che l'agente ha osservato fino a quel momento. Per questo motivo, nel
{doc}`capitolo sui world model </WorldModels/mondi-in-miniatura>`, l'agente
sceglie l'azione in base a due informazioni: ciò che vede nell'istante corrente
e lo stato nascosto di una rete ricorrente che ha visto tutto il resto.

`````

## La policy: la strategia dell'agente

Sapere in quali stati ci si può trovare non dice ancora *che cosa fare*. La
regola che stabilisce il comportamento dell'agente si chiama **policy**, parola
inglese che in italiano si rende con «politica» o con «strategia»: sono tre nomi
per la stessa cosa.

`````{tab} Elementare

La policy è l'abitudine dell'agente: dice, per ogni stato, quale azione
scegliere. "In questa casella vado sempre a destra" è una policy. Una policy
può anche funzionare come un dado truccato ("qui vado a destra 8 volte su 10").
Lasciare al caso due scelte su dieci sembra uno spreco, ma è il dilemma del
ristorante della panoramica: chi va sempre a destra non scopre mai che cosa
c'era a sinistra, e la sua abitudine potrebbe essere sbagliata senza che se ne
possa accorgere. Nel reinforcement learning, imparare significa migliorare la
policy.

`````

`````{tab} Superiore

Una policy $\pi$ è una distribuzione sulle azioni condizionata allo stato:

$$
\pi(a \mid s) = \Pr(A_t = a \mid S_t = s).
$$

La policy si dice *deterministica* se concentra tutta la probabilità su una sola
azione, che si indica con $a = \pi(s)$, e *stocastica* in caso contrario.
L'obiettivo dell'apprendimento è trovare la policy che massimizza la ricompensa
accumulata nel tempo.

`````

## Quanto vale il futuro: il ritorno scontato

Una ricompensa isolata dice poco, perché ciò che conta è la *somma* delle
ricompense lungo tutto il percorso. Questa somma si chiama ritorno, ed è tutto
ciò che l'agente otterrà da questo momento fino alla fine. Una ricompensa
ricevuta subito, però, vale più della stessa ricompensa ricevuta fra dieci
passi, e per questo nella somma le ricompense lontane entrano ridotte. Da qui
il nome **ritorno scontato** (*discounted return*), la quantità che l'agente
cerca di rendere più grande possibile.

`````{tab} Elementare

Dieci euro oggi valgono più di dieci euro l'anno prossimo. Il **fattore di
sconto** $\gamma$ (gamma), un numero compreso fra 0 e 1, misura questa
impazienza. Con $\gamma = 0{,}9$, ad esempio, un $+10$ che arriva al prossimo
passo conta per intero, $10$; se arriva un passo più tardi vale
$0{,}9 \times 10 = 9$, e due passi più tardi $0{,}9^2 \times 10 = 8{,}1$. Più un
premio è lontano, meno pesa. Con $\gamma$ vicino a 0 l'agente è miope, perché
guarda solo al premio immediato, mentre vicino a 1 è lungimirante.

Lo sconto ha anche un secondo effetto, meno visibile del primo. In una partita
che non finisce mai i premi arrivano per sempre, e sommandoli tutti per intero
si ottiene un totale infinito. Due strategie che continuano a guadagnare punti
senza fine varrebbero infinito tutte e due, e confrontando i totali non ci
sarebbe modo di stabilire quale sia la migliore. [Con lo sconto, invece, il
totale resta un numero finito]{.pt-matita}: $+10$ a ogni passo per sempre, con
$\gamma = 0{,}9$, dà in tutto $100$.

Il motivo si vede con un calcolo di due righe. Il totale da adesso in poi è il
$10$ di adesso più nove decimi del totale che comincia al passo successivo. Dal
passo successivo, però, la partita è identica a quella di adesso, e il suo
totale è lo stesso numero. Un numero uguale a $10$ più nove decimi di sé
stesso vale $100$: tolti da entrambe le parti i nove decimi, resta un decimo
del numero, che deve valere $10$.

Nelle partite senza fine esiste anche un'altra strada, che rinuncia al totale e
misura quanti punti si ottengono in media a ogni passo: con $+10$ per sempre la
media è $10$, un numero finito anche senza sconto. Nelle partite che a un certo
punto finiscono, infine, il problema non si pone, perché anche i premi da
sommare sono in numero finito, e lo sconto si può lasciare da parte.

Quando la partita dura un numero fisso di turni, oltre allo sconto conta
un'altra cosa: la scelta giusta può dipendere anche da quanti turni restano. Al
minuto 89, in vantaggio di un gol, una squadra calcia la palla in tribuna; al
minuto 10, dallo stesso punto del campo, non lo farebbe mai. La posizione è la
stessa e la mossa è diversa, perché è cambiato il tempo che resta da giocare.

Un'abitudine che tiene conto solo di dove ci si trova, e non dell'orologio,
basta in due casi. Il primo è quello delle partite senza fine: dopo ogni passo
il futuro che resta è lungo quanto prima, e la stessa posizione richiede sempre
la stessa scelta. Il secondo è quello delle partite che finiscono quando si
raggiunge un traguardo, senza una scadenza, come il labirinto del robot: quanto
manca all'uscita dipende da dove ci si trova, e non da quanti turni sono
passati. Nelle partite a durata fissa, invece, l'orologio conta, e il rimedio è
quello degli scacchi: alla foto si aggiunge una nota con il numero di turni che
mancano.

Se i punti lontani contano per intero, senza sconto, serve una precauzione in
più: girare a vuoto non deve mai convenire. Nel labirinto se ne occupa il $-1$
di ogni passo, perché un robot che vaga per sempre perde punti senza fine.

`````

`````{tab} Superiore

Il ritorno al tempo $t$ è la somma scontata delle ricompense future:

$$
G_t = R_{t+1} + \gamma\, R_{t+2} + \gamma^2 R_{t+3} + \cdots
= \sum_{k=0}^{\infty} \gamma^k\, R_{t+k+1}.
$$

Se $0 \le \gamma < 1$ e le ricompense sono limitate, [la serie converge anche su
orizzonti infiniti, e il problema è quindi ben posto]{.pt-matita}. Per questo
nei compiti continui, quelli che non terminano mai, di norma si applica
lo sconto. L'alternativa è rinunciare allo sconto e misurare la ricompensa per
unità di tempo, secondo il criterio della **ricompensa media** (*average
reward*),

$$
\bar{r}(\pi) = \lim_{h \to \infty} \frac{1}{h}\,
\mathbb{E}_\pi\Big[\sum_{t=1}^{h} R_t\Big],
$$

che Sutton e Barto adottano per i compiti continui quando i valori si
approssimano con una funzione, perché in quel caso lo sconto crea difficoltà
{cite}`sutton2018reinforcement`.

Nei compiti episodici, invece, l'episodio termina e la somma ha un numero finito
di termini; in questo caso è ammesso anche $\gamma = 1$, come in molti esempi
classici, fra cui il *cliff walking* della sezione sul {doc}`Q-learning
<q-learning>`. Quando si sconta, infine, $\gamma$ non serve soltanto a rendere
finita la somma: stabilisce anche *quanto lontano* nel futuro conviene
all'agente guardare.

La lunghezza dell'orizzonte determina anche la forma della policy ottima. Una
policy $\pi(a\mid s)$ che dipende solo dallo stato in cui ci si trova, e non
dal tempo, si dice **stazionaria**. A *orizzonte finito* $H$, cioè con episodi
che durano $H$ passi, la policy ottima in generale non è stazionaria, perché il
miglior ritorno atteso da $s$ dipende anche dal numero di passi che mancano,
$h = H - t$. In questo caso la policy ottima è una successione
$\pi^*_h(a\mid s)$, indicizzata anch'essa da $h$, che nello stesso stato può
scegliere azioni diverse con $h = 2$ e con $h = 100$
{cite}`russell2020artificial`. In modo equivalente, la si può vedere come una
policy stazionaria sullo stato allargato $(s, h)$.

A *orizzonte infinito*, con lo sconto e con stati e azioni finiti, esiste sempre
una policy ottima stazionaria e deterministica, perché dopo ogni passo il
problema che resta è identico a quello di partenza. Rientrano in questo caso
anche gli episodi che finiscono in uno stato terminale senza una scadenza
fissata, come il labirinto e il *cliff walking*: quanto resta da giocare dipende
dallo stato in cui ci si trova, e non dal tempo trascorso.

Per questi episodi, con $\gamma < 1$ vale il risultato del caso scontato, dato
che lo stato terminale è uno stato da cui non si esce e che non dà più
ricompense. Con $\gamma = 1$, come nel *cliff walking*, servono le ipotesi dei
problemi di cammino minimo stocastico (*stochastic shortest path*), che sono
necessarie anche per la convergenza della value iteration. Per queste ragioni
la policy si scrive di solito $\pi(a\mid s)$, senza indice di tempo, e i
{doc}`risultati sugli equilibri fra più agenti </SistemiMultiAgente/overview>`
parlano di policy stazionarie.

`````

## Un MDP in miniatura

La {numref}`fig-mdp` rappresenta un mondo minuscolo con tre stati, che
indichiamo con $s_0$, $s_1$ e $s_2$: sono soltanto i nomi delle caselle che il
disegno mostra. Da $s_0$ l'agente può salire verso $s_1$ oppure restare fermo;
da $s_1$ può scendere verso l'obiettivo $s_2$ oppure tornare indietro.
L'obiettivo si dice **terminale** perché lì la partita finisce: una volta
arrivati non si compie più alcuna azione e non si riceve più alcuna ricompensa.

Ogni freccia rappresenta un'azione e riporta la ricompensa che l'azione
produce: salire non cambia il punteggio, restare o tornare indietro fanno
perdere un punto (nel disegno, $r = -1$), e raggiungere l'obiettivo ne fa
guadagnare dieci ($r = +10$). Con $\gamma$ vicino a 1 la strategia migliore si
intuisce a colpo d'occhio ($s_0 \to s_1 \to s_2$); le funzioni valore
permettono di ricavare la stessa conclusione con un calcolo sistematico.

```{figure} ../figures/mdp-grafo.svg
:name: fig-mdp
:alt: Grafo con tre stati s0, s1 e s2 (obiettivo, terminale) collegati da frecce che rappresentano le azioni, ciascuna annotata con la ricompensa.
:width: 85%

Un MDP in miniatura: gli stati sono cerchi, le azioni frecce, e ogni freccia
riporta il nome della mossa e la ricompensa che si ottiene compiendola (la
$r$ del disegno sta per ricompensa). L'obiettivo $s_2$ è terminale: arrivati lì
la partita finisce.
```

## Le funzioni valore: quanto vale trovarsi qui

Da una partita sola si capisce poco. Il ritorno ottenuto in un singolo
**episodio**, cioè in una partita giocata dall'inizio alla fine, dipende infatti
da come è andata quella volta: dalle mosse scelte, che possono essere state
estratte a caso, e dal mondo, che alla stessa mossa può rispondere in modi
diversi (una pedalata non produce sempre lo stesso effetto). Rigiocando la
partita si ottiene un numero diverso. [Serve allora il ritorno medio: quanto ci
si può aspettare di ottenere, in media, trovandosi in una certa situazione e
comportandosi in un certo modo]{.pt-matita}. È questa la quantità che misurano
le **funzioni valore** (*value functions*).

`````{tab} Elementare

Su quanto valga una situazione si possono fare due domande, e a ciascuna
risponde una funzione. La prima domanda è «quanto è buono trovarsi qui?», e la
risposta è il **valore di stato** $V$: la ricompensa totale che ti aspetti di
raccogliere partendo da questo stato. La seconda è «quanto è buono fare questa
mossa qui?», e la risposta è il **valore di stato-azione** $Q$: lo stesso
totale, calcolato fissando anche l'azione. In pratica $Q$ è spesso più utile,
perché confrontando i valori delle azioni in uno stato ti dice direttamente
quale conviene.

Quanto ti aspetti di raccogliere, però, dipende da come giochi: la stessa
casella vale poco per chi si muove a caso e molto per chi si muove bene. Non
esiste quindi un valore unico, ma uno per ogni strategia.

I due valori sono legati dalla strategia: il valore di una casella è la media
dei valori delle mosse che partono da lì, ciascuna pesata per la frequenza con
cui la strategia la sceglie. Per esempio, se da una casella partono una mossa
che vale $10$ e una che vale $4$, per chi le sceglie a caso, metà delle volte
ciascuna, la casella vale $0{,}5 \times 10 + 0{,}5 \times 4 = 7$; per chi gioca
sempre la migliore delle due, la stessa casella vale $10$.

Nei calcoli useremo il primo dei due, il valore di una casella per chi gioca al
meglio, che è il più breve da scrivere. Il valore di una mossa tornerà con il
*Q-learning*, l'algoritmo che consiste proprio nell'imparare questa $Q$.

`````

`````{tab} Superiore

Data una policy $\pi$, la **funzione valore di stato** e la **funzione valore
di stato-azione** sono

$$
V^\pi(s) = \mathbb{E}_\pi[\,G_t \mid S_t = s\,],
\qquad
Q^\pi(s,a) = \mathbb{E}_\pi[\,G_t \mid S_t = s,\ A_t = a\,].
$$

Il valore $V^\pi(s)$ è il ritorno atteso partendo da $s$ e seguendo poi $\pi$;
il valore $Q^\pi(s,a)$ fissa la prima azione ad $a$ e da lì in poi segue $\pi$.
Le due funzioni sono legate dalla relazione
$V^\pi(s) = \sum_a \pi(a\mid s)\, Q^\pi(s,a)$.

Sutton e Barto scrivono questi due valori in minuscolo, $v_\pi$ e $q_\pi$, e
riservano il maiuscolo $Q_t$ alla stima di cui l'algoritmo dispone al tempo $t$.
Usiamo il maiuscolo per entrambi, come fa la letteratura sul Q-learning:
$Q^\pi$ e $Q^*$ indicano il valore vero, mentre $Q$ senza apice, come $Q_t(a)$
nei bandit, indica la stima che l'agente conserva in una tabella. Nei bandit,
dove lo stato manca, il valore vero resta $q_*(a)$, come in Sutton e Barto.

`````

## L'equazione di Bellman: ogni valore si appoggia al successivo

L’**equazione di Bellman** lega il valore di uno stato al valore degli stati che
lo seguono. Il ritorno, infatti, [si scompone in due parti: la ricompensa del
passo successivo e il ritorno scontato che viene dopo]{.pt-matita}. Della
seconda parte basta conoscere il valore atteso, e in questo modo non serve più
sommare da capo infinite ricompense.

`````{tab} Elementare

Il valore della casella in cui ti trovi è uguale alla ricompensa che ottieni al
prossimo passo, più il valore scontato della casella in cui arrivi. È come una
scala, in cui ogni gradino è definito a partire dal successivo. La
regola vale per qualunque strategia, usando i valori di quella strategia: chi
gioca a caso ha la sua scala, chi gioca bene ne ha un'altra. Per chi gioca al
meglio, in particolare, la ricompensa e la casella d'arrivo sono quelle della
mossa migliore.

Quando la strategia lascia qualcosa al caso, o quando il mondo risponde alla
stessa mossa in modi diversi, la ricompensa e la casella d'arrivo non sono più
un numero e una casella: sono diverse possibilità, ciascuna con la sua
probabilità. Il gradino si calcola allora come una media, pesando ogni
possibilità per la frequenza con cui si presenta. Per esempio, se una mossa
sette volte su dieci porta in una casella che vale $10$ e tre volte su dieci
scivola in una casella che vale $0$, la casella d'arrivo vale in media
$0{,}7 \times 10 + 0{,}3 \times 0 = 7$.

Nel labirinto, il valore della casella accanto all'uscita è alto perché
*l'uscita* vale molto. Da lì il valore risale di un passo, alla casella che
precede quella accanto all'uscita, poi alla casella ancora precedente, e così
via, gradino dopo gradino, fino alla partenza. Il premio resta dov'è: a
spostarsi è l'informazione che il premio esiste.

`````

`````{tab} Superiore

Scomponendo il ritorno come $G_t = R_{t+1} + \gamma\, G_{t+1}$ e prendendo
l'attesa condizionata a $S_t = s$ si ottiene

$$
V^\pi(s) = \mathbb{E}_\pi[R_{t+1} \mid S_t = s]
+ \gamma\, \mathbb{E}_\pi[G_{t+1} \mid S_t = s].
$$

Nell'ultimo termine condizioniamo prima anche rispetto a $S_{t+1}$, applicando
la legge delle attese iterate. Per la proprietà di Markov, e poiché né $\pi$ né
$P$ dipendono dal tempo, una volta noto $S_{t+1} = s'$ il futuro non dipende più
da $S_t$; di conseguenza
$\mathbb{E}_\pi[G_{t+1} \mid S_{t+1} = s',\, S_t = s] = V^\pi(s')$. Si ottiene
così l'equazione di Bellman per $V^\pi$:

$$
V^\pi(s) = \mathbb{E}_\pi\!\left[\, R_{t+1} + \gamma\, V^\pi(S_{t+1})
\;\middle|\; S_t = s \,\right],
$$

che, esplicitando policy e transizioni, diventa

$$
V^\pi(s) = \sum_{a} \pi(a\mid s) \sum_{s'} P(s'\mid s,a)
\big[\,r(s,a) + \gamma\, V^\pi(s')\,\big].
$$

L'equazione analoga per $Q^\pi$ si ottiene con la stessa scomposizione,
fissando la prima azione:

$$
Q^\pi(s,a) = \sum_{s'} P(s'\mid s,a)
\Big[\,r(s,a) + \gamma \sum_{a'} \pi(a'\mid s')\, Q^\pi(s',a')\,\Big].
$$

Si noti che nelle parentesi quadre il valore della coppia successiva compare
come una media, pesata con le probabilità con cui $\pi$ sceglie. Se invece di
calcolare le somme si usa un campione, cioè uno stato $s'$ restituito
dall'ambiente e un'azione $a'$ estratta da $\pi$, si ottiene l'aggiornamento di
SARSA, descritto nella
{doc}`pagina su Q-learning e differenze temporali
</ReinforcementLearning/q-learning>`.

Entrambe le equazioni definiscono sistemi lineari: relazioni di
consistenza fra il valore di uno stato (o di una coppia stato-azione) e il
valore dei suoi successori. Su di esse si fondano la programmazione dinamica e
le differenze temporali, dalla *value iteration* e dalla *policy iteration*
fino al *Q-learning*; i metodi Monte Carlo stimano gli stessi valori
senza ricorrere alla ricorsione.

`````

## Value iteration: l'equazione diventa algoritmo

L'equazione di Bellman stabilisce quali relazioni devono soddisfare i valori
corretti, ma non dice come trovarli, e all'inizio i valori non sono noti. Il
primo metodo per trovarli usa l'equazione come regola di aggiornamento: per ogni
stato si calcola il valore richiesto dall'equazione, usando le stime presenti in
quel momento negli stati d'arrivo, e si ripete il calcolo finché le stime non si
assestano. Il procedimento si chiama **value iteration** («iterazione dei
valori»), ed è con questo nome inglese che lo si incontra ovunque.

Con questa idea Bellman inaugurò la **programmazione dinamica**
{cite}`bellman1957dynamic`. Le due parole del nome non spiegano il metodo, e
Bellman ne era consapevole: le scelse anche perché suonavano innocue a chi
doveva finanziarlo. Ancora oggi, però, indicano un modo di procedere ben
preciso, che consiste nel risolvere un problema grande riutilizzando le
soluzioni già trovate per i problemi più piccoli di cui è composto.

`````{tab} Elementare

Nel labirinto si procede così. Scrivi $0$ su ogni casella. Poi, casella per
casella, considera tutti i movimenti possibili e chiediti: "quanto rende
ciascuno, sommando la ricompensa immediata al valore scontato della casella in
cui finirei?". Sulla casella scrivi il risultato della mossa migliore, perché il
valore che stai calcolando è quello di chi gioca al meglio. Finito il giro,
ricomincia da capo con i numeri nuovi, e poi ancora, finché i numeri smettono
di muoversi. A quel punto [ogni casella porta il suo valore vero, e da questi
valori si ricava la strategia migliore]{.pt-matita}: in ogni casella, scegli la
mossa che rende di più.

I numeri da cui si comincia, inoltre, non influiscono sul risultato: partendo da
cento su ogni casella invece che da zero servono molti più giri, ma i numeri su
cui ci si ferma sono gli stessi. Con le leve dei bandit il numero di partenza
contava parecchio, perché decideva quali leve l'agente avrebbe provato. Qui
nessuno sceglie che cosa guardare: a ogni giro si ricalcolano tutte le caselle,
e l'effetto del punto di partenza si attenua giro dopo giro.

I numeri nuovi si scrivono su un foglio nuovo guardando quello vecchio, che non
si corregge mentre lo si legge. Dentro un giro, quindi, i numeri che leggi sono
sempre quelli con cui il giro è cominciato, anche per una casella che nel
frattempo hai già riscritto sul foglio nuovo.

`````

`````{tab} Superiore

Partendo da una stima arbitraria $V_0$ (di solito nulla), si itera

$$
V_{k+1}(s) = \max_{a} \sum_{s'} P(s'\mid s,a)
\big[\,r(s,a) + \gamma\, V_k(s')\,\big],
$$

dove $V_k$ è la stima dei valori al passo $k$. Si tratta dell'equazione di
Bellman in cui la media pesata dalla policy è sostituita da un $\max$ sulle
azioni. Il punto fisso dell'iterazione soddisfa l’**equazione di ottimalità di
Bellman**,
$V^*(s) = \max_a \sum_{s'} P(s'\mid s,a)\big[r(s,a) + \gamma\, V^*(s')\big]$,
dove $V^*(s) = \max_\pi V^\pi(s)$ è il valore della migliore policy possibile
(esiste una policy che raggiunge questo massimo in tutti gli stati
contemporaneamente). Per le coppie stato-azione la forma corrispondente è
$Q^*(s,a) = \sum_{s'} P(s'\mid s,a)\big[r(s,a) +
\gamma \max_{a'} Q^*(s',a')\big]$,
con $V^*(s) = \max_a Q^*(s,a)$, ed è da questa forma che parte il Q-learning.

Se $\gamma < 1$, stati e azioni sono finiti e le ricompense limitate, la
convergenza è garantita. Indicato con $\mathcal{B}$ l'operatore che trasforma
$V_k$ in $V_{k+1}$, infatti, per due funzioni qualsiasi $U$ e $W$ vale

$$
\|\mathcal{B}U - \mathcal{B}W\|_\infty \le \gamma\, \|U - W\|_\infty,
\qquad \|U\|_\infty = \max_s |U(s)| :
$$

per dimostrarlo basta la disuguaglianza
$|\max_a x_a - \max_a y_a| \le \max_a |x_a - y_a|$,
insieme al fatto che le $P(s'\mid s,a)$ sommano a $1$. L'operatore $\mathcal{B}$
è quindi una **contrazione** di fattore $\gamma$ nella norma del massimo, e per
il teorema di punto fisso di Banach [ha un unico punto fisso, $V^*$, al quale
l'iterazione converge da qualunque inizializzazione]{.pt-matita}, con
$\|V_k - V^*\|_\infty \le \gamma^k \|V_0 - V^*\|_\infty$
{cite}`bellman1957dynamic` {cite}`sutton2018reinforcement`.

La stessa disuguaglianza fornisce anche un criterio di arresto: se
$\|V_{k+1} - V_k\|_\infty < \kappa(1-\gamma)/(2\gamma)$, la policy greedy
rispetto a $V_{k+1}$ perde al più $\kappa$ rispetto alla policy ottima. Ogni
passata richiede $O(|\mathcal{S}|^2 |\mathcal{A}|)$ operazioni. Nei compiti
episodici con $\gamma = 1$ il fattore di contrazione scompare, e la garanzia va
cercata altrove. Basta che ogni policy raggiunga con probabilità $1$ uno stato
terminale; la condizione si può poi indebolire, chiedendo solo che almeno
una policy ci arrivi e che ogni policy che non ci arriva accumuli, a partire da
qualche stato, ricompensa $-\infty$. È il quadro dei problemi di cammino minimo
stocastico.

Una volta ottenuto $V^*$, la policy ottima è quella *greedy*, che in ogni stato
sceglie l'azione che realizza il massimo di
$\sum_{s'} P(s'\mid s,a)\,[\,r(s,a) + \gamma\, V^*(s')\,]$; per calcolare questo
massimo, però, serve il modello. Con i valori delle azioni il modello
non serve, perché la policy $\pi^*(s) = \arg\max_a Q^*(s,a)$ si legge
direttamente dalla tabella. Per questo motivo, quando il modello manca, si
stimano i valori delle azioni.

`````

## La value iteration all'opera

Applichiamo ora la value iteration all'MDP in miniatura della {numref}`fig-mdp`,
con uno sconto di $0{,}9$. Le transizioni sono deterministiche: la stessa mossa
porta sempre nella stessa casella, e non c'è da calcolare alcuna media fra esiti
diversi. La regola di aggiornamento si legge quindi in modo diretto, "la
ricompensa della mossa più $0{,}9$ volte il valore della casella in cui si
arriva", e in ogni casella si tiene la mossa che dà il risultato più alto.

L'obiettivo $s_2$ vale sempre $0$, perché lì la partita è finita e non resta più
niente da raccogliere. Anche sulle altre due caselle si comincia scrivendo $0$,
come semplice punto di partenza.

`````{tab} Elementare

Vale la regola del foglio nuovo: dentro un giro si leggono i numeri con cui il
giro è cominciato, e l'ordine in cui si visitano le caselle non conta.

Primo giro. Cominciamo da $s_1$, la casella accanto all'obiettivo. Scendere dà
subito $10$ e porta nell'obiettivo, che vale $0$, per un totale di
$10 + 0{,}9 \times 0 = 10$. Tornare indietro dà $-1$ e porta in $s_0$, che per
ora vale $0$, per un totale di $-1 + 0{,}9 \times 0 = -1$. La mossa migliore è
scendere, e su $s_1$ scriviamo $10$.

Passiamo a $s_0$. Salire dà $0$ e porta in $s_1$, che sul foglio vecchio vale
ancora $0$: abbiamo appena scritto il $10$ sul foglio nuovo, e in questo giro
non si legge. Salire rende quindi $0$, mentre restare fermi dà $-1$ e lascia in
$s_0$, che vale $0$: in tutto rende $-1$. Conviene salire, e su $s_0$ scriviamo
$0$. Il valore del premio è entrato in $s_1$, ma non è ancora arrivato in $s_0$.

Secondo giro. Su $s_1$ non cambia niente: resta $10$. Su $s_0$,
invece, salire porta ora in una casella che vale $10$, e rende
$0 + 0{,}9 \times 10 = 9$, contro il $-1$ di restare fermi: scriviamo $9$. Il
valore del premio ha fatto un altro passo all'indietro.

Terzo giro. Rifacendo gli stessi calcoli, nessun numero cambia più. Da $s_0$
salire rende ancora $9$, mentre restare fermi dà $-1$ e lascia in una casella
che ora vale $9$, e rende quindi $-1 + 0{,}9 \times 9 = 7{,}1$: è meno di $9$, e
la mossa migliore resta salire. Da $s_1$ scendere rende ancora $10$, mentre
tornare dà $-1$ e porta in $s_0$, che vale $9$, e rende anch'esso
$-1 + 0{,}9 \times 9 = 7{,}1$.

Le due mosse scartate, restare fermi e tornare indietro, rendono lo stesso
perché danno entrambe $-1$ e finiscono entrambe in una casella che vale $9$: il
calcolo è identico. A questo punto i numeri si sono fermati, e il lavoro è
finito. È questo il senso di «finché non si assestano», e infatti nella tabella
dei giri le ultime due righe sono uguali.

| dopo il giro | $s_0$ vale | $s_1$ vale | $s_2$ vale |
|:-------------|:----------:|:----------:|:----------:|
| all'inizio   | $0$        | $0$        | $0$        |
| primo        | $0$        | $10$       | $0$        |
| secondo      | $9$        | $10$       | $0$        |
| terzo        | $9$        | $10$       | $0$        |

`````

`````{tab} Superiore

Prima iterazione. In $s_1$ l'azione scendere dà $10 + 0{,}9 \times 0 = 10$,
mentre tornare dà $-1 + 0{,}9 \times 0 = -1$; il massimo si ottiene scendendo,
quindi $V_1(s_1) = 10$. In $s_0$ salire dà $0 + 0{,}9 \times 0 = 0$ e restare
$-1 + 0{,}9 \times 0 = -1$, quindi $V_1(s_0) = 0$. Il $+10$ dell'obiettivo si è
propagato a $s_1$, ma non ha ancora raggiunto $s_0$.

Seconda iterazione. In $s_1$ non cambia nulla, e $V_2(s_1) = 10$. In $s_0$,
però, salire dà ora $0 + 0{,}9 \times 10 = 9$, contro il $-1$ di restare, quindi
$V_2(s_0) = 9$. Il valore dell'obiettivo si è propagato di un altro passo
all'indietro, verso lo stato iniziale.

Terza iterazione. Nessun valore cambia più: da $s_0$ salire dà ancora $9$,
mentre restare darebbe $-1 + 0{,}9 \times 9 = 7{,}1$; da $s_1$ scendere dà
ancora $10$, mentre tornare darebbe $-1 + 0{,}9 \times 9 = 7{,}1$. Si ha quindi
$V_3(s_0) = 9$ e $V_3(s_1) = 10$. L'iterazione ha raggiunto il punto fisso, che
è $V^*$, il valore della policy ottima.

|        | $V(s_0)$ | $V(s_1)$ | $V(s_2)$ |
|:-------|:--------:|:--------:|:--------:|
| $k=0$  | $0$      | $0$      | $0$      |
| $k=1$  | $0$      | $10$     | $0$      |
| $k=2$  | $9$      | $10$     | $0$      |
| $k=3$  | $9$      | $10$     | $0$      |

`````

Quando i numeri smettono di cambiare, quelli ottenuti sono i valori veri:
dicono, per ogni casella, quanto ci si può aspettare di raccogliere da lì in
avanti giocando al meglio. La strategia migliore si legge dalle mosse che hanno
dato il risultato più alto (da $s_0$ salire, da $s_1$ scendere), ed è la stessa
che si intuiva a colpo d'occhio guardando la figura. Ora, però, è il risultato
di un calcolo, che un computer può ripetere identico su un milione di caselle.

Il calcolo, d'altra parte, ha un limite, ed è per superarlo che esiste il
{doc}`deep reinforcement learning </DeepReinforcementLearning/overview>`. I
valori stanno in una tabella, che si può scrivere solo finché le situazioni si
possono elencare, e ci sono giochi comunissimi in cui elencarle non è possibile.

Gli scacchi, ad esempio, hanno circa $4{,}8 \times 10^{44}$ posizioni legali,
dove $10^{44}$ è il modo abbreviato di scrivere «uno seguito da quarantaquattro
zeri». Il Go, che si gioca sugli incroci di una griglia di diciannove righe per
diciannove colonne, ne ha circa $2{,}08 \times 10^{170}$. Entrambi i conteggi
si devono al matematico John Tromp e ai suoi collaboratori: quello del Go, del
2016, è esatto, con tutte le sue centosettantuno cifre, mentre quello degli
scacchi, del 2021, è una stima.

Consideriamo ora un solo fotogramma di un videogioco Atari, nella forma ridotta
che usavano gli agenti che imparavano a giocare guardando lo schermo:
niente colori, solo sfumature di grigio, e una griglia di $84$ pixel per $84$
(i pixel sono i puntini di cui è fatta l'immagine). Chi progettò quegli agenti
scelse questa misura, abbastanza piccola da essere maneggevole e abbastanza
grande da lasciar vedere ancora qualcosa. I pixel sono $7056$, e
ciascuno può assumere uno di $256$ livelli di grigio, dal nero al bianco.

Le combinazioni si contano moltiplicando. Due pixel con $256$ grigi ciascuno
danno $256 \times 256$ immagini diverse, tre pixel ne danno
$256 \times 256 \times 256$, e settemila pixel danno $256$ moltiplicato per sé
stesso settemila volte, che si scrive $256^{7056}$. È un numero di quasi
diciassettemila cifre, mentre per contare tutti gli atomi dell'universo
osservabile ne basta un'ottantina. In mondi come questi una tabella non sarebbe
soltanto lenta da riempire: sarebbe impossibile da scrivere, perché avrebbe più
caselle di quanti atomi contenga l'universo. Al confronto, un milione di stati
è poco.

L'esempio a tre caselle mostra che [il valore del premio non resta fermo, ma
risale di una casella per iterazione]{.pt-matita}, come un'onda che parte dal
traguardo e procede all'indietro. Su tre stati quell'onda si esaurisce in due
passi e c'è poco da osservare; su una griglia il fenomeno si vede meglio, come
mostra la {numref}`fig-iterazione-valore`.

Il labirinto della figura è diverso da quello a tre caselle. Qui l'obiettivo,
indicato dalla stella, dà $+1$, i passi non tolgono punti, le due caselle scure
sono muri, e lo sconto vale ancora $0{,}9$. Con queste regole i numeri dentro le
caselle si leggono facilmente. La casella da cui basta una mossa per arrivare
all'obiettivo vale $1{,}00$, cioè il premio pieno, e ogni passo all'indietro
moltiplica il valore per $0{,}9$, perché lo stesso premio arriva un passo più
tardi: $0{,}90$, poi $0{,}81$, e così via.

Dopo sei iterazioni i numeri si fermano, e sei sono anche i passi che separano
dall'obiettivo le due caselle più lontane, quella in basso a sinistra e quella
subito sotto il muro più in alto. Lo si verifica contando i passi sul disegno,
aggirando i muri.

```{figure} ../figures/iterazione-valore.gif
:name: fig-iterazione-valore
:alt: Animazione di un mondo a griglia 4x4 con due muri e una casella obiettivo contrassegnata da una stella in alto a destra. A ogni iterazione k i valori delle caselle si aggiornano e la colorazione, che parte dall'obiettivo, si propaga verso le caselle sempre più lontane fino a riempire la griglia.
:width: 90%

La stessa procedura su un mondo a griglia $4\times4$. Il valore parte
dall'obiettivo e risale la griglia di una casella per iterazione, aggirando i
muri, finché i numeri smettono di muoversi; la casella dell'obiettivo non porta
numeri perché lì la partita è finita. A destra, il contatore delle iterazioni e
la regola scritta in simboli: il valore nuovo di una casella è, fra tutte le
mosse possibili, la migliore fra «la ricompensa della mossa, più lo sconto per
il valore vecchio della casella dove si finisce».
```

Che le iterazioni siano sei, però, vale solo in un mondo come questo, in cui
ogni mossa porta sempre nella stessa casella e il premio si trova tutto sul
traguardo. Quando le mosse hanno esito incerto, cioè quando la stessa mossa a
volte riesce e a volte no, di regola il calcolo non raggiunge mai i valori veri,
ma vi si avvicina a ogni iterazione.

Chiamiamo errore di una casella la distanza fra il numero che porta e il suo
valore vero. Il numero nuovo di una casella si calcola a partire dai numeri
delle caselle d'arrivo moltiplicati per lo sconto, e insieme a quei numeri
entrano nel calcolo anche i loro errori, moltiplicati anch'essi per lo sconto.
Di conseguenza, a ogni iterazione l'errore più grande della griglia diventa al
più nove decimi del suo valore precedente.

Dopo dieci iterazioni dell'errore iniziale resta al più il 35% ($0{,}9$
moltiplicato per sé stesso dieci volte), dopo venti al più il 12%. Il calcolo si
ferma quando, da un'iterazione all'altra, i numeri cambiano meno di una soglia
fissata in anticipo. Con le mosse certe come con quelle incerte, il valore non
raggiunge tutte le caselle nello stesso momento, ma si propaga di una casella
per iterazione.

## Policy iteration: valutare e migliorare, a turni

La value iteration riunisce in un unico aggiornamento due operazioni: stimare il
valore degli stati e scegliere le azioni migliori. La **policy iteration**, che
si deve a Ronald Howard {cite}`howard1960dynamic`, separa le due operazioni e le
alterna: prima *valuta* completamente la policy corrente, poi la *migliora*, e
quindi ricomincia.

`````{tab} Elementare

Restiamo nel labirinto. Si parte da una strategia qualsiasi, anche la più
sciocca: in ogni casella c'è una freccia che dice dove andare. Il primo tempo è
la **pagella**: tenendo ferme le frecce, calcoli con pazienza quanto rende
partire da ogni casella, e ripeti il calcolo finché i numeri non si assestano.

Il secondo tempo è la **correzione**: con la pagella davanti scorri le caselle
una per una e, per ogni freccia possibile, sommi il punteggio della mossa e il
valore scontato della casella in cui porta. Dove un'altra freccia rende più di
quella attuale, giri la freccia. Poi rifai la pagella per le frecce nuove,
correggi di nuovo, e così via.
[Quando un giro di correzioni non cambia più nessuna freccia, quella è la
strategia migliore possibile]{.pt-matita}.

Si potrebbe però restare bloccati in una strategia mediocre che nessuna
correzione riesce a migliorare? Non succede, e lo garantisce un teorema: in
questo tipo di problema, se in nessuna casella una freccia diversa rende di
più, allora non esiste nemmeno un cambiamento di molte frecce insieme che
renda di più. Il controllo casella per casella, che sembra miope, basta dunque
a trovare la strategia migliore.

Il procedimento, inoltre, non va avanti all'infinito. I modi di disporre le
frecce sono tanti ma in numero finito, ogni giro ne produce uno migliore del
precedente, e una lista finita non si può risalire per sempre.

Rispetto al procedimento che riscrive tutti i numeri a ogni giro, la differenza
sta nel ritmo. Là ogni giro era leggero, con un'occhiata sola per casella, e i
giri erano tanti; qui i giri sono pochi, spesso una manciata, ma ciascuno
contiene una pagella completa, che è un lavoro lungo.

`````

`````{tab} Superiore

Il metodo alterna due passi. Il primo è la **valutazione**: data la policy
$\pi$, si calcola $V^\pi$ risolvendo il sistema lineare dell'equazione di
Bellman. In forma vettoriale il sistema si scrive
$\mathbf{v}^\pi = \mathbf{r}^\pi + \gamma\, \mathbf{P}^\pi \mathbf{v}^\pi$,
dove $\mathbf{v}^\pi$ è il vettore dei valori, $\mathbf{r}^\pi$ quello delle
ricompense attese sotto $\pi$ e $\mathbf{P}^\pi$ la matrice di transizione fra
stati indotta da $\pi$. Ne segue
$\mathbf{v}^\pi = (\mathbf{I} - \gamma\, \mathbf{P}^\pi)^{-1} \mathbf{r}^\pi$,
dove l'inversa esiste perché $\mathbf{P}^\pi$ è stocastica e il raggio spettrale
di $\gamma\, \mathbf{P}^\pi$ non supera $\gamma < 1$.

La soluzione per eliminazione richiede $O(|\mathcal{S}|^3)$ operazioni, e per
questo, quando gli stati sono molti, la valutazione si esegue in modo iterativo
fino a convergenza. L'operatore $\mathcal{B}^\pi$, che aggiorna $V_k$ senza il
$\max$, è infatti anch'esso una contrazione di fattore $\gamma$ nella norma del
massimo, e la sua iterazione converge a $V^\pi$. L'aggiornamento si può anche
eseguire sul posto, usando subito i valori già ricalcolati nella stessa
passata: il metodo converge ugualmente, e di solito più in fretta
{cite}`sutton2018reinforcement`.

Il secondo passo è il **miglioramento**: si rende la policy *greedy* rispetto
ai valori appena calcolati,

$$
\pi'(s) = \arg\max_{a} \sum_{s'} P(s'\mid s,a)
\big[\,r(s,a) + \gamma\, V^\pi(s')\,\big].
$$

Il teorema di miglioramento della policy (*policy improvement theorem*) afferma
che, se $Q^\pi(s,\pi'(s)) \ge V^\pi(s)$ in ogni stato, allora
$V^{\pi'}(s) \ge V^\pi(s)$ in ogni stato. La dimostrazione consiste in
un'espansione ripetuta,

$$
V^\pi(s) \le Q^\pi(s,\pi'(s))
= \mathbb{E}_{\pi'}\big[R_{t+1} + \gamma\, V^\pi(S_{t+1}) \mid S_t = s\big],
$$

in cui al secondo termine si applica di nuovo la stessa disuguaglianza, passo
dopo passo, finché non resta l'attesa del ritorno sotto $\pi'$.

La policy greedy soddisfa la condizione per costruzione, e il miglioramento è
stretto in almeno uno stato finché $\pi$ non è ottima. Poiché in un MDP finito
le policy deterministiche sono in numero finito, [l'alternanza termina sulla
policy ottima in un numero finito di iterazioni]{.pt-matita}: al più
$|\mathcal{A}|^{|\mathcal{S}|}$, e in pratica pochissime
{cite}`sutton2018reinforcement`.

La terminazione richiede però una cautela. Se il $\arg\max$ ha azioni a pari
merito e ogni volta ne sceglie una diversa, l'algoritmo può oscillare per sempre
fra policy ugualmente buone. Per evitarlo si cambia azione solo quando la
nuova è strettamente migliore, oppure ci si ferma quando $V^\pi$ smette di
cambiare.

Rispetto alla value iteration si ha un compromesso classico. La policy
iteration converge in *meno* iterazioni, ma ciascuna contiene una valutazione
completa, che è costosa: richiede di risolvere un sistema di $|\mathcal{S}|$
equazioni, o molte passate. La value iteration esegue iterazioni molto più
economiche, con una sola passata e il $\max$, ma ne richiede di più. Anzi, la
value iteration si può interpretare come una policy iteration troncata, che
interrompe la valutazione dopo un solo passo.

L'alternanza fra valutazione e miglioramento, completa o troncata, sincrona o
sul posto, prende il nome di *generalized policy iteration*, e Sutton e Barto vi
riconoscono lo schema di quasi tutti i metodi di reinforcement learning
{cite}`sutton2018reinforcement`.

`````

I due metodi portano alla stessa policy ottima: la policy iteration con poche
iterazioni, ciascuna con una valutazione completa, la value iteration con molte
iterazioni leggere. Nella pratica si usano anche soluzioni intermedie, in cui
la valutazione si interrompe dopo poche passate invece di arrivare fino in fondo
(*modified policy iteration*).

In codice i due algoritmi occupano poche righe. Sul mondo a tre caselle della
{numref}`fig-mdp` la value iteration ripete il calcolo del massimo su tutte le
caselle, mentre la policy iteration parte dalla strategia peggiore, quella che
resta ferma e torna indietro, e alterna valutazione e correzione.

```python
import numpy as np

gamma = 0.9
# Il mondo della figura: s0, s1 e l'obiettivo s2, che chiude la partita.
# In ogni casella la mossa 0 va verso l'obiettivo, la mossa 1 no.
P = np.zeros((2, 3, 3))                 # P[a, s, s'] = P(s' | s, a)
r = np.zeros((3, 2))                    # r[s, a] = ricompensa attesa r(s, a)
P[0, 0, 1], r[0, 0] = 1, 0              # s0, su:    si va in s1, r = 0
P[1, 0, 0], r[0, 1] = 1, -1             # s0, resta: si resta in s0, r = -1
P[0, 1, 2], r[1, 0] = 1, 10             # s1, giù:   si arriva in s2, r = +10
P[1, 1, 0], r[1, 1] = 1, -1             # s1, torna: si torna in s0, r = -1
P[:, 2, 2] = 1                          # da s2 non si esce e non si incassa
NOMI = [["su", "resta"], ["giù", "torna"]]

def valori_mosse(V):
    """Q(s, a) = r(s, a) + gamma * somma su s' di P(s' | s, a) V(s')."""
    return r + gamma * np.einsum("ast,t->sa", P, V)

print("value iteration       V(s0)  V(s1)  V(s2)")
V = np.zeros(3)
for iterazione in range(1, 4):
    V = valori_mosse(V).max(axis=1)     # in ogni casella, la mossa migliore
    print(f"  iterazione {iterazione}      " + "".join(f"{v:7.2f}" for v in V))

print("policy iteration")
pi = np.array([1, 1, 0])                # si parte da "resta" e "torna"
caselle = np.arange(3)
while True:
    # valutazione: si risolve (I - gamma P_pi) v = r_pi
    V = np.linalg.solve(np.eye(3) - gamma * P[pi, caselle], r[caselle, pi])
    print(f"  {NOMI[0][pi[0]]:5} {NOMI[1][pi[1]]:5}       "
          + "".join(f"{v:7.2f}" for v in V))
    nuova = valori_mosse(V).argmax(axis=1)       # correzione: greedy su V
    if (nuova == pi).all():
        break
    pi = nuova
```

```text
value iteration       V(s0)  V(s1)  V(s2)
  iterazione 1         0.00  10.00   0.00
  iterazione 2         9.00  10.00   0.00
  iterazione 3         9.00  10.00   0.00
policy iteration
  resta torna        -10.00 -10.00   0.00
  su    giù            9.00  10.00   0.00
```

La value iteration si ferma alla terza iterazione, sugli stessi numeri del
calcolo fatto a mano. La policy iteration parte da una strategia che perde un
punto a ogni passo, per sempre, e il cui ritorno scontato vale $-10$ in tutte e
due le caselle; alla prima correzione raggiunge la strategia ottima e gli stessi
valori, e lì si ferma.

## Quando manca il modello dell'ambiente

Per sommare la ricompensa dell'azione al valore della casella d'arrivo, finora
abbiamo dato per scontato di *sapere in anticipo* dove porta ogni azione e quale
ricompensa produce, e questa è un'ipotesi molto forte. In altri termini, [la
value iteration e la policy iteration richiedono di avere in mano la
mappa]{.pt-matita}: per ogni mossa, dove si finisce (e con quali probabilità,
quando l'esito è incerto) e quale ricompensa si ottiene. È come pianificare un
viaggio con la cartina già aperta sul tavolo, e quella cartina corrisponde alle
regole che, nel {doc}`capitolo sulla ricerca
</Ricerca/quando-il-mondo-non-si-conosce>`, si potevano interrogare a volontà.

Il nome tecnico di questa mappa è **modello dell'ambiente**, ed è costituito
dalle probabilità di transizione $P(s'\mid s,a)$ e dalle ricompense attese
$r(s,a)$. Non va confuso con il «modello» di cui si parla altrove, la rete
neurale addestrata: qui la parola indica solo una descrizione di come
funziona il mondo. Un agente nel labirinto non dispone di questa descrizione, e
il mondo reale non la fornisce quasi mai: nessuno può dire a un agente, per ogni
mossa e in anticipo, con quale probabilità troverà traffico o come risponderà
l'avversario a Go.

Quando il modello manca, i valori si ricavano dall'esperienza, cioè giocando, e
le strade sono due. La prima usa le partite giocate per stimare il modello
stesso, le probabilità $P(s'\mid s,a)$ e le ricompense $r(s,a)$, e poi usa
quella stima per pianificare, per esempio con i due algoritmi di programmazione
dinamica: è l'approccio della {doc}`sezione sull'RL basato su modello
</DeepReinforcementLearning/model-based>`. La seconda strada stima i valori
direttamente, senza passare dal modello, e si può percorrere in due modi. Il
primo aspetta la fine di ogni partita, ed è quello dei {doc}`metodi Monte Carlo
<monte-carlo>`.

Il secondo modo non aspetta nemmeno la fine della partita. Dopo ogni singolo
passo l'agente guarda in quale stato è arrivato, legge la stima già associata a
quello stato (una stima provvisoria, forse sbagliata, ma l'unica disponibile) e
la usa per correggere subito la stima dello stato da cui era partito.

Correggere una stima con un'altra stima, anch'essa imperfetta, è l'idea
dell’**apprendimento per differenze temporali** (*temporal-difference
learning*), che prende il nome dalla correzione stessa: la differenza fra la
stima di un istante prima e quella di adesso. Se il metodo funzioni, e a quali
condizioni, lo mostra la sezione sul
{doc}`Q-learning e le differenze temporali <q-learning>`, che ne presenta
l'esempio più famoso.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il reinforcement learning si descrive con un ciclo solo: l'agente si trova in
  una situazione (il robot in una casella del labirinto), sceglie una mossa,
  arriva da qualche parte e riceve un punteggio. Poi si ricomincia.
- La situazione deve contenere tutto ciò che serve: come la foto di una
  partita a scacchi, deve permettere di prevedere come prosegue la partita, e
  quindi di decidere, senza bisogno di sapere come ci si è arrivati. Se la foto
  non basta si allarga l'inquadratura; dove non si può, come con le carte
  coperte degli altri, ci si fa un'idea di quali siano e si gioca comunque.
- La strategia è l'abitudine dell'agente (in questa casella vado a destra), che
  a volte funziona come un dado truccato, quando conviene provare altro. Il
  futuro pesa meno del presente: dieci euro oggi valgono più di dieci euro
  l'anno prossimo, e il fattore di sconto misura questa impazienza.
- Il valore di una casella è il punteggio che ci si aspetta di raccogliere da
  lì in avanti; il valore di una mossa è lo stesso punteggio, calcolato
  fissando anche la prima mossa. Ogni valore si appoggia al successivo come i
  gradini di una scala: è così che il valore del premio dell'uscita risale il
  labirinto, una casella per volta.
- Se la mappa è nota (dove porta ogni mossa e quale punteggio dà), i
  procedimenti sono due: aggiornare i numeri di tutte le caselle finché
  smettono di muoversi, oppure alternare pagella e correzione come fa un
  allenatore. Quando la mappa manca si impara giocando: o si ricostruisce la
  mappa e si rifanno i calcoli, oppure si stimano direttamente i valori, con
  partite intere (Monte Carlo) o con correzioni a ogni passo (differenze
  temporali).
- Tutti questi valori si conservano in una tabella con una casella per
  situazione, e la tabella si può scrivere finché le situazioni si possono
  elencare: un milione va benissimo, ma gli scacchi ne hanno circa cinque
  seguito da quarantaquattro zeri e il Go circa due seguito da centosettanta
  zeri. È questo il limite che il deep reinforcement learning esiste per
  superare.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un MDP $(\mathcal{S},\mathcal{A},P,r,\gamma)$ formalizza un agente che
  sceglie azioni, passa da uno stato all'altro e riceve ricompense.
- La proprietà di Markov: noti lo stato e l'azione presenti, lo stato
  successivo e la ricompensa non dipendono dal resto della storia.
- La policy $\pi(a\mid s)$ è la strategia dell'agente; senza indice di tempo
  basta a orizzonte infinito o senza scadenza, mentre a orizzonte finito $H$ la
  policy ottima dipende dai passi che mancano. Il ritorno scontato $G_t$ pesa il
  futuro con $\gamma$, e nei compiti continui l'alternativa allo sconto è la
  ricompensa media.
- $V^\pi$ e $Q^\pi$ misurano il ritorno *atteso*; l’equazione di Bellman li
  definisce in modo ricorsivo, ed è alla base degli algoritmi che stimano le
  funzioni valore.
- Se il modello ($P$ e $r$) è noto, value iteration e policy iteration
  calcolano i valori e la policy ottimi iterando l'equazione di Bellman. Quando
  il modello manca lo si può stimare dall'esperienza e pianificare sulla stima,
  oppure si possono imparare i valori direttamente, con i metodi Monte Carlo o
  con le differenze temporali; senza modello, inoltre, la policy greedy si
  ricava dai valori delle azioni, e non da quelli degli stati.
- L'intero impianto presuppone uno spazio $\mathcal{S}$ finito e abbastanza
  piccolo da riservare a ogni stato una casella di una tabella: $10^6$ stati si
  possono trattare, $10^{44}$ (scacchi) o $10^{170}$ (Go) no. È l'ipotesi che il
  deep reinforcement learning dovrà abbandonare.
```

`````
