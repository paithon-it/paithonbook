---
titolo_ricerca: "Q-learning: differenze temporali e SARSA"
descrizione: "Come funziona il Q-learning: l'apprendimento per differenze
  temporali, la formula di aggiornamento, l'esplorazione epsilon-greedy, SARSA e
  un labirinto."
---
# Q-learning e l'apprendimento per differenze temporali

Nel videogioco dell’{doc}`apertura del capitolo <overview>` premi i tasti, il
personaggio si muove e ogni tanto il punteggio sale, ma nessuno ti dice quale
delle decine di mosse fatte abbia meritato quei punti. A ogni mossa, però, il
gioco ti dà due informazioni: i punti guadagnati in quel momento e una schermata
nuova, di cui sai già più o meno quanto possa ancora rendere. Messe insieme,
queste due informazioni bastano a correggere l'idea che ti eri fatto della
schermata precedente, prima che la partita finisca.

## Imparare senza aspettare la fine: le differenze temporali

L'apprendimento per differenze temporali (TD) aggiorna le stime *durante* la
partita, a ogni passo: come riferimento usa la ricompensa appena ricevuta,
sommata alla stima che già si ha della situazione in cui si è arrivati. Il nome
e la teoria si devono a Richard Sutton, nel 1988 {cite}`sutton1988learning`, ma
l'idea è più antica: il programma per il gioco della dama di Samuel, con cui si
apre il {doc}`capitolo sul machine learning </MachineLearning/overview>`, già
spostava la valutazione di una posizione verso quella della posizione incontrata
più avanti nella partita {cite}`samuel1959some`.

`````{tab} Elementare

Stai stimando quanto durerà un viaggio in auto, e alla partenza dici "due ore".
Dopo mezz'ora sei più avanti del previsto, e il navigatore dice che manca
"un'ora e dieci". Per correggere la tua previsione non hai aspettato di
arrivare: hai usato una stima più recente per aggiornare quella vecchia.

In questo conto sta tutto il metodo, quindi lo svolgiamo per intero. La
previsione vecchia era di due ore, cioè centoventi minuti. La stima nuova è la
somma di due parti, il tratto già percorso e il tratto che resta: trenta minuti
già percorsi più settanta ancora da percorrere fanno cento minuti.

Fra la previsione vecchia e la stima nuova ci sono venti minuti di differenza, e
quei venti minuti sono l'errore: il viaggio andrà meglio del previsto, e la
previsione va abbassata. (Qui si stima un tempo, e una buona notizia lo fa
*scendere*; nel reinforcement learning si stima invece un punteggio, e una
buona notizia lo fa salire. Il meccanismo è lo stesso, e cambia soltanto la
grandezza che si conta.)

Il TD learning fa esattamente questo, e corregge la previsione un poco alla
volta. Il tratto già percorso, la prima delle due parti della stima nuova, è
l'unico dato vero: tiene la correzione ancorata alla realtà, invece che a
un'altra opinione.

L'altra parte, i settanta minuti che mancano, resta invece un'opinione, e se è
sbagliata spinge la correzione nella direzione sbagliata. Se ad esempio trenta
chilometri più avanti c'è un cantiere che il navigatore non conosce, la
previsione scende quando dovrebbe salire. Su una strada mai percorsa succede
spesso, e in generale [ogni stima che si appoggia a un'altra stima rischia di
sbagliare in questo modo]{.pt-matita}.

`````

`````{tab} Superiore

Sia $V(s)$ la stima del valore di uno stato $s$ sotto la policy che si sta
seguendo, cioè del ritorno scontato atteso partendo da quello stato e
continuando ad agire secondo quella policy. Osservata la transizione $s \to
s'$, con la sua ricompensa $r$, l'aggiornamento TD(0) è

$$
V(s) \leftarrow V(s) + \alpha\,\underbrace{\big[\,r + \gamma\,V(s') -
V(s)\,\big]}_{\text{errore TD}\;\delta} .
$$

Qui $\alpha \in (0,1]$ è il learning rate, $\gamma \in [0,1]$ il fattore di
sconto e $\delta$ l’**errore TD** (*TD error*). Il termine $r + \gamma V(s')$ è
una stima aggiornata di $V(s)$, costruita *usando la stima successiva* $V(s')$.
L'uso di una stima per aggiornarne un'altra prende il nome di *bootstrapping*,
ed è assente nei metodi Monte Carlo.

Il bersaglio non è più il ritorno osservato $G_t$, ma una sua approssimazione a
un passo, e ciò ha effetti di segno opposto. La varianza diminuisce, perché il
bersaglio contiene un solo termine casuale invece di una lunga somma; d'altra
parte [compare una distorsione, perché $V(s')$ è a sua volta una stima, e
all'inizio è sbagliata]{.pt-matita}. La distorsione, però, non è permanente.
Per una policy fissa e una tabella, TD(0) converge a $V^\pi$ con probabilità
$1$ sotto queste condizioni: ogni stato è visitato infinite volte; $\gamma < 1$,
oppure gli episodi terminano quasi certamente; i passi, contati sulle visite di
ciascuno stato, soddisfano le condizioni di Robbins-Monro viste sui bandit
{cite}`dayan1992convergence`.

A parità di dati, le due famiglie di metodi non convergono alla stessa stima.
Si consideri un insieme finito di episodi, ripresentato più volte fino a
convergenza (aggiornamento *batch*, con $\alpha$ abbastanza piccolo). Monte
Carlo converge ai valori che minimizzano l'errore quadratico sui ritorni
osservati; TD(0) converge invece al valore esatto dell'MDP di massima
verosimiglianza stimato da quegli episodi, detto stima di *certainty
equivalence* {cite}`sutton2018reinforcement`. Se il processo è markoviano, ci si
aspetta che questa seconda stima sbagli meno sui dati futuri, e ciò può
spiegare in parte, insieme alla minore varianza, perché TD impara spesso più in
fretta.

`````

## Q-learning: stimare il valore delle azioni

Come si è visto con i {doc}`metodi Monte Carlo <monte-carlo>`, senza un modello
dell'ambiente il valore di uno stato non basta per decidere: serve il valore di
ciascuna azione in quello stato. Il **Q-learning** stima proprio questo valore.
Lo ha formulato Chris Watkins nella tesi di dottorato del 1989
{cite}`watkins1989learning`, ed è rimasto uno degli algoritmi più noti del
campo.

`````{tab} Elementare

L'agente tiene una grande tabella, con una riga per ogni situazione in cui può
trovarsi e una colonna per ogni mossa possibile. All'incrocio fra una riga e una
colonna c'è un voto, che dice quanto conviene fare quella mossa in quella
situazione. Nelle formule questo voto si chiama $Q$, e da lì viene il nome
dell'algoritmo. La lettera risale alla tesi di Watkins, ed è rimasta; si
ricorda facilmente come l'iniziale di *quality*, la qualità di una mossa, anche
se il nome ufficiale della grandezza è «funzione valore di stato-azione».

All'inizio i voti sono tutti zero, perché l'agente non sa ancora nulla. Giocando
e ricevendo ricompense corregge i voti, e alla fine, per agire bene, gli basta
guardare la riga della situazione in cui si trova e scegliere la mossa con il
voto più alto.

Il fatto sorprendente è che l'agente può anche muoversi a caso, sbagliando di
proposito per esplorare, e imparare comunque quali sarebbero le mosse migliori:
[impara una cosa mentre ne fa un'altra]{.pt-matita}. Per questo il Q-learning
si dice *off-policy*, cioè "fuori dalla propria strategia".

Questo è possibile per il modo in cui l'agente corregge il voto di una mossa:
guarda in quale situazione è arrivato e usa il voto più alto di quella riga,
cioè quello della mossa migliore possibile da lì, non quello della mossa che
farà poi. Così, anche
se subito dopo tira un dado e sbaglia apposta, la correzione appena scritta
riguarda un giocatore che non sbaglia.

Se l'agente gioca abbastanza a lungo, i voti arrivano ai valori giusti, e una
dimostrazione lo garantisce. Ogni correzione, infatti, è un passo della value
iteration, fatto però con una sola partita invece che con la mappa
dell'ambiente, e facendo la media su tante partite il caso si annulla.

La dimostrazione, però, richiede alcune condizioni. Ogni mossa deve essere
provata molte volte in ogni situazione, non una o due, perché un voto corretto
due volte è affidabile quanto un numero tirato a sorte. La tabella deve poter
essere scritta per intero, riga per riga. Infine, la frazione della sorpresa di
cui si tiene conto deve diminuire man mano che si gioca. Nel labirinto su cui
l'agente verrà messo alla prova, il programma la tiene invece fissa, e può
permetterselo perché lì ogni mossa ha sempre lo stesso esito e il premio non
cambia.

Prendere sempre il voto più alto ha però un difetto. Un voto è la somma di una
frazione di ciascuna sorpresa ricevuta fino a quel momento. Se il premio o
l'esito di una mossa cambiano da una partita all'altra, cambiano anche le
sorprese. Per questo, anche in una riga in cui tutte e quattro le mosse valgono
zero, i voti scritti nella tabella oscillano un po’ attorno allo zero, ad
esempio $-0{,}2$, $+0{,}1$, $-0{,}3$, $+0{,}3$. Il più alto è $+0{,}3$, cioè
più del valore vero della riga.

In una singola riga può andare diversamente: se tutti e quattro i voti oscillano
verso il basso, anche il massimo resta sotto lo zero. In media, però, il
massimo di stime rumorose supera il massimo dei valori veri, perché fra quattro
numeri sbagliati il più alto tende a essere uno che ha sbagliato per eccesso. In
questo modo l'agente si fa un'idea un po’ troppo ottimistica delle proprie
mosse.

Il rimedio è tenere due tabelle, e a ogni correzione una sceglie e l'altra
giudica: la prima indica qual è la mossa migliore nella situazione d'arrivo, la
seconda dice quanto vale quella mossa. Se nella prima tabella un voto è uscito
troppo alto per puro caso, quella mossa viene scelta; il numero che entra nella
correzione, però, viene letto nella seconda tabella, dove quella mossa non ha
subito lo stesso errore, e così la sovrastima non passa.

A ogni correzione si tira a sorte quale delle due tabelle aggiornare, in modo
che imparino tutte e due e che ciascuna faccia a turno da giudice per l'altra.
Questo metodo si chiama **Double Q-learning**, cioè Q-learning a due tabelle.

`````

`````{tab} Superiore

Definiamo la **funzione valore di stato-azione ottima** (*optimal action-value
function*) $Q^*(s,a)$ come il ritorno scontato atteso quando in $s$ si esegue
$a$ e in seguito si segue la policy ottima. Questa funzione soddisfa
l'equazione di ottimalità di Bellman

$$
Q^*(s,a) = \mathbb{E}\big[\,R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1},a')
\;\big|\; S_t = s,\ A_t = a\,\big],
$$

dove il valore atteso è calcolato rispetto alla ricompensa e allo stato
d'arrivo, $S_{t+1} \sim P(\cdot \mid s, a)$.

Il Q-learning è off-policy perché il suo *target* usa $\max_{a'} Q(s',a')$, cioè
il valore dell'azione *migliore* nello stato successivo, qualunque sia l'azione
che l'agente sceglie poi effettivamente. In questo modo [l'algoritmo impara la
policy ottima anche mentre ne segue una esplorativa]{.pt-matita}.

Watkins e Dayan {cite}`watkins1992q` ne dimostrarono la convergenza sotto
ipotesi precise. In un MDP finito, con $Q$ tabellare, ricompense limitate e
sconto $\gamma < 1$, se ogni coppia $(s,a)$ è visitata infinite volte e i passi
soddisfano le condizioni di Robbins-Monro già viste sui bandit, $Q$ converge a
$Q^*$ con probabilità $1$. La più restrittiva fra queste ipotesi è la
rappresentazione tabellare, ed è il punto da cui parte il {doc}`deep
reinforcement learning </DeepReinforcementLearning/overview>`.

Si noti che le due somme delle condizioni di Robbins-Monro vanno prese sui
passaggi di ciascuna coppia, e non sul tempo globale. Detto $n^i(s,a)$ l'istante
in cui, per la $i$-esima volta, in $s$ si prova $a$, servono
$\sum_i \alpha_{n^i(s,a)} = \infty$ e $\sum_i \alpha^2_{n^i(s,a)} < \infty$ per
ogni $(s,a)$. La distinzione ha conseguenze concrete. Consideriamo
$\alpha_t = 1/t$ e una coppia visitata ai tempi $t = 2, 4, 8, \dots$: la somma
globale diverge, mentre la somma presa sui soli passaggi della coppia, che è
quella richiesta dal teorema, vale $\sum_{k \ge 1} 2^{-k} = 1$, e l'ipotesi non
è soddisfatta.

La convergenza ha una ragione precisa: il Q-learning è la value iteration in cui
il valore atteso è sostituito da un campione. L'operatore di ottimalità

$$
(\mathcal{B}Q)(s,a) = r(s,a)
+ \gamma \sum_{s'} P(s'\mid s,a)\, \max_{a'} Q(s',a')
$$

è infatti una contrazione di fattore $\gamma$ nella norma del massimo, per la
stessa disuguaglianza sul massimo usata nella value iteration, e il suo punto
fisso è $Q^*$. Il bersaglio $r + \gamma \max_{a'} Q(S_{t+1},a')$ è un campione
non distorto di questo operatore applicato alla stima corrente, e
l'aggiornamento è un passo di Robbins-Monro verso quel valore. Si tratta dunque
dell'approssimazione stocastica del punto fisso di una contrazione: è la strada
seguita dalle dimostrazioni di Jaakkola, Jordan e Singh
{cite}`jaakkola1994convergence` e di Tsitsiklis
{cite}`tsitsiklis1994asynchronous`, accanto a quella di Watkins e Dayan.

La garanzia vale per il caso **tabellare**. Se la tabella è sostituita da una
funzione approssimata, la dimostrazione non si estende, e l'approssimazione di
funzione, il bootstrapping e l'apprendimento off-policy, presenti insieme,
possono far divergere i valori anche con un approssimatore lineare. Il caso
classico è il controesempio di Baird, ripreso nella {doc}`sezione sul DQN
</DeepReinforcementLearning/dqn>` {cite}`sutton2018reinforcement`.

Il $\max$ nel target introduce inoltre una distorsione: applicato a stime
rumorose, il massimo è uno stimatore distorto verso l'alto del massimo dei
valori veri. Se ad esempio in uno stato tutte le azioni valgono zero, ma le
stime oscillano attorno allo zero, $\max_{a'}Q(s',a')$ ha valore atteso
positivo. Lo afferma la disuguaglianza di Jensen applicata al $\max$, che è una
funzione convessa:
$\mathbb{E}[\max_a \hat{Q}(s,a)] \ge \max_a \mathbb{E}[\hat{Q}(s,a)]$, e la
disuguaglianza è stretta non appena nessuna azione è quasi certamente la
migliore. Questo fenomeno è detto **bias di
massimizzazione** (*maximization bias*).

Il bias si riduce mantenendo due stime, $Q_A$ e $Q_B$, e usando l'una per
scegliere l'azione e l'altra per valutarla, con i ruoli estratti a caso a ogni
aggiornamento. È il *Double Q-learning*, proposto da Hado van Hasselt
{cite}`vanhasselt2010double`. Se $Q_B$ è non distorta e indipendente da $Q_A$,
il bersaglio $Q_B(s', \arg\max_{a'} Q_A(s',a'))$ ha un valore atteso che non
supera il massimo dei valori veri e può restarne al di sotto: la sovrastima
lascia così il posto a una possibile sottostima. Da questa idea nasce il Double
DQN.

`````

## La formula di aggiornamento

L'aggiornamento si scrive in una sola riga. Il valore stimato $Q(s,a)$
dell'azione $a$ nello stato $s$, cioè il suo voto, si sposta di una frazione
$\alpha$ verso un bersaglio. Il bersaglio è la ricompensa $r$ appena ricevuta
più il valore dell'azione migliore nello stato $s'$ in cui l'agente è arrivato,
scontato di $\gamma$. La differenza fra il bersaglio e la stima è l'errore TD,
o sorpresa.

`````{tab} Elementare

Scritta a parole, la riga è questa:

> voto nuovo = voto vecchio + tasso × (bersaglio − voto vecchio)

Questa riga ha la stessa forma della regola del {doc}`quaderno delle leve
<banditi>`: la stima vecchia più una frazione della sorpresa. Contiene quattro
elementi, e ognuno ha un nome che ritorna in ogni metodo che impara qualcosa.

- Il **voto vecchio**, cioè il numero scritto nella tabella per quella
  situazione e quella mossa.
- Il **bersaglio** (*target*, la parola che si incontra nel codice): quanto
  quella mossa sembra valere adesso, cioè il premio appena ricevuto più il voto
  migliore della riga in cui si è arrivati, ridotto dallo sconto. È una stima
  migliore della precedente, perché contiene un pezzo di realtà: il premio
  appena visto.
- La **sorpresa**, cioè la differenza fra il bersaglio e il voto vecchio: è
  positiva se la mossa è andata meglio del previsto, negativa se è andata
  peggio.
- Il **tasso di apprendimento** (*learning rate*), indicato nelle formule con la
  lettera greca $\alpha$ (alfa): è un numero fra zero e uno che dice di quanta
  parte della sorpresa tenere conto. Sulle leve lo stesso numero si chiamava
  passo. Se è vicino a zero, l'agente corregge poco alla volta ed è cauto; se è
  vicino a uno, a ogni sorpresa sostituisce quasi del tutto il voto vecchio con
  il bersaglio.

Resta lo sconto, la $\gamma$ (gamma) della {doc}`sezione sui processi
decisionali di Markov <mdp-valore>`, che stabilisce quanto pesa ciò che si potrà
ottenere in futuro rispetto al premio ricevuto subito. (I processi decisionali
di Markov, in sigla MDP, sono il modo di descrivere un ambiente in termini di
stati, mosse e ricompense.)

`````

`````{tab} Superiore

In simboli:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\Big[\,r + \gamma \max_{a'} Q(s',a') - Q(s,a)\,\Big].
$$

Il termine $r + \gamma \max_{a'} Q(s',a')$ è il **target TD**, cioè la stima
aggiornata del valore di $(s,a)$. In esso $r$ è la ricompensa *osservata* in
questa transizione, non la ricompensa attesa $r(s,a)$ del modello, che qui non
conosciamo; il termine $\gamma \max_{a'} Q(s',a')$ si pone a zero quando $s'$
è terminale, perché dopo uno stato terminale non arrivano altre ricompense.
Sottraendo la stima corrente $Q(s,a)$ si ottiene l'errore TD. Il learning rate
$\alpha \in (0,1]$ stabilisce quanto fidarsi della correzione, e un valore
piccolo produce passi cauti; il fattore di sconto $\gamma \in [0,1]$ pesa il
futuro: un valore vicino a $1$ rende l'agente lungimirante, uno vicino a $0$ lo
rende miope.

`````

Il Q-learning tabellare non richiede altro: nessuna rete neurale e nessun
gradiente, ma soltanto la tabella dei valori $Q$, aggiornata a ogni passo.

## Esplorare o sfruttare: la strategia $\varepsilon$-greedy

Se l'agente scegliesse sempre l'azione con il valore $Q$ più alto, potrebbe
fermarsi su una strategia peggiore di quella ottima, senza mai provare le azioni
che la migliorerebbero. Serve quindi un modo di esplorare, e il più semplice è
quello già usato per i bandit, $\varepsilon$-greedy.

`````{tab} Elementare

Si ritrova qui il dilemma del ristorante, e la soluzione è la stessa usata con
le leve: quasi sempre si sceglie la mossa che la tabella indica come migliore,
e con una piccola probabilità $\varepsilon$ si sceglie una mossa a caso.
All'inizio si esplora molto, poi $\varepsilon$ si riduce man mano che si
impara.

Il ritmo con cui la quota di esplorazione si riduce decide che cosa scoprirai.
Ceni fuori trenta volte al mese, e cominci con una novità su dieci: il primo
mese provi tre ristoranti nuovi. Se poi dimezzi la quota ogni mese, passi a una
novità e mezza, poi a tre quarti, e sommando tutti i mesi, da qui all'eternità,
arrivi a sei. Sono sei ristoranti nuovi in tutta la vita: gli altri non li
proverai mai, e se fra loro c'era il migliore della città non lo saprai.

Se invece dividi la quota per il numero dei mesi passati (metà il secondo mese,
un terzo il terzo, un decimo il decimo), la somma diventa tre più uno e mezzo
più uno più tre quarti, e così via: sedici novità in dieci anni e ventitré in un
secolo. Anche queste sembrano poche, ma [la somma della prima regola si ferma a
sei, quella della seconda non si ferma mai]{.pt-matita}, e prima o poi supera
qualunque numero fissato. In questo modo rallenti senza mai fermarti, e se
aspetti abbastanza finirai per provare ogni ristorante.

La seconda regola mantiene la promessa che i voti si assestino sui valori
giusti, perché quella promessa richiede che ogni mossa continui a essere
provata, senza un limite.
Qui la situazione è una sola, la città, e i mesi coincidono con le visite a
quella situazione; quando le situazioni sono più d'una, si divide per il numero
di volte in cui ci si è trovati in ciascuna di esse. La
prima regola si usa comunque, perché porta prima a risultati accettabili, a
patto di sapere che cosa si lascia indietro.

`````

`````{tab} Superiore

Data la tabella corrente, la policy $\varepsilon$-greedy sceglie

$$
a =
\begin{cases}
\text{azione casuale uniforme} & \text{con probabilità } \varepsilon,\\[4pt]
\arg\max_{a'} Q(s,a') & \text{con probabilità } 1-\varepsilon.
\end{cases}
$$

Un $\varepsilon$ costante garantisce un'esplorazione perpetua; in pratica, però,
si usa un decadimento (*decay*), spesso esponenziale, per avvicinarsi
gradualmente allo sfruttamento puro. [Il decadimento esponenziale sacrifica la
garanzia teorica]{.pt-matita}. La convergenza di Watkins e Dayan richiede
infatti che ogni coppia $(s,a)$ sia visitata infinite volte. Purché ogni stato
resti raggiungibile (perché gli episodi ripartono da stati estratti a caso, o
perché nell'MDP da ogni stato si arriva a ogni altro), per ottenerlo basta che
la somma degli $\varepsilon$ diverga sulle visite di ciascuno stato. Ciò accade,
ad esempio, con $\varepsilon \propto 1/n(s)$, dove $n(s)$ conta le visite a
quello stato; con il tempo globale al denominatore, invece, la somma può restare
finita: uno stato visitato ai tempi $t = 2^k$ raccoglie $\sum_k 2^{-k}$.

L'insieme delle due richieste, cioè visite infinite a ogni coppia e policy
greedy nel limite, prende il nome di **GLIE** (*greedy in the limit with
infinite exploration*). Con GLIE e con le condizioni sul passo richieste dal
teorema di Watkins e Dayan, SARSA converge alla policy ottima
{cite}`singh2000convergence`. Si noti che GLIE indica la coppia di requisiti, e
$\varepsilon \propto 1/n(s)$ è soltanto un modo comodo di soddisfarli. Con un
$\varepsilon$ che si spegne esponenzialmente, invece, le azioni esplorative sono
quasi certamente in numero finito, perché una serie geometrica di ragione
minore di uno ha somma finita; in pratica, però, questo compromesso si accetta.

`````

## SARSA: la variante on-policy

**SARSA** differisce dal Q-learning per un solo termine dell'aggiornamento: al
posto del valore dell'azione migliore nello stato d'arrivo,
$\max_{a'} Q(s',a')$, usa il valore $Q(s',a')$ dell'azione $a'$ che l'agente
esegue subito dopo. Il nome elenca i cinque elementi su cui si basa
l'aggiornamento: *state, action, reward, state, action*.

L'algoritmo è quindi *on-policy*: [invece di imparare quanto varrebbero le
azioni di un giocatore perfetto, impara quanto valgono le proprie, esplorazione
compresa]{.pt-matita}. Lo proposero Rummery e Niranjan
{cite}`rummery1994online`, che lo chiamavano *modified connectionist
Q-learning*, e fu Sutton, nel 1996, a dargli il nome con cui oggi lo
conosciamo.

`````{tab} Elementare

Il Q-learning è un ottimista spericolato: valuta ogni mossa immaginando di
comportarsi *perfettamente* subito dopo. SARSA è più prudente, perché valuta le
mosse tenendo conto che ogni tanto esplorerà e potrebbe sbagliare; impara cioè
il valore della strategia che segue, esplorazione compresa.

Rispetto al Q-learning cambia un solo elemento. Quando corregge il voto di una
mossa, SARSA guarda in quale situazione è arrivato e usa il voto della mossa
che farà, dado compreso, invece del voto della mossa migliore di quella riga.
Esiste anche una via di mezzo: invece di aspettare il lancio del dado, si fa la
media dei voti della riga, pesando ciascuno con la frequenza con cui la
strategia sceglierebbe quella mossa. In questo modo il caso del dado esce dal
calcolo, e se la strategia sceglie sempre la mossa migliore la via di mezzo
coincide con il Q-learning.

La differenza fra i due algoritmi si vede in un esperimento classico, il
*cammino sul precipizio*. È una griglia di quattro righe per dodici colonne: la
partenza e l'arrivo occupano le due caselle agli estremi della riga in basso, e
tutte le dieci caselle fra loro sono un burrone. La strada più corta passa
nella riga subito sopra, cioè sull'orlo, dove un passo sbagliato fa cadere di
sotto. Chi cade perde cento punti e si ritrova alla partenza: la partita
continua, e la strada è tutta da rifare.

SARSA impara a salire fino in cima alla griglia, lontano dal bordo, e arriva
alla meta con qualche passo in più, senza quasi mai cadere. Il Q-learning impara
invece a camminare sull'orlo, perché "in teoria" non sbaglierebbe mai un passo,
e ogni tanto cade davvero.

Il conto dei punti spiega il vantaggio della prudenza. Ogni passo fa perdere un
punto, e una caduta ne fa perdere cento. La strada alta allunga ogni partita di
quattro passi, quindi la strada corta conviene soltanto se fa cadere in meno di
una partita su venticinque: cento punti persi ogni venticinque partite
equivalgono infatti a quattro punti per partita.

Quanto spesso cada chi cammina sull'orlo si può calcolare. Il dado si tira una
volta ogni dieci mosse (è la quota di esplorazione, qui tenuta ferma a un
decimo) e sceglie fra quattro direzioni, di cui una sola porta nel burrone. Ogni
casella sul bordo, quindi, fa cadere due volte e mezza su cento, e le caselle
affacciate sul vuoto da attraversare sono una decina. La probabilità di
superarle tutte e dieci senza cadere è $0{,}975$ moltiplicato per sé stesso
dieci volte, cioè poco più di tre quarti: si cade dunque in quasi una partita su
quattro.

Se il dado sparisce, sparisce anche la differenza: un agente che non esplora più
non sbaglia il passo, e tenersi lontano dal bordo gli costerebbe soltanto
qualche passo sprecato. L'orlo torna così a essere la strada migliore, e i due
algoritmi imparano la stessa cosa.

`````

`````{tab} Superiore

SARSA è on-policy: nel target, al posto del massimo, compare il valore
dell'azione $a'$ scelta nello stato $s'$ dalla stessa policy che l'agente
segue (ad esempio $\varepsilon$-greedy):

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\big[\,r + \gamma\,Q(s',a') - Q(s,a)\,\big].
$$

SARSA valuta dunque la policy di comportamento, e non quella greedy.
Consideriamo il classico esempio del *cliff walking*: il compito è episodico e
non scontato ($\gamma = 1$), con ricompensa $-1$ su ogni transizione e $-100$
per una caduta, che riporta alla partenza senza chiudere l'episodio. Con
$\varepsilon$ costante (negli esperimenti classici $0{,}1$), SARSA converge ai
valori della migliore policy $\varepsilon$-greedy, che passa lontano dal
precipizio. Il Q-learning converge invece ai valori della policy ottima, che
corre lungo il bordo, ma la sua prestazione online, ottenuta seguendo una
policy $\varepsilon$-greedy, è peggiore, perché ogni tanto l'agente cade. Le
due soluzioni coincidono solo quando $\varepsilon \to 0$
{cite}`sutton2018reinforcement`.

Fra i due si colloca una terza regola, **Expected SARSA**, che al posto del
campione $a'$ usa il valore atteso rispetto alla policy:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\,\Big[\,r
+ \gamma \sum_{a'} \pi(a'\mid s')\, Q(s',a') - Q(s,a)\,\Big].
$$

A parità di policy, Expected SARSA ha la stessa media di SARSA e una varianza
minore, perché elimina la casualità della scelta di $a'$; in particolare, se
$\pi$ è la policy greedy, coincide con il Q-learning. Poiché il valore atteso si
calcola su tutte le azioni, la policy di comportamento può differire da $\pi$
senza bisogno di pesi di importanza: la regola è on-policy se le due policy
coincidono, off-policy altrimenti {cite}`sutton2018reinforcement`.

`````

Disegnate sulla stessa griglia, le due strade si confrontano a colpo d'occhio
({numref}`fig-cammino-sul-precipizio`): quella corta corre sull'orlo per dieci
caselle, quella alta se ne tiene lontana e richiede quattro passi in più.

```{figure} ../figures/cammino-sul-precipizio.svg
:name: fig-cammino-sul-precipizio
:alt: "Griglia di quattro righe per dodici colonne. Nella riga in basso, la partenza a sinistra e la meta a destra; fra le due, dieci caselle nere sono il burrone. Due cammini uniscono la partenza alla meta. Quello del Q-learning, in terracotta, sale di una casella e corre lungo il bordo del burrone: è il più corto. Quello del SARSA, in teal, sale fino alla riga più alta, corre di là e ridiscende: quattro passi in più, e nessuna casella affacciata sul vuoto."
:width: 92%

Il cammino sul precipizio. La via corta corre sull'orlo del burrone, mentre la
via alta lo evita salendo fino in cima alla griglia. Il Q-learning impara la
prima, perché valuta un giocatore che non sbaglia mai; SARSA impara la seconda,
perché tiene conto dei passi sbagliati che farà esplorando.
```

## Un labirinto concreto

Consideriamo una griglia di tre righe per quattro colonne. La partenza (S) è in
basso a sinistra; la meta, che dà una ricompensa di $+1$, è in alto a destra; la
trappola, che fa perdere un punto e come la meta chiude la partita, è subito
sotto la meta. Nella seconda casella della riga di mezzo c'è infine un muro, e
chi ci va contro resta fermo dov'è. A ogni passo l'agente sceglie una mossa fra
su, giù, sinistra e destra.

Le regole non sono quelle del mondo a tre caselle della {doc}`sezione sugli MDP
<mdp-valore>`, dove restare fermi o tornare indietro costava un punto: qui un
passo che non porta nella meta o nella trappola non costa niente. Le regole
sono invece quelle della griglia su cui la stessa sezione mostra la value
iteration (premio $+1$, passi senza costo, sconto $0{,}9$), con in più la
trappola. A spingere l'agente verso la meta, quindi, c'è soltanto lo sconto,
che riduce il valore del premio quanto più lo si fa aspettare e rende così
conveniente la strada corta.

```{figure} ../figures/labirinto-qlearning.svg
:name: fig-labirinto
:alt: Griglia 3x4 con cella di partenza in basso a sinistra, meta con ricompensa +1 in alto a destra, trappola -1 sotto la meta, un muro al centro e frecce che indicano la politica appresa in ogni cella.
:width: 85%

La strategia imparata dal Q-learning sulla griglia: in ogni cella la freccia
indica la mossa che, al termine di tutte le partite di addestramento, ha il voto
più alto. È il risultato stampato dal programma del labirinto. Il disegno mostra
il punto d'arrivo e non il percorso per arrivarci: il valore della meta che
arretra di una casella alla volta si vede nella
{numref}`fig-voto-che-retrocede`.
```

All'inizio la tabella dei voti è tutta a zero. Fissiamo un tasso di
apprendimento di $0{,}5$, cioè si tiene conto di metà della sorpresa, e uno
sconto di $0{,}9$.

`````{tab} Elementare

La prima volta che l'agente raggiunge la meta riceve $1$, e la partita finisce
lì: dalla casella d'arrivo non c'è più niente da aspettarsi. La sorpresa è
quindi tutta nel premio, perché l'agente si aspettava $0$ e ha ricevuto $1$.
Tenendo conto di metà della sorpresa, il voto dell'ultima mossa passa da $0$ a
$0{,}5$.

Il voto della casella che precede cambia più tardi, alla prima partita in cui
l'agente ci ripassa. Nella partita in cui ha raggiunto la meta, l'agente vi era
passato quando i voti della casella successiva erano ancora tutti zero, e una
correzione verso zero non sposta niente. Adesso invece quello $0{,}5$ c'è, e
verrà usato al prossimo passaggio.

Da quella casella la mossa non dà nessun premio e porta nella casella accanto
alla meta, che nella sua riga di tabella ha ormai una mossa da $0{,}5$ (i voti
stanno sulle mosse, e qui conta il migliore della riga). Scontato, quel voto
vale $0{,}9 \times 0{,}5 = 0{,}45$. La sorpresa è di nuovo positiva, perché
l'agente si aspettava $0$ e il bersaglio vale $0{,}45$, e tenendo conto di
metà della sorpresa il voto diventa $0{,}225$.

Tutti e due i risultati dipendono dal fatto che qui muoversi non costa nulla.
Nel labirinto del robot, dove ogni passo faceva perdere un punto, la seconda
mossa avrebbe reso $-1 + 0{,}45 = -0{,}55$, e il voto sarebbe diventato
$-0{,}275$ invece di $0{,}225$.

`````

`````{tab} Superiore

Poniamo $\alpha=0{,}5$ e $\gamma=0{,}9$. La prima volta che l'agente raggiunge
la meta ($r=+1$, stato successivo terminale con valore $0$), il valore
dell'ultima coppia stato-azione diventa

$$
Q(s,\rightarrow) \leftarrow 0 + 0{,}5\,\big[\,1 + 0{,}9\cdot 0 - 0\,\big] = 0{,}5 .
$$

Nel primo episodio successivo che ripassa da lì, lo stato precedente $s^-$, da
cui si arriva in $s$, trova $\max_{a'} Q(s,a')=0{,}5$ e si aggiorna:

$$
Q(s^-,\rightarrow) \leftarrow 0 + 0{,}5\,\big[\,0 + 0{,}9\cdot 0{,}5 -
0\,\big] = 0{,}225 .
$$

Entrambi gli aggiornamenti usano $r$ come ricompensa osservata, e in questo
mondo le transizioni non hanno un costo per passo. In un mondo che penalizzasse
ogni mossa con $-1$, il secondo aggiornamento darebbe
$0{,}5\,[-1 + 0{,}45] = -0{,}275$.

`````

In questi aggiornamenti si vede all'opera il meccanismo TD: [la ricompensa
non si propaga a tutta la griglia in una volta, ma arretra verso la partenza di
al più un passo per episodio]{.pt-matita} (a meno che l'episodio non ripassi
dalla stessa casella), come una macchia che si allarga all'indietro a partire
dalla meta. Il codice, ambiente compreso, è breve:

```python
import numpy as np

# Griglia 3x4: 12 stati, 4 azioni (0=su 1=giù 2=sinistra 3=destra)
RIGHE, COLONNE = 3, 4
MURO, META, TRAPPOLA = (1, 1), (0, 3), (1, 3)
MOSSE = [(-1, 0), (1, 0), (0, -1), (0, 1)]
LIBERE = [(i, j) for i in range(RIGHE) for j in range(COLONNE)
          if (i, j) not in (MURO, META, TRAPPOLA)]

n_stati, n_azioni = RIGHE * COLONNE, 4
Q = np.zeros((n_stati, n_azioni))       # tabella dei voti, tutta a zero
alpha, gamma, epsilon = 0.5, 0.9, 0.1
rng = np.random.default_rng(20260807)

def indice(cella):
    return cella[0] * COLONNE + cella[1]

def ambiente(cella, a):
    """Dove si finisce, quanto si incassa, se la partita è finita."""
    i, j = cella[0] + MOSSE[a][0], cella[1] + MOSSE[a][1]
    if not (0 <= i < RIGHE and 0 <= j < COLONNE) or (i, j) == MURO:
        i, j = cella                          # contro un muro si resta fermi
    if (i, j) == META:     return (i, j), 1.0, True
    if (i, j) == TRAPPOLA: return (i, j), -1.0, True
    return (i, j), 0.0, False

def epsilon_greedy(s):
    if rng.random() < epsilon:
        return int(rng.integers(n_azioni))    # esplora: mossa a caso
    return int(np.argmax(Q[s]))               # sfrutta: mossa col voto più alto

def aggiorna(s, a, r, s_next, fine):
    # target TD: usa la stima migliore dello stato successivo (off-policy)
    td_target = r if fine else r + gamma * np.max(Q[s_next])
    Q[s, a] += alpha * (td_target - Q[s, a])  # correggi verso il target

# Inizi esplorativi: ogni episodio comincia da una casella sorteggiata.
for _ in range(5000):
    cella = LIBERE[rng.integers(len(LIBERE))]
    for _ in range(100):
        s = indice(cella)
        a = epsilon_greedy(s)
        cella_dopo, r, fine = ambiente(cella, a)
        aggiorna(s, a, r, indice(cella_dopo), fine)
        if fine:
            break
        cella = cella_dopo

FRECCE = "^v<>"
def voto(cella):
    if cella == MURO:     return "  muro"
    if cella == META:     return "    +1"
    if cella == TRAPPOLA: return "    -1"
    s = indice(cella)
    return f"{FRECCE[int(np.argmax(Q[s]))]}{Q[s].max():5.2f}"

for i in range(RIGHE):
    print(" | ".join(voto((i, j)) for j in range(COLONNE)))
```

```text
> 0.81 | > 0.90 | > 1.00 |     +1
^ 0.73 |   muro | ^ 0.90 |     -1
^ 0.66 | > 0.73 | ^ 0.81 | < 0.73
```

Ecco le stesse tre righe, con le frecce al posto di `^v<>` e la meta e la
trappola indicate per nome:

| colonna 1 | colonna 2 | colonna 3 | colonna 4 |
|:--|:--|:--|:--|
| → $0{,}81$ | → $0{,}90$ | → $1{,}00$ | **meta**, $+1$ |
| ↑ $0{,}73$ | muro | ↑ $0{,}90$ | **trappola**, $-1$ |
| ↑ $0{,}66$ | → $0{,}73$ | ↑ $0{,}81$ | ← $0{,}73$ |

Le frecce coincidono, una per una, con quelle della {numref}`fig-labirinto`, e
i numeri accanto si possono controllare a mano. La casella da cui basta una
mossa per arrivare alla meta vale il premio pieno, $1{,}00$; ogni passo indietro
lo moltiplica per lo sconto, e si ottiene $0{,}90$, poi $0{,}81$, poi $0{,}729$
e infine $0{,}6561$, che il programma stampa arrotondati a $0{,}73$ e $0{,}66$.
Nella griglia stampata compaiono tutti: l'angolo in basso a sinistra, che è la
casella più lontana dalla meta (cinque passi), vale infatti $0{,}66$.

Per ogni casella la griglia stampa un solo numero, il migliore dei quattro voti.
La tabella completa è quella della {numref}`fig-tabella-dei-voti`, in cui ogni
quadretto del labirinto è una riga e ogni mossa una colonna.

```{figure} ../figures/tabella-dei-voti.svg
:name: fig-tabella-dei-voti
:alt: "A sinistra il labirinto di tre righe per quattro colonne: in alto a destra la meta che paga più uno, sotto di lei la trappola che ne toglie uno, un muro al centro, e quattro quadretti liberi marcati con le lettere A, B, C e D. A destra la tabella dei voti: una riga per quadretto, una colonna per ciascuna delle quattro mosse, su, giù, sinistra e destra. La riga A porta 0,90 0,81 0,81 1,00; la riga B, evidenziata come il suo quadretto, porta 0,90 0,73 0,81 e meno 1,00, e il voto più alto della riga, lo 0,90 della mossa su, è cerchiato; la riga C porta 0,81 0,73 0,66 0,66; la riga D porta meno 1,00 0,66 0,73 0,66. Sotto, la riga che spiega: si guarda la riga del quadretto in cui si è, e si prende il voto più alto."
:width: 96%

Quattro quadretti del labirinto e le loro righe di tabella, con i voti che il
programma ha scritto dopo cinquemila partite. Il quadretto B ha la trappola a
destra, e infatti la mossa verso destra vale $-1$; la freccia che si legge nella
griglia corrisponde al voto cerchiato, il più alto della riga. Il quadretto D,
che sta sotto la trappola, ha lo stesso $-1$ sulla mossa verso l'alto.
```

La casella da cui basta una mossa per arrivare alla meta vale qui $1{,}00$,
mentre nel primo calcolo a mano valeva $0{,}5$. Non c'è contraddizione: sono
due istantanee della stessa storia. Lo $0{,}5$ era il voto dopo il primo
passaggio, quando si teneva conto di metà della sorpresa partendo da zero. Per
quella mossa il bersaglio resta sempre $1$, perché la mossa riceve il premio e
la partita finisce lì. A ogni passaggio successivo, quindi, il voto recupera
metà della distanza che lo separa da $1$, e diventa $0{,}75$, poi $0{,}875$,
poi $0{,}9375$, e così via. Dopo cinquemila partite è arrivato così vicino al
bersaglio che, arrotondato alla seconda cifra decimale, vale $1{,}00$.

Per le altre caselle vale lo stesso, con una complicazione che prende il nome
di *bootstrapping*: il bersaglio contiene la stima della casella successiva, e
quindi non resta fermo. La casella che precede quella accanto alla meta, ad
esempio, era partita inseguendo $0{,}45$, cioè lo sconto moltiplicato per lo
$0{,}5$ che c'era allora; mentre la casella lo inseguiva, quello $0{,}5$ è
cresciuto verso $1$, e il bersaglio è salito con lui verso $0{,}90$. In
generale ogni casella insegue un numero che a sua volta sta salendo, e la fila
di caselle si assesta a partire dall'ultima, procedendo all'indietro. I calcoli
a mano dicono da dove parte ciascun voto, la griglia stampata dice dove arriva,
e la {numref}`fig-voto-che-retrocede` mostra il percorso intermedio.

```{figure} ../figures/voto-che-retrocede.svg
:name: fig-voto-che-retrocede
:alt: Griglia di tre righe per quattro colonne: la meta che paga più uno in alto a destra, la trappola che ne toglie uno subito sotto, un muro al centro, e nove caselle libere in ciascuna delle quali si legge il voto della mossa migliore, con la casella tinta tanto più intensamente quanto più quel voto è alto. Si parte con tutte e nove le caselle a zero dopo 7 partite; alla 8ª la sola casella accanto alla meta prende 0,50; alla 11ª quella sale a 0,75 e la casella prima prende 0,23; alla 13ª le caselle con un voto sono quattro, alla 21ª sei, alla 60ª tutte e nove. L'ultima a prendere un voto è la casella in basso a destra, sotto la trappola, e non l'angolo più lontano dalla meta, che ce l'ha già alla 21ª. Dopo 5000 partite i voti sono 0,81, 0,90, 1,00; 0,73, 0,90; 0,66, 0,73, 0,81, 0,73, riga per riga dall'alto in basso.
:width: 90%

Sette istantanee della stessa esecuzione, quella del programma del labirinto con
il suo seme. Per sette partite le nove caselle restano bianche, ma non perché la
tabella sia vuota: alla quarta l'agente finisce nella trappola, e quella mossa
riceve il suo $-0{,}50$. Nella figura, però, si legge il voto della mossa
migliore, e finché nessuna partita ha raggiunto la meta la mossa migliore di
ogni casella vale ancora zero. All'ottava partita la casella accanto alla meta
prende $0{,}50$, il numero del primo calcolo a mano; all'undicesima quella
casella è già a $0{,}75$ e la casella precedente prende $0{,}23$, il numero del
secondo. Da lì la macchia arretra di una casella alla volta, ma non a ogni
partita: perché una casella riceva il suo primo voto, l'agente deve passarci
quando la casella successiva ha già un voto. Per questo l'ultima casella a
illuminarsi non è la più lontana dalla meta, che riceve il suo voto alla
ventunesima partita, ma l'angolo in basso a destra, sotto la trappola. L'ultima
istantanea è la griglia stampata dal programma.
```

Nel programma, la funzione `aggiorna` contiene il Q-learning per intero. Per
ottenere SARSA basterebbe passarle anche l'azione che l'agente sceglierà al
passo successivo, e usare il voto di *quella* azione al posto del voto della
mossa migliore.

Il tasso di apprendimento (`alpha`) resta fisso a metà per tutte e cinquemila
le partite. Un tasso che non diminuisce mai continua a inseguire le ultime
sorprese, e quindi, in un mondo con premi casuali, non si stabilizza su un
numero. Nel labirinto, però, tutto è fisso: alla fine la sorpresa è zero, e
l'effetto non si vede.

Fra le condizioni della dimostrazione c'è un tasso che diminuisca come il passo
usato per i bandit: abbastanza da stabilizzarsi, ma non tanto da fermarsi
prima di arrivare al valore giusto. Il programma del labirinto rinuncia a questa
condizione per avere un algoritmo che reagisce in fretta, e in pratica è la
scelta più comune.

Anche la quota di esplorazione resta fissa a un decimo, invece di diminuire. Al
Q-learning, che impara la mossa migliore mentre ne fa un'altra, basta che ogni
coppia casella-mossa continui a essere provata. SARSA richiede invece che a
lungo andare l'esplorazione si spenga, perché valuta le mosse che fa: con un
decimo di mosse a caso, impara il valore di chi sbaglia un decimo delle volte.

Ogni partita, infine, comincia da una casella estratta a caso, invece che dalla
partenza. Sono gli inizi esplorativi dei metodi Monte Carlo, in una versione più
debole: là si estraeva a caso la coppia casella-mossa, qui soltanto la casella,
e a far provare tutte le mosse provvede la strategia $\varepsilon$-greedy. In
un simulatore, che possiamo far ripartire da qualunque casella, gli inizi
esplorativi si ottengono con una riga di codice.

Senza gli inizi esplorativi, le caselle lontane dal cammino migliore verrebbero
visitate di rado: la loro riga resterebbe quasi vuota, e la loro freccia sarebbe
quasi casuale. Per verificarlo si ripete l'addestramento facendo cominciare
tutte le partite dalla partenza, in basso a sinistra, e si conta quante volte
l'agente passa dall'angolo in basso a destra, che non si trova sul cammino
migliore:

```python
def addestra(dalla_partenza, seme=20260807):
    """Rifà le 5000 partite; dà visite e voto dell'angolo in basso a destra."""
    global Q, rng
    Q, rng = np.zeros((n_stati, n_azioni)), np.random.default_rng(seme)
    visite = np.zeros(n_stati, dtype=int)
    for _ in range(5000):
        cella = (2, 0) if dalla_partenza else LIBERE[rng.integers(len(LIBERE))]
        for _ in range(100):
            s = indice(cella)
            visite[s] += 1
            a = epsilon_greedy(s)
            cella_dopo, r, fine = ambiente(cella, a)
            aggiorna(s, a, r, indice(cella_dopo), fine)
            if fine:
                break
            cella = cella_dopo
    angolo = indice((2, 3))
    return visite[angolo], Q[angolo].max()

for nome, dalla_partenza in (("partenze sorteggiate", False),
                             ("sempre dalla partenza", True)):
    visite, voto_angolo = addestra(dalla_partenza)
    print(f"{nome:22} visite all'angolo: {visite:4d}   voto: {voto_angolo:.2f}")
altri = [addestra(True, seme)[0] for seme in (1, 2, 3, 4, 5)]
print("sempre dalla partenza, altri cinque semi, visite:", *altri)
```

```text
partenze sorteggiate   visite all'angolo:  750   voto: 0.73
sempre dalla partenza  visite all'angolo:   22   voto: 0.55
sempre dalla partenza, altri cinque semi, visite: 0 0 0 1 0
```

Con il seme del primo programma l'agente passa dall'angolo settecentocinquanta
volte con le partenze sorteggiate, e soltanto ventidue volte partendo sempre dal
basso a sinistra; con questi pochi passaggi il voto dell'angolo si ferma a
$0{,}55$ invece che a $0{,}73$.

Con altri semi l'agente può non passarci mai, o passarci una volta sola, e una
volta non basta. Con la riga tutta a zero, infatti, la prima mossa provata è
quella verso l'alto (a parità di voto il programma prende la prima mossa
dell'elenco), che porta nella trappola, e il $-0{,}50$ che ne risulta non
cambia il massimo della riga. La freccia di quella riga dipende allora da un
pareggio fra voti nulli, e non contiene alcuna informazione.

## Fra un passo e la fine: quanti passi guardare avanti

Nel Q-learning il valore della meta si allarga all'indietro di al più una
casella per partita, perché il bersaglio guarda avanti di un solo passo. I
metodi Monte Carlo, all'estremo opposto, usano il ritorno dell'intera partita e
in una sola partita portano l'informazione a tutte le caselle attraversate;
quell'informazione, però, è un unico ritorno, ed è rumorosa. Fra i due estremi
si colloca una famiglia di metodi in cui il bersaglio guarda avanti di $n$
passi: si va da $n = 1$, le differenze temporali, fino alla fine della partita,
cioè Monte Carlo.

`````{tab} Elementare

Quanti passi conviene guardare avanti prima di fidarsi della propria stima? Se
ne guardi uno solo, è il TD; se li guardi tutti, fino alla fine della partita, è
Monte Carlo; ma puoi anche guardarne tre, o dieci.

Guardare pochi passi dà una correzione stabile ma un po’ sbagliata, perché si
appoggia a una stima che, quando si è appena cominciato a giocare, non vale
niente. Guardare fino in fondo dà una correzione giusta in media, ma che cambia
molto da una partita all'altra. [Nei casi studiati, una manciata di passi in
genere funziona meglio di entrambi gli estremi]{.pt-matita}.

C'è anche un modo elegante di evitare la scelta: fare la media su tutte le
lunghezze, dando più peso a quelle corte e via via meno a quelle lunghe. A ogni
passo in più il peso cala di una frazione fissa, come un'eco che si spegne, e il
numero che decide la velocità con cui l'eco svanisce si chiama $\lambda$
(lambda) e sta fra zero e uno.

Per capire i due estremi bisogna guardare come si divide il peso. La lunghezza
più corta, un passo, riceve quanto manca a $\lambda$ per arrivare a uno; ciò che
resta si divide fra le lunghezze successive, con la stessa regola. Con
$\lambda = 0$ la prima lunghezza riceve tutto il peso, e si torna alle
differenze temporali. Con $\lambda = 0{,}5$ il passo singolo riceve metà del
peso, quello doppio un quarto, quello triplo un ottavo, e così via, dimezzando
ogni volta.

Più $\lambda$ si avvicina a uno, più il peso si sposta verso le lunghezze
maggiori. Con $\lambda = 0{,}9$, ad esempio, le prime dieci lunghezze insieme
ricevono poco meno di due terzi del peso (uno meno $0{,}9$ moltiplicato per sé
stesso dieci volte, cioè $1 - 0{,}35$), e il resto va alle lunghezze
successive. Nelle partite che finiscono, però, le lunghezze hanno un limite:
oltre la fine della partita, guardare avanti dieci passi o cento è la stessa
cosa, cioè guardare fino in fondo, e tutto il peso che resta va al ritorno
dell'intera partita. Con $\lambda = 1$ ci va tutto il peso, e si torna a Monte
Carlo.

Detta così, la media sembra impossibile da calcolare mentre si gioca, perché
guarda avanti, e il futuro non si conosce. La soluzione è guardare nella
direzione opposta: invece di chiedersi "che cosa succederà dopo questa casella",
si tiene un elenco delle caselle appena attraversate, ciascuna con un ricordo
che sfuma a ogni passo. A farlo sfumare sono $\lambda$ e lo sconto, che dà meno
peso a ciò che è lontano nel tempo. Quel ricordo si chiama **traccia**, e quando
arriva una sorpresa la si distribuisce su tutta la scia di caselle, tanto più
forte quanto più recente è il passaggio.

Che i due modi di guardare diano lo stesso risultato non è ovvio, e va
dimostrato. L'idea è che dare a ogni casella una piccola parte della correzione
alla volta, per tutta la partita, produca alla fine quanto si otterrebbe in un
colpo solo guardando avanti. I due totali coincidono esattamente se le
correzioni si applicano alla fine della partita, e solo in modo approssimato se
si applicano durante la partita, che è il modo in cui il metodo si usa.

Il vantaggio è che non si aspetta mai la fine: la correzione si scrive a ogni
passo, e un solo numero copre tutte le lunghezze insieme. La memoria necessaria,
però, non diminuisce: il ricordo che sfuma va tenuto per ogni casella della
griglia, non solo per le ultime dieci attraversate, e a ogni passo si aggiornano
tutti i ricordi.

`````

`````{tab} Superiore

Consideriamo dapprima il valore di uno stato, $V(s)$, perché in questa forma le
equazioni si leggono meglio; per il controllo, lo stesso calcolo si estende
direttamente ai valori delle azioni, e dà SARSA a $n$ passi e SARSA($\lambda$).

Il **ritorno a $n$ passi** (*n-step return*) tronca la somma dopo $n$
ricompense osservate e la completa con la stima corrente:

$$
G_{t:t+n} = R_{t+1} + \gamma\, R_{t+2} + \cdots + \gamma^{n-1} R_{t+n}
+ \gamma^{n} V(S_{t+n}),
$$

e l'aggiornamento ha la forma consueta
$V(S_t) \leftarrow V(S_t) + \alpha\,[\,G_{t:t+n} - V(S_t)\,]$. Per $n=1$ si
ritrova TD(0); per $n$ pari o superiore al numero di passi che restano fino alla
fine dell'episodio, invece, il termine con $V$ sparisce e resta il ritorno Monte
Carlo.

Il compromesso è quello classico fra distorsione e varianza: [con $n$ piccolo si
ha poca varianza e molta distorsione, con $n$ grande il contrario]{.pt-matita}.
La distorsione ha un limite preciso: in norma del massimo, il valore atteso del
ritorno a $n$ passi dista da $V^\pi$ al più $\gamma^n$ volte la distanza della
stima da cui parte (è la proprietà di riduzione dell'errore, *error reduction
property*). Negli esperimenti di Sutton e Barto l'apprendimento è più rapido a
valori intermedi che agli estremi {cite}`sutton2018reinforcement`.

Il **$\lambda$-return** evita di dover scegliere $n$: è la media pesata di
*tutti* i ritorni a $n$ passi, con pesi che decadono geometricamente,

$$
G_t^{\lambda} = (1-\lambda) \sum_{n=1}^{\infty} \lambda^{\,n-1}\, G_{t:t+n},
\qquad \lambda \in [0,1],
$$

con la convenzione $G_{t:t+n} = G_t$ se $t+n \ge T$, perché il ritorno non
guarda oltre la fine dell'episodio. Per $\lambda = 0$ si ottiene TD(0). Per
$\lambda = 1$ il ragionamento è questo: in un episodio che termina al passo $T$,
tutti i ritorni con $n \ge T-t$ coincidono con il ritorno intero $G_t$;
raccogliendone i pesi, la coda della somma si riduce a un termine
$\lambda^{\,T-t-1}\, G_t$, che per $\lambda = 1$ è l'unico a sopravvivere, e si
ritrova Monte Carlo.

Scritta in questa forma, la definizione è impraticabile, perché richiede di
conoscere il futuro: è la **vista in avanti** (*forward view*). Le **tracce di
eleggibilità** (*eligibility traces*) ottengono lo stesso risultato dalla
**vista all'indietro** (*backward view*), calcolabile passo per passo durante
l'episodio: si mantiene un vettore $\mathbf{z}$ che indica quali stati sono «in
attesa di credito»,

$$
z_t(s) = \gamma\lambda\, z_{t-1}(s) + \mathbb{1}[S_t = s],
$$

cioè la traccia di uno stato aumenta di $1$ a ogni visita e a ogni passo
successivo si riduce di un fattore $\gamma\lambda$.

A ogni istante si calcola un solo errore TD $\delta_t$, che si distribuisce su
tutti gli stati in proporzione alla loro traccia:
$V(s) \leftarrow V(s) + \alpha\,\delta_t\, z_t(s)$. Una ricompensa inattesa
corregge così in un colpo solo tutta la sequenza di stati che l'hanno
preceduta, e i più recenti più degli altri.

La memoria richiesta è di una traccia per stato, dello stesso ordine delle stime
di valore che si mantengono già: $O(|\mathcal{S}|)$ nel caso tabellare,
$O(|\mathcal{S}||\mathcal{A}|)$ quando le tracce sono definite sulle coppie,
$O(d)$ con l'approssimazione lineare, dove $d$ è il numero di caratteristiche
dell'approssimatore. Non cresce né con la lunghezza dell'episodio né con
$\lambda$. Anche il calcolo per passo aumenta: nella forma tabellare ingenua
ogni passo aggiorna tutte le tracce e tutti i valori, con costo
$O(|\mathcal{S}|)$ invece di $O(1)$ (in pratica si aggiornano soltanto gli
stati con traccia non trascurabile).

Con una tabella il vantaggio non riguarda la memoria, perché una traccia per
stato occupa più spazio dei soli $n$ stati che il ritorno a $n$ passi deve
conservare; un risparmio si ha invece con l'approssimazione, dove un vettore di
tracce prende il posto degli ultimi $n$ vettori di caratteristiche. Il vantaggio
principale è un altro: la correzione si applica a ogni passo invece di arrivare
con $n$ passi di ritardo, e un solo iperparametro sostituisce la scelta di $n$.

Le due viste danno lo stesso risultato. Coincidono esattamente se i pesi restano
fissi per tutto l'episodio; nel caso online, invece, l'uguaglianza esatta
richiede la *dutch trace* del true online TD($\lambda$), e la traccia
accumulante usata qui la raggiunge solo in modo approssimato
{cite}`sutton2018reinforcement`.

Per il controllo off-policy la traccia, così com'è, non basta. Il Q-learning
valuta infatti la policy greedy, e una scia che proseguisse dopo un'azione
esplorativa attribuirebbe credito a un cammino che quella policy scarta. Per
questo il Q($\lambda$) di Watkins azzera tutte le tracce alla prima azione non
greedy. A decidere l'azzeramento è l'azione scelta, non l'estrazione
dell’$\varepsilon$: un'esplorazione che estrae comunque l'azione greedy non
interrompe nulla {cite}`sutton2018reinforcement`.

`````

Sul labirinto la differenza si vede nella {numref}`fig-tracce-illuminano`. A
parità di episodio, l'aggiornamento a un passo rinforza soltanto la mossa che
riceve il premio, mentre con le tracce si rinforzano tutte le mosse del
cammino, con un peso che si attenua andando all'indietro. Per questo i metodi
che guardano più passi avanti imparano più in fretta quando le ricompense sono
rare.

```{figure} ../figures/tracce-illuminano.svg
:name: fig-tracce-illuminano
:alt: Due griglie identiche di tre righe per quattro colonne, con la partenza in basso a sinistra, la meta che paga più uno in alto a destra, la trappola sotto di lei e un muro al centro. In tutte e due, cinque frecce disegnano lo stesso cammino dalla partenza alla meta. Nella griglia di sinistra, «un passo alla volta», una sola freccia è colorata, l'ultima, quella che entra nella meta, con peso 1,00; le altre quattro sono grigie. Nella griglia di destra, «con le tracce», sono colorate tutte e cinque, e il loro peso sfuma all'indietro: 1,00, 0,81, 0,66, 0,53 e 0,43 per la prima mossa del cammino, che resta comunque accesa.
:width: 92%

Lo stesso episodio, il cammino più corto dalla partenza alla meta, con la
tabella dei voti tutta a zero. Con l'aggiornamento a un passo il bersaglio è
zero ovunque tranne che sull'ultima mossa, che riceve il premio, e si rinforza
soltanto quella. Con le tracce si rinforzano tutte le mosse, ciascuna in
proporzione alla sua traccia nell'istante della sorpresa: lo sconto per
$\lambda$, cioè $\gamma\lambda$, moltiplicato per sé stesso tante volte quanti
sono i passi che separano la mossa dalla fine. Con lo sconto di $0{,}9$ e
$\lambda = 0{,}9$ quel prodotto vale $0{,}81$, e alla mossa più vecchia,
quattro passi prima della fine, arriva ancora $0{,}81^4 \approx 0{,}43$, cioè il
$43\%$ della correzione.
```

La scia intera del disegno vale quando si valuta la strategia che si sta
seguendo, come fa SARSA. Il Q-learning valuta invece un giocatore che non
sbaglia mai, e allora la scia va interrotta alla prima mossa esplorativa che
quel giocatore non avrebbe fatto: come nel Monte Carlo off-policy, dopo una
mossa del genere la partita non è più la sua. La variante che interrompe la
scia in questo modo si chiama Q($\lambda$) di Watkins.

Lo stesso $\lambda$ ritorna nella {doc}`sezione sul gradiente di policy
</DeepReinforcementLearning/policy-gradient>`. Là il segnale che guida
l'apprendimento è il *vantaggio* di una mossa, cioè quanto quella mossa rende
più della media delle mosse che la strategia stessa sceglierebbe in quello
stato, ciascuna pesata con la probabilità di sceglierla. L'errore TD di un passo
è già una stima del vantaggio, la più semplice. La *generalized advantage
estimation* {cite}`schulman2016high` somma gli errori TD dei passi successivi
con pesi che si riducono di un fattore $\gamma\lambda$ a ogni passo, come le
tracce, e $\lambda$ regola di nuovo lo stesso compromesso fra distorsione e
varianza.

## Quando la tabella non basta più

Tutti gli algoritmi visti finora presuppongono che le situazioni si possano
elencare, assegnando a ciascuna una riga della tabella. Finora questa ipotesi è
comparsa soltanto fra le condizioni della dimostrazione di Watkins e Dayan. Nel
labirinto le caselle in cui l'agente può trovarsi sono undici; negli scacchi le
situazioni possibili sono più delle molecole d'aria contenute in una stanza.
Sullo schermo di un videogioco, dove ogni fotogramma diverso è una situazione
diversa, i calcoli della {doc}`sezione sugli MDP <mdp-valore>` danno un numero
che nessuna tabella può contenere.

La tabella diventa inutilizzabile per due motivi. Il primo è la memoria, perché
servirebbe un valore per ogni coppia situazione-mossa. Il secondo, più grave,
riguarda i dati: anche disponendo della tabella, quasi ogni situazione che
l'agente incontra sarebbe nuova, con la riga ancora vuota, e riempire ogni riga
per esperienza diretta richiederebbe più partite di quante se ne possano
giocare. Al posto della tabella serve allora una funzione che, davanti a una
situazione mai vista, ne stimi i valori per somiglianza con quelle già viste,
come fanno le reti neurali.

La convergenza del Q-learning, però, è garantita da un teorema, dimostrato nel
1992 da Watkins e Peter Dayan, che riguarda soltanto il caso della tabella.
[Senza la tabella la garanzia cade]{.pt-matita}, e non perché manchi una
dimostrazione: si conoscono esempi costruiti apposta in cui i valori divergono.
La combinazione responsabile si chiama {doc}`triade fatale
</DeepReinforcementLearning/dqn>` (*deadly triad*)
{cite}`sutton2018reinforcement`: l'approssimazione di funzione (i valori
calcolati da una formula invece che scritti uno per uno), il bootstrapping e
l'apprendimento off-policy, che presenti insieme possono far divergere i
valori. Un Q-learning con una rete al posto della tabella le ha tutte e tre.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Le differenze temporali correggono la stima durante il viaggio, e non
  all'arrivo: come il navigatore che dopo mezz'ora rivede il tempo che manca,
  usano la stima più recente per aggiornare quella vecchia, un poco alla volta.
- Il Q-learning tiene una tabella di voti, con una riga per situazione e una
  colonna per mossa, e la corregge giocando: il voto nuovo è il voto vecchio più
  una parte della sorpresa. Impara quali sarebbero le mosse migliori anche
  mentre si muove a caso per esplorare, cioè impara una strategia mentre ne
  segue un'altra.
- Nella correzione ci sono due numeri da scegliere: il tasso di apprendimento
  decide quanto tenere conto della sorpresa dell'ultimo passo (se è piccolo, i
  passi sono cauti), lo sconto quanto pesa il futuro rispetto al premio
  immediato. Per il dilemma del ristorante c'è la strategia
  $\varepsilon$-greedy: quasi sempre la mossa con il voto più alto, ogni tanto
  una a caso per scoprire qualcosa di meglio. Se quell’«ogni tanto» diminuisce
  troppo in fretta, le novità finiscono, e con loro la promessa che i voti si
  assestino sui valori giusti.
- Prendere sempre il voto più alto fa crescere in media le stime oltre il vero,
  perché fra quattro numeri che oscillano il massimo tende a essere uno che ha
  sbagliato per eccesso. Il rimedio sono due tabelle, una che sceglie la mossa e
  una che le assegna il voto.
- SARSA valuta le mosse tenendo conto che ogni tanto esplorerà e sbaglierà:
  vicino al burrone si tiene a distanza di sicurezza, mentre il Q-learning
  cammina sull'orlo, perché in teoria non cadrebbe mai. Se si toglie il dado la
  differenza sparisce, e la prudenza di SARSA diventa soltanto strada in più.
- Guardare avanti un passo solo e guardare fino alla fine della partita sono i
  due estremi di una famiglia di metodi: una manciata di passi in genere
  funziona meglio di entrambi, e si può anche fare la media di tutte le
  lunghezze, dando più peso a quelle corte. Quella media si calcola mentre si
  gioca ricordando le situazioni appena attraversate, con un ricordo che sfuma a
  ogni passo: in questo modo una ricompensa inattesa corregge in un colpo solo
  tutta la scia di situazioni alle spalle, le più recenti più delle altre.
- Tutto questo funziona finché le situazioni si possono elencare una per una.
  Per le undici caselle del labirinto la tabella si scrive; per un videogioco
  in cui quasi ogni schermata è nuova non si può, e non basterebbero nemmeno
  le partite per riempirla. Al suo posto serve qualcosa che sappia stimare il
  voto di una situazione mai vista per somiglianza con quelle già viste: sono
  le reti neurali del Deep Reinforcement Learning.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il TD aggiorna le stime a ogni passo usando la stima dello stato successivo
  (*bootstrapping*), senza attendere la fine dell'episodio; rispetto a Monte
  Carlo ha meno varianza e più distorsione.
- Il Q-learning impara una tabella $Q(s,a)$ ed è *off-policy*: il suo target usa
  $\max_{a'} Q(s',a')$, e quindi apprende la policy ottima anche mentre
  esplora. È la value iteration con il valore atteso sostituito da un campione,
  e la convergenza di Watkins e Dayan vale per MDP finiti, $Q$ tabellare,
  ricompense limitate, sconto $\gamma < 1$, visite infinite e passi che
  soddisfano le condizioni di Robbins-Monro sui passaggi di ciascuna coppia.
- Nella formula, $\alpha$ regola l'entità della correzione e $\gamma$ il peso
  del futuro; la strategia $\varepsilon$-greedy bilancia esplorazione e
  sfruttamento. Delle due condizioni di GLIE (visite infinite e policy greedy
  nel limite), al Q-learning, che è off-policy, serve solo la prima; a SARSA
  servono tutte e due, perché con $\varepsilon$ fisso converge al valore della
  policy $\varepsilon$-greedy invece che a quello ottimo.
- SARSA è la variante *on-policy* ($Q(s',a')$ al posto del massimo): più
  prudente, valuta la policy che segue; Expected SARSA usa il valore atteso
  sotto $\pi$, e con $\pi$ greedy coincide con il Q-learning. Il $\max$ del
  Q-learning porta invece con sé il bias di massimizzazione, che il Double
  Q-learning riduce, a rischio di una sottostima.
- TD e Monte Carlo sono i due estremi di un continuo: il ritorno a $n$ passi sta
  in mezzo, e il $\lambda$-return fa la media di tutti questi ritorni (vista in
  avanti). Le tracce di eleggibilità realizzano la vista all'indietro, che
  distribuisce un solo errore TD su tutta la sequenza degli stati appena
  visitati: l'equivalenza è esatta se i pesi restano fissi per l'episodio,
  approssimata quando i pesi cambiano a ogni passo.
- Tutto l'impianto presuppone $\mathcal{S}$ finito e abbastanza piccolo da stare
  in memoria. La tabella diventa inutilizzabile per due ragioni: la memoria (una
  casella per ogni coppia stato-azione) e i dati (quasi ogni stato incontrato è
  nuovo, e la sua riga è vuota). Con una funzione approssimata la garanzia di
  convergenza non vale più, e approssimazione, bootstrapping e apprendimento
  off-policy, presenti insieme (la triade fatale), possono far divergere i
  valori.
```

`````

Il {doc}`Deep Reinforcement Learning </DeepReinforcementLearning/overview>`
conserva la regola di aggiornamento e il suo bersaglio,
$r + \gamma \max_{a'} Q(s',a')$, e cambia soltanto il luogo in cui $Q$ è
memorizzata: una rete $Q(s,a;\theta)$ con parametri $\theta$, invece di una riga
per ogni coppia stato-azione. Con la rete, correggere un valore ne sposta anche
altri, e il bersaglio dipende dagli stessi parametri che si stanno correggendo.
