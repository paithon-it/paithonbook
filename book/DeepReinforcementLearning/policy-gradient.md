---
titolo_ricerca: "Policy gradient: REINFORCE, actor-critic e PPO"
descrizione: "Come si impara direttamente la policy: il metodo REINFORCE, la
  coppia actor-critic e gli algoritmi A3C e PPO usati nella pratica."
---
# Metodi a gradiente di policy

Nel marzo 2016, a Seul, il programma AlphaGo affronta il campione Lee Sedol in
una serie di partite di Go. Il Go si gioca appoggiando pietre bianche e nere
sugli incroci di una griglia, e vince chi circonda più territorio. Alla
trentasettesima mossa della seconda partita AlphaGo appoggia una pietra in un
punto che nessun giocatore professionista avrebbe scelto, tanto che i
commentatori pensano a un errore. Era invece una mossa che, secondo le stime
dello stesso programma, un giocatore umano avrebbe giocato circa una volta su
diecimila. Lee Sedol si allontana dal tavolo per un quarto d'ora.

Il programma era composto da due reti neurali e da una procedura di ricerca. La
prima rete proponeva le mosse da esaminare e aveva imparato imitando partite
giocate da esseri umani: era lei a stimare quella probabilità di una su
diecimila. La seconda, detta rete di valore, giudicava quale dei due giocatori
fosse in vantaggio in una data posizione. La ricerca, guidata da entrambe le
reti, esplorava le possibili continuazioni prima di ogni mossa, e fu lei a
trovare quella mossa. La rete di valore, invece, aveva imparato a giudicare le
posizioni su partite che il programma giocava contro sé stesso. Nella versione
del programma che i suoi autori avevano descritto pochi mesi prima, a giocare
quelle partite era una *strategia* migliorata proprio con il gradiente di
policy.

Come si insegna una strategia a una macchina? Nei metodi basati sul valore,
incontrati con il Q-learning, si impara a stimare *quanto vale una situazione* e
*quanto vale una mossa in quella situazione*; nella {doc}`sezione
su MDP e funzioni valore </ReinforcementLearning/mdp-valore>` le due stime si
chiamavano rispettivamente $V$ e $Q$. Dalle stime si ricava poi l'azione
migliore, scegliendo ogni volta quella con il valore più alto. I metodi a
**gradiente di policy** (*policy gradient*) ribaltano la prospettiva: [invece di
valutare e poi decidere, imparano *direttamente a decidere*]{.pt-matita}.

In questi metodi la policy è una rete neurale con pesi $\theta$, e la quantità
da far crescere è il ritorno atteso $J(\theta)$, cioè la somma delle ricompense
che quella policy raccoglie in media. Il «gradiente» che dà il nome ai metodi è
$\nabla_\theta J(\theta)$, il vettore delle derivate di $J$ rispetto ai pesi, e
indica la direzione in cui $J$ cresce più rapidamente. A ogni aggiornamento i
pesi, cioè i numeri che stabiliscono come una situazione si traduce in una
decisione, si spostano di un piccolo passo in quella direzione:
$\theta \leftarrow \theta + \alpha\,\nabla_\theta
J(\theta)$, dove $\alpha$ è il tasso di apprendimento. Quando si dice che la
strategia cambia, o che compie un passo, si intende sempre questo spostamento
dei pesi.

## Imparare la policy, non il valore

Ribaltare la prospettiva conviene per due motivi. Il primo riguarda le azioni
continue. Scegliere l'azione con $\arg\max_a Q(s,a)$ richiede di esaminare le
azioni una per una, e questo non è possibile quando l'azione è una quantità da
dosare, come l'angolo di uno sterzo, che può assumere infiniti valori.

Il secondo motivo è che la policy migliore può essere *stocastica*, cioè
scegliere nella stessa situazione a volte un'azione e a volte un'altra, con
probabilità precise. Contro un avversario capace di cogliere ogni regolarità,
ad esempio, solo una policy stocastica non si lascia sfruttare: a
sasso-carta-forbici la policy migliore gioca ciascuna mossa con probabilità
$1/3$. Lo stesso vale quando la situazione si osserva solo in parte, come
accade con le carte coperte del poker. Un metodo che sceglie sempre l'azione di
valore massimo, però, non ha un modo naturale di trovare una policy di questo
tipo.

A questi due motivi se ne aggiunge uno teorico. Le probabilità della policy
cambiano con continuità al variare dei pesi, mentre l'azione greedy, quella di
valore massimo, può passare da una mossa all'altra per una variazione minima
dei valori. Anche per questo i metodi a gradiente di policy hanno garanzie di
convergenza più forti {cite}`sutton2018reinforcement`.

`````{tab} Elementare

Un cane si può addestrare in due modi. Nel primo compili una tabella mentale
che, per ogni situazione, assegna a ciascun comportamento possibile un
"punteggio di bontà", e poi lasci che il cane scelga il comportamento con il
punteggio più alto. Il secondo modo è più diretto e agisce sulla *tendenza* del
cane: rendi più probabili i comportamenti che in passato gli hanno procurato un
premio, e meno probabili quelli che sono finiti male. Invece di calcolare un
punteggio e poi decidere, [regoli direttamente le probabilità con cui l'animale
sceglie]{.pt-matita}.

Una policy è esattamente questa tendenza: data una situazione, stabilisce con
quale probabilità compiere ciascuna azione. In italiano si direbbe
«strategia», ma il termine che si incontra ovunque è *policy*, e le due parole
hanno lo stesso significato.

Il premio, però, quasi mai arriva subito. In una seduta di addestramento il
cane compie una decina di azioni, una dopo l'altra, e il biscotto arriva solo
alla fine. Per questo la quantità da far crescere è la somma dei premi di tutta
la seduta, che nella sezione su MDP e funzioni valore si chiamava *ritorno*. Un
biscotto che arriva fra dieci azioni conta meno di uno che arriva subito, perché
nel frattempo può succedere di tutto, e sei tu a decidere quanto meno debba
contare.

Inoltre, con lo stesso cane e la stessa tendenza, una seduta può andare bene e
quella successiva male. Conta quindi la media su molte sedute, e non il
risultato di una seduta sola.

`````

`````{tab} Superiore

Una **policy parametrica** $\pi_\theta(a \mid s)$ è una distribuzione di
probabilità sulle azioni $a$, condizionata allo stato $s$ e determinata dai
parametri $\theta$, che sono i pesi di una rete neurale. L'obiettivo è
massimizzare il ritorno atteso:

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[ R(\tau) \big],
\qquad R(\tau) = \sum_{t=0}^{T} \gamma^{t}\, r_t ,
$$

dove $\tau=(s_0,a_0,r_0,s_1,\dots)$ è una *traiettoria* generata seguendo la
policy, $r_t$ è la ricompensa al passo $t$ e $\gamma\in[0,1)$ è il fattore di
sconto, che attribuisce un peso minore alle ricompense più lontane nel tempo.

Rispetto ai metodi basati sul valore, [l'ottimizzazione diretta di $\pi_\theta$
tratta in modo naturale gli spazi di azioni continui e le policy
stocastiche]{.pt-matita}. Per azioni continue, in particolare, basta una
distribuzione continua, ad esempio una gaussiana $\pi_\theta(\mathbf{a}\mid
s)=\mathcal{N}\big(\boldsymbol{\mu}_\theta(s),\, \sigma^2\mathbf{I}\big)$, la
cui media è calcolata dalla rete e la cui deviazione standard $\sigma$ è
fissata oppure appresa. Il termine che comparirà nel gradiente vale allora
$\nabla_\theta\log\pi_\theta(\mathbf{a}\mid s)=
\sigma^{-2}\,\big(\partial\boldsymbol{\mu}_\theta(s)/\partial\theta\big)^{\top}
\big(\mathbf{a}-\boldsymbol{\mu}_\theta(s)\big)$, con la derivata della media
(il suo jacobiano) e $\sigma$ fissato: se $\sigma$ è appreso, la stessa
espressione dà il gradiente rispetto ai soli parametri della media. Moltiplicato
per l'esito dell'azione, questo termine sposta la media verso le azioni che
hanno reso di più {cite}`sutton2018reinforcement`.

Si noti che da qui la notazione segue la convenzione dei lavori di deep RL. La
ricompensa $r_t$ è quella che segue l'azione $a_t$, cioè la grandezza che la
sezione su MDP e funzioni valore indicava con $R_{t+1}$: cambia soltanto il
pedice, che si sposta di uno, mentre la grandezza resta la stessa. Per questo
$G_t = \sum_{k\ge t}\gamma^{\,k-t} r_k$ e
$G_t = \sum_{k\ge 0}\gamma^{k} R_{t+1+k}$ sono due scritture dello stesso
ritorno. Stati e azioni si scrivono in minuscolo perché, come annunciato nella
{doc}`sezione sui bandit </ReinforcementLearning/banditi>`, la maiuscola $A_t$
è riservata al *vantaggio*.

`````

## REINFORCE: premiare ciò che ha funzionato

Il primo algoritmo di questa famiglia è REINFORCE, proposto da Ronald
Williams {cite}`williams1992simple`. L'idea è così semplice da sembrare
ingenua: l'algoritmo gioca un'intera partita, osserva com'è andata e poi
*aumenta la probabilità delle azioni che hanno portato a ricompense alte*,
mentre diminuisce quella delle azioni seguite da ricompense basse.

`````{tab} Elementare

È il metodo del "prova e ricorda". Giochi una partita intera, dall'inizio alla
fine. Se hai vinto, ti dici: "qualunque cosa io abbia fatto, la renderò più
probabile la prossima volta"; se hai perso, ti dici il contrario. Ripetuto
migliaia di volte, questo semplice riflesso porta il comportamento verso le
mosse buone, senza che nessuno debba mai spiegare *perché* siano buone.

Il difetto del metodo è evidente, e da qui nascono tutti i miglioramenti
successivi: [il giudizio arriva solo alla fine, ed è uno solo per tutta la
partita]{.pt-matita}. Se hai vinto, l'algoritmo rende più probabili anche le
due o tre mosse pessime che avevi fatto durante la partita; se hai perso, rende
meno probabili anche quelle buone.

Inoltre due partite giocate con la stessa identica strategia possono finire in
modi opposti per puro caso, e di conseguenza la correzione cambia segno da una
partita all'altra. Ne risulta un apprendimento che oscilla: in media procede
nella direzione giusta, ma a strattoni, e impiega moltissimo tempo. Come nella
{doc}`sezione sui metodi Monte Carlo </ReinforcementLearning/monte-carlo>`,
l'ampiezza di queste oscillazioni si misura con la varianza.

Un primo miglioramento si ottiene senza alcuno svantaggio. Quando i punti si
segnano durante la partita, e non solo alla fine, una mossa non può cambiare i
punti segnati prima di lei, e quindi la si giudica soltanto su ciò che viene
dopo. Una mossa dell'ultimo minuto viene giudicata sui punti dell'ultimo
minuto, e la spinta che riceve è tanto più forte quanto più alto è il punteggio
ottenuto da quel momento fino alla fine.

Tutto il metodo, infine, dipende da una condizione: le partite da cui si impara
devono essere state giocate con la stessa strategia che si sta correggendo. Chi
studia le registrazioni delle partite che giocava l'anno scorso sta correggendo
il giocatore che era l'anno scorso. Quanto più nel frattempo è cambiato, tanto
meno quelle registrazioni dicono di lui. Se dopo ogni partita guardi com'è
andata e correggi subito la strategia, la condizione è rispettata senza bisogno
di pensarci. Diventa un problema quando si vuole imparare più volte dalla
stessa partita.

`````

`````{tab} Superiore

REINFORCE stima il gradiente di $J(\theta)$ tramite il *policy gradient
theorem* {cite}`sutton2000policy`:

$$
\nabla_\theta J(\theta) =
\mathbb{E}\Big[ \sum_{t=0}^{T} \gamma^{\,t}\,\nabla_\theta \log \pi_\theta(a_t
\mid s_t)\, G_t \Big],
$$

dove $G_t=\sum_{k\ge t}\gamma^{\,k-t} r_k$ è il ritorno osservato a partire dal
passo $t$.

La derivazione richiede tre passaggi, e seguirli toglie al risultato la sua
apparenza paradossale: un gradiente che dipende dall'ambiente si calcola senza
conoscere l'ambiente. Il primo passaggio usa l’**identità della log-derivata**,
$\nabla_\theta p_\theta = p_\theta\, \nabla_\theta \log p_\theta$, che permette
di scrivere

$$
\nabla_\theta\, \mathbb{E}_{\tau \sim p_\theta}\big[R(\tau)\big]
= \mathbb{E}_{\tau \sim p_\theta}\big[\nabla_\theta \log p_\theta(\tau)\,
R(\tau)\big],
$$

dove $\tau$ è la traiettoria intera e $R(\tau)$ il suo ritorno. Il secondo
passaggio sfrutta la fattorizzazione della probabilità della traiettoria,
$p_\theta(\tau) = p(s_0)
\prod_t \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$: nel logaritmo i
fattori dovuti all'ambiente diventano addendi che non dipendono da $\theta$.
Nella derivata questi addendi si annullano, e con essi l'ambiente scompare
dall'espressione: $\nabla_\theta \log
p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. Il terzo
passaggio è la causalità. Poiché l'azione al passo $t$ non può modificare le
ricompense già ricevute, i termini che moltiplicano il gradiente della
log-probabilità di quell'azione per una ricompensa passata hanno valore atteso
nullo, e a ciascun addendo resta associato solo il ritorno da quel passo
in avanti, scontato a partire dall'istante $0$:
$\sum_{k\ge t}\gamma^{k} r_k=\gamma^{\,t}G_t$. Da qui viene il fattore
$\gamma^{\,t}$ della formula.

L'enunciato vale sotto le ipotesi consuete: $\pi_\theta$ differenziabile in
$\theta$, ricompense limitate, orizzonte finito oppure $\gamma<1$, cioè quanto
basta per scambiare derivata e valore atteso. La distribuzione stazionaria degli
stati serve solo nella formulazione a ricompensa media, che qui non si usa. A
queste ipotesi se ne aggiunge un'altra: il teorema è on-policy.

Nella forma originale del teorema, infatti, al posto di $G_t$ compare
$Q^\pi(s_t,a_t)$. Al suo posto si può usare il ritorno osservato solo perché
$\mathbb{E}[G_t \mid s_t,
a_t] = Q^\pi(s_t,a_t)$, e questa uguaglianza richiede che il seguito della
traiettoria sia stato generato dalla stessa policy che stiamo derivando. PPO
aggira questa ipotesi solo in parte, per poter riusare i dati raccolti dalla
policy vecchia: il rapporto di importance sampling corregge la probabilità
dell'azione, ma stati e vantaggi restano quelli della policy vecchia, e per
questo l'aggiornamento deve restarle vicino.

Il termine $\nabla_\theta \log \pi_\theta(a_t\mid s_t)$ indica *come*
modificare i parametri per rendere più probabile l'azione $a_t$. Se lo si
moltiplica per $G_t$, la modifica viene amplificata quando l'esito è stato
buono e invertita quando è stato cattivo. L'aggiornamento è quindi

$$
\theta \leftarrow \theta + \alpha\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t ,
$$

dove $\alpha$ è il tasso di apprendimento. Si noti, però, che questo
aggiornamento non coincide con la formula del teorema, perché il
$\gamma^{\,t}$ davanti a ciascun addendo è scomparso. Ometterlo è la prassi, e
anche qui la si segue, ma la direzione che si ottiene non è più
$\nabla_\theta J(\theta)$. Nota e Thomas {cite}`nota2020policy` hanno anzi
mostrato che questa direzione non è il gradiente di alcuna funzione, per cui le
garanzie della salita del gradiente non valgono per essa; esiste anche un
esempio costruito appositamente in cui converge a una policy pessima. In
pratica la si usa perché non attenua il segnale dei passi lontani nel tempo,
che con lo sconto esatto avrebbero un peso quasi nullo.

La struttura è quella del *bandit a gradiente* della
{doc}`sezione sui bandit </ReinforcementLearning/banditi>`, che applica lo
stesso aggiornamento a un problema con un solo stato; lì la softmax sulle
preferenze $H(a)$ svolgeva il ruolo di $\pi_\theta(a\mid s)$. In quella sezione
è già comparsa anche la baseline, il rimedio contro la varianza che
l'actor-critic riprende.

Il punto debole di REINFORCE è la varianza: [poiché $G_t$ dipende dall'intero
seguito casuale della partita, le stime sono rumorose e convergono
lentamente]{.pt-matita}.

`````

## Actor-Critic: chi agisce e chi giudica

Per ridurre la varianza di REINFORCE si affianca alla policy una stima del
valore. In questo schema la policy prende il nome di **attore** (*actor*), e la
stima del valore quello di **critico** (*critic*): il critico giudica le mosse
una per una, senza aspettare la fine dell'episodio
({numref}`fig-actor-critic`).

```{figure} ../figures/actor-critic.svg
:name: fig-actor-critic
:alt: Il riquadro Agente contiene Attore e Critico; il Critico passa il vantaggio all'Attore, che invia un'azione all'Ambiente, il quale restituisce stato successivo e ricompensa.
:width: 85%

L'architettura Actor-Critic. L'attore decide la mossa, il critico la giudica e
gli restituisce un segnale che dice di quanto è andata meglio (o peggio) del
previsto: nel disegno quel segnale si chiama *vantaggio*. L'ambiente risponde
con la situazione successiva e la ricompensa.
```

`````{tab} Elementare

L'attore è il giocatore, cioè chi decide le mosse. Il critico è un allenatore a
bordo campo che, dopo ogni mossa, commenta a bassa voce "meglio del previsto"
oppure "peggio del previsto". Il giocatore non deve più aspettare la fine della
partita per sapere com'è andata: riceve un giudizio a ogni mossa e corregge
subito il proprio gioco. In questo modo impara più in fretta e in modo più
stabile.

Naturalmente attore e critico non sono due persone, ma due reti neurali che si
addestrano insieme sulle stesse partite: la prima impara a decidere, la seconda
a prevedere come andrà a finire.

L'allenatore stabilisce il suo «previsto» guardando la situazione prima che la
mossa sia giocata: «da qui, di solito, si ottiene un pareggio». È questo che
rende imparziale il commento successivo. Un allenatore che decidesse quanto era
difficile la situazione *dopo* aver visto la mossa, e alzasse le proprie pretese
solo davanti alle mosse che non gli piacciono, insegnerebbe al giocatore i
propri gusti invece del gioco.

L'allenatore, però, può sbagliare. Il suo «meglio del previsto» è affidabile
quanto le sue previsioni, e all'inizio l'allenatore non ne sa più del
giocatore: i suoi commenti sono giudizi affrettati, che il giocatore prende per
buoni. Il verdetto di fine partita, invece, non sbagliava mai, ma oscillava
molto, perché una partita sola dice poco. [I commenti dell'allenatore arrivano
subito, ma possono essere sbagliati]{.pt-matita}, e il metodo si basa su questo
compromesso.

Fra i due estremi c'è una scelta intermedia, che si può regolare a piacere:
quante mosse l'allenatore aspetta prima di commentare. Se aspetta una mossa
sola, commenta subito e per il resto della partita si affida del tutto al
proprio intuito. Se ne aspetta
dieci, si affida un po’ meno all'intuito, perché nel frattempo ha visto che cosa
è successo. Se aspetta fino alla fine della partita, si torna al "prova e
ricorda".

`````

`````{tab} Superiore

Nell'architettura Actor-Critic operano due reti. L’*attore* è la policy
$\pi_\theta(a\mid s)$, mentre il *critico* stima la funzione valore $V_\phi(s)$.
Al ritorno grezzo $G_t$ si sostituisce il **vantaggio** (*advantage*), definito
come

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s),
$$

cioè di quanto quella singola azione vale più (o meno) della media delle azioni
che $\pi$ sceglierebbe in quello stato. Nessuno dei due termini è noto, per cui
in pratica il vantaggio si *stima*; la stima più semplice è l'errore di
differenza temporale:

$$
\hat A_t = r_t + \gamma\, V_\phi(s_{t+1}) - V_\phi(s_t) .
$$

Come d'uso in deep RL, questa stima si indica con $A_t$, ma resta uno
stimatore, e non coincide con la definizione. Con un critico esatto,
$V_\phi = V^\pi$, vale
$\mathbb{E}[A_t \mid s_t, a_t] = A^\pi(s_t, a_t)$, eppure il singolo $A_t$
resta rumoroso; con un critico inesatto è anche distorto.

La stima $A_t$ misura di quanto l'azione compiuta ha superato le *aspettative*
espresse dal critico, ed è positiva se l'esito è stato migliore del previsto.
La regola di aggiornamento diventa
$\nabla_\theta \log\pi_\theta(a_t\mid s_t)\,A_t$, e la varianza diminuisce per
due ragioni distinte. La prima è che si sottrae la *baseline*
$V_\phi(s_t)$, che non distorce il gradiente, come si verifica subito:

$$
\mathbb{E}_{a\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a\mid s)\, b(s)\big]
= b(s)\sum_a \nabla_\theta \pi_\theta(a\mid s)
= b(s)\,\nabla_\theta\!\!\sum_a \pi_\theta(a\mid s)
= b(s)\,\nabla_\theta 1 = 0 .
$$

Il primo passaggio usa l'identità della log-derivata,
$\pi_\theta\,\nabla_\theta\log\pi_\theta = \nabla_\theta \pi_\theta$, la stessa
che fa comparire il $\log$ nel teorema del gradiente di policy; il secondo
scambia la derivata con la somma. Il calcolo è scritto per azioni discrete: nel
continuo la somma diventa un integrale e lo scambio va giustificato, ma la
conclusione non cambia. Basta che $b$ non dipenda dall'azione: qualunque
funzione del solo stato si può sottrarre senza introdurre distorsione.

La seconda ragione è il *bootstrapping*: si sostituisce il ritorno $G_t$ con
$r_t+\gamma V_\phi(s_{t+1})$, e la stima diventa distorta finché il critico è
impreciso. [Si riduce quindi la varianza accettando un *bias*]{.pt-matita}, e
questo compromesso è alla base dell'actor-critic.

Il vantaggio stimato con l'errore TD a un passo è la scelta più semplice, con
poca varianza e un bias elevato. All'estremo opposto c'è il ritorno completo di
REINFORCE, privo di distorsione ma ad alta varianza. Fra i due estremi si
colloca una famiglia continua di stime, governata da un parametro $\lambda$ che
stabilisce quanto lontano si guarda in avanti prima di affidarsi al critico.
Detto $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ l'errore
TD di un passo, la stima del vantaggio è

$$
\hat{A}_t \;=\; \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l},
$$

che con $\lambda = 0$ si riduce al solo $\delta_t$ e con $\lambda = 1$ coincide
con il ritorno completo meno la baseline. Questa stima prende il nome di
*generalized advantage estimation* {cite}`schulman2016high`, ed è quella che si
usa in pratica in PPO. Attore e critico si addestrano insieme: il critico
affina le proprie stime, e l'attore le usa come segnale per aggiornarsi.

`````

## A3C e PPO

Dallo schema actor-critic derivano due algoritmi che hanno avuto grande
influenza.

**A3C** fa giocare contemporaneamente molte copie dell'agente, ognuna impegnata
nella propria partita in una copia separata del gioco
{cite}`mnih2016asynchronous`.
Il beneficio è lo stesso della memoria di replay in DQN, ottenuto per un'altra
strada. In DQN si mescolavano esperienze estratte da momenti lontani fra loro;
in A3C le esperienze sono già diverse l'una dall'altra, perché nello stesso
istante ogni copia si trova in un punto diverso della propria partita. Di
conseguenza la rete non deve mai correggersi dieci volte di seguito su
situazioni quasi identiche, e l'addestramento oscilla meno. Un beneficio
secondario è che si usano tutti i processori della macchina invece di uno solo.

La sigla sta per *Asynchronous Advantage Actor-Critic*: un actor-critic che
usa il vantaggio e fa lavorare le copie in parallelo, senza che si aspettino a
vicenda. Più spesso si usa la variante sincrona, **A2C**, che aspetta tutte le
copie e poi aggiorna i pesi una volta sola. I suoi risultati sono altrettanto
buoni, e l'asincronia non si è rivelata utile {cite}`wu2017baselines`.

**PPO** (*Proximal Policy Optimization* {cite}`schulman2017proximal`) è oggi
molto diffuso. Gli autori lo presentano come una versione semplificata di un
metodo precedente, TRPO: usa un normale ottimizzatore del primo ordine invece
di risolvere un problema vincolato a ogni passo, e nei loro esperimenti ha
un'efficienza nei campioni almeno pari, cioè impara almeno altrettanto dallo
stesso numero di esperienze. I risultati che ottiene in pratica,
però, dipendono molto dai dettagli dell'implementazione.

```{figure} ../figures/ppo-2017.svg
:name: fig-ppo-clipping
:alt: "Dalla policy vecchia, al centro, si dipartono due frecce. La prima è un passo breve che resta dentro una fascia consentita disegnata attorno al punto di partenza, e viene accettata. La seconda è un salto lungo che esce dalla fascia: l'aggiornamento viene tagliato al bordo, e oltre quel bordo non porta più alcun vantaggio."
:width: 84%

Il clipping di PPO. Non impedisce di migliorare: toglie il guadagno a chi prova
a cambiare troppo in una volta la probabilità di una mossa, per tenere
l'aggiornamento vicino alla policy che ha generato le partite. È un incentivo e
non un divieto: niente impedisce all'aggiornamento di uscire dalla fascia,
semplicemente uscirne non frutta più.
```

Il **clipping** della {numref}`fig-ppo-clipping` serve perché le esperienze
invecchiano in fretta. L'agente ha giocato le partite da cui sta imparando con
la strategia precedente, e non con quella che sta costruendo. Quei dati
indicano in quale direzione conviene spostarsi, ma solo finché le due
strategie si somigliano: dopo un passo troppo lungo descrivono il comportamento
di un'altra strategia.

Quanto le due policy si somiglino su una mossa si misura con il rapporto fra la
probabilità che le assegna la policy nuova e quella che le assegnava la
vecchia,
$\rho_t = \pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$. Ad
esempio, se la mossa aveva probabilità $10\%$ e adesso ha il $12\%$, il
rapporto vale $1{,}2$; se la probabilità non è cambiata, vale $1$. La fascia
disegnata nella figura va appunto da $0{,}8$ a $1{,}2$, cioè da un quinto in
meno a un quinto in più.

L'addestramento sposta i pesi della rete per far crescere il ritorno atteso, e
valuta ogni spostamento con una stima di quanto lo farebbe crescere. Appena si
esce dalla fascia dalla parte in cui si rischia di esagerare, però, quella
stima smette di crescere, per quanto ci si sposti ancora. [Il passo resta
consentito, ma non porta più alcun miglioramento, e una rete che cerca di
migliorare non ha motivo di compierlo]{.pt-matita}.

`````{tab} Elementare

Quando aggiorni una strategia, il rischio è esagerare: un solo passo troppo
lungo può rovinare ore intere di apprendimento. Il nome di PPO indica il
rimedio (*proximal* vuol dire «vicino»): un freno pensato per tenere la
strategia nuova a poca distanza da quella che ha giocato le partite.

Il freno, però, agisce da un lato solo, e il lato dipende da com'è andata la
mossa. Prendi una mossa andata bene, che la strategia vecchia sceglieva il
$10\%$ delle volte. Portarla al $12\%$ conviene; portarla al $15\%$ non dà
alcun beneficio in più, perché oltre il bordo della fascia il miglioramento si
ferma, ed è proprio lì che si rischia di esagerare.

Se invece l'aggiornamento l'ha fatta scendere al $5\%$, riportarla su conviene
per intero, perché perdere una mossa buona non è il pericolo da cui il freno
protegge. Per una mossa andata male i lati si scambiano: farla scendere
conviene solo fino all’$8\%$, mentre, se è salita, riportarla giù conviene
sempre. Anche dal lato in cui agisce, poi, il freno toglie il beneficio di
allontanarsi ma non lo vieta: «vicino» resta un'intenzione, e quanto le due
strategie si somiglino davvero va misurato.

I passi lunghi si possono anche vietare davvero. È la strada più vecchia, quella
che PPO ha semplificato: si misura di quanto la strategia nuova differisce dalla
vecchia e, se la differenza supera una soglia, si accorcia il passo finché non
rientra. Questa strada mantiene la promessa, ma a ogni passo la misura e
l'accorciamento vanno ripetuti, con molto codice da scrivere e molti calcoli da
eseguire. PPO ottiene quasi lo stesso
effetto con due righe di codice dentro un addestramento normale.

Al numero che l'addestramento fa crescere si aggiunge poi un piccolo premio per
la strategia che non si riduce a giocare sempre la stessa mossa. Serve a evitare
che la strategia si irrigidisca su un'unica risposta prima di aver visto
abbastanza.

Infine, se si misura di quanto PPO superi la strada più vecchia, si scopre che
il miglioramento dipende poco dal freno e viene soprattutto da nove
accorgimenti di programmazione: riportare i numeri sulla
stessa scala, tagliare quelli fuori misura, scegliere i valori da cui far
partire la rete, e altri dello stesso genere. Fra l'algoritmo descritto sulla
carta e il programma che lo esegue c'è spesso più distanza che fra due
algoritmi diversi.

`````

`````{tab} Superiore

PPO massimizza un obiettivo con clipping (*clipped*):

$$
L^{\text{CLIP}}(\theta) =
\mathbb{E}\big[\min\!\big(\rho_t A_t,\
\operatorname{clip}(\rho_t,\,1-\epsilon,\,1+\epsilon)\,A_t\big)\big],
$$

dove $\rho_t = \dfrac{\pi_\theta(a_t\mid
s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}$ è il rapporto tra la nuova e la
vecchia policy, e $\epsilon$ (tipicamente $0{,}2$) fissa la larghezza della
fascia entro la quale lo spostamento continua a migliorare l'obiettivo. Questo
rapporto è quello di importance sampling incontrato nella sezione sui metodi
Monte Carlo, che permette di valutare una policy con dati generati da un'altra,
qui limitato a un singolo passo. Ne eredita anche il limite: il rapporto può
assumere valori molto grandi e destabilizzare la stima. Per questo il
*clipping* toglie, campione per campione, il guadagno che si otterrebbe
spingendo $\rho_t$ fuori dall'intervallo $[1-\epsilon,1+\epsilon]$.

Il clipping, però, agisce da un lato solo, e il lato dipende dal segno del
vantaggio.

Se l'azione è andata meglio del previsto ($A_t>0$), il $\min$ interviene a
destra: oltre $1+\epsilon$ l'obiettivo diventa costante e il gradiente si
annulla, mentre sotto $1-\epsilon$ il gradiente resta intero, perché rendere
*meno* probabile un'azione buona non è il rischio da cui ci si vuole
proteggere. Se l'azione è andata peggio del previsto ($A_t<0$), i due lati si
scambiano: il taglio interviene sotto $1-\epsilon$, mentre sopra $1+\epsilon$
non interviene affatto.

Ad esempio, con $\epsilon=0{,}2$, $A_t=-1$ e $\rho_t=5$, cioè con un rapporto
pari a più di quattro volte l'estremo superiore della fascia ($1{,}2$),
l'obiettivo vale $-5$ e la sua derivata rispetto a $\rho_t$ vale $-1$: il
gradiente è intero e il clipping non interviene. In generale, dei quattro casi
fuori dalla fascia (vantaggio positivo o negativo, rapporto sopra o sotto la
fascia), in due il clipping non interviene affatto, e la differenziazione
automatica lo conferma caso per caso:

```python
import torch

eps = 0.2
print("vantaggio  rapporto  obiettivo  derivata")
for vantaggio in (+1.0, -1.0):
    for valore in (0.5, 0.9, 1.1, 1.5, 5.0):
        rapporto = torch.tensor(valore, requires_grad=True)
        tosato = torch.clamp(rapporto, 1 - eps, 1 + eps)
        obiettivo = torch.min(rapporto * vantaggio, tosato * vantaggio)
        obiettivo.backward()                 # derivata rispetto al rapporto
        print(f"{vantaggio:+9.1f} {valore:9.1f} {obiettivo.item():10.2f} "
              f"{rapporto.grad.item():9.1f}")
```

```text
vantaggio  rapporto  obiettivo  derivata
     +1.0       0.5       0.50       1.0
     +1.0       0.9       0.90       1.0
     +1.0       1.1       1.10       1.0
     +1.0       1.5       1.20       0.0
     +1.0       5.0       1.20       0.0
     -1.0       0.5      -0.80       0.0
     -1.0       0.9      -0.90      -1.0
     -1.0       1.1      -1.10      -1.0
     -1.0       1.5      -1.50      -1.0
     -1.0       5.0      -5.00      -1.0
```

La derivata si annulla solo dove il $\min$ sceglie il termine limitato dal
clipping, cioè sopra la fascia quando il vantaggio è positivo e sotto la fascia
quando è negativo.

Il clipping garantisce meno di quanto il nome suggerisca. È un'euristica del
primo ordine calcolata per singolo campione, e non un vincolo. Niente impedisce
a $\rho_t$ di uscire dall'intervallo: il gradiente si annulla solo dove il
campione è già stato limitato dal clipping, e PPO esegue più epoche di
minibatch sugli stessi dati. In particolare, al primo passo di ogni
aggiornamento la nuova policy coincide con la vecchia, tutti i rapporti valgono
$1$ e il clipping non agisce su nulla: quel passo è esattamente quello
dell'obiettivo non vincolato.

Anche alla prova empirica il clipping non basta. Engstrom e colleghi
{cite}`engstrom2020implementation` verificano infatti che nessuno dei tre
algoritmi messi a confronto riesce a mantenere i rapporti dentro l'intervallo
$[1-\epsilon,1+\epsilon]$, nemmeno PPO, il cui obiettivo è progettato proprio
per contenerli. Questo intervallo va però distinto dalla regione di fiducia in
divergenza di Kullback-Leibler di TRPO, che viene imposta in modo rigoroso,
quasi per costruzione. Con gli iperparametri migliori la divergenza media resta
contenuta anche per PPO, ma secondo gli autori a contenerla è il modo in cui
l'obiettivo viene ottimizzato (tasso di apprendimento, momento, ottimizzazioni
di contorno), più che il clipping.

Così descritto, il clipping può sembrare un espediente, ma nasce come sostituto
meno costoso di un'idea precisa, che lo precede. **TRPO** (*Trust Region Policy
Optimization*) {cite}`schulman2015trust` formula il problema come una
massimizzazione vincolata: si massimizza lo stesso obiettivo con importance
sampling, imponendo però che la nuova policy resti vicina alla vecchia in
divergenza di Kullback-Leibler,

$$
\max_\theta\ \mathbb{E}\big[\rho_t A_t\big]
\quad \text{soggetto a} \quad
\mathbb{E}\big[D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}} \,\|\, \pi_\theta)\big]
\le \delta ,
$$

dove $\delta$ è il raggio ammesso, cioè la massima divergenza consentita tra la
nuova policy e la vecchia. Questo parametro svolge il ruolo dell’$\epsilon$ di
PPO, ma si misura in divergenza e non in rapporto fra probabilità; inoltre in
TRPO agisce come vincolo rigido, in PPO come incentivo. (Il simbolo $\delta$
indica qui una soglia scalare e non va confuso con l'errore TD $\delta_t$ della
stima del vantaggio.)

Il vincolo definisce una **regione di fiducia** (*trust region*), cioè l'intorno
entro il quale l'approssimazione lineare dell'obiettivo è ancora attendibile.
Serve per la stessa ragione del clipping di PPO. Una policy, infatti, non è un
modello supervisionato qualunque, perché determina i dati che raccoglierà; per
questo un passo troppo lungo non produce un errore recuperabile, ma una policy
che smette di visitare gli stati utili.

Lo svantaggio di TRPO è il costo computazionale. Si linearizza l'obiettivo
attorno a $\theta_{\text{old}}$, con gradiente $\mathbf{g}=\nabla_\theta\,
\mathbb{E}[\rho_tA_t]$, e si approssima la divergenza al secondo ordine con
$\tfrac12\,\Delta\theta^{\top}\mathbf{F}\,\Delta\theta$, dove $\mathbf{F}$ è la
matrice di informazione di Fisher e $\Delta\theta=\theta-\theta_{\text{old}}$.
Il passo vincolato ha allora una forma chiusa,

$$
\Delta\theta =
\sqrt{\frac{2\delta}{\mathbf{g}^{\top}\mathbf{F}^{-1}\mathbf{g}}}\;
\mathbf{F}^{-1}\mathbf{g},
$$

cioè il gradiente naturale, con un passo scelto in modo da arrivare al bordo
della regione di raggio $\delta$. Il prodotto $\mathbf{F}^{-1}\mathbf{g}$ si
calcola con il metodo del gradiente coniugato, senza mai invertire
$\mathbf{F}$, e una ricerca di linea controlla che il vincolo vero, non
approssimato, sia rispettato. Il metodo funziona, ma è pesante da eseguire e
laborioso da implementare. PPO propone di ottenere l'effetto desiderato, cioè
non allontanarsi troppo dalla policy vecchia, con un `min` e un `clip` dentro
un normale ottimizzatore del primo ordine.

A rigore l'obiettivo che si implementa non è soltanto $L^{\text{CLIP}}$: gli si
aggiungono la perdita del critico e un piccolo bonus di entropia,

$$
L^{\text{CLIP}} - c_1 L^{\text{VF}} + c_2\, \mathcal{H}[\pi_\theta],
$$

dove $L^{\text{VF}}$ è l'errore quadratico del critico,
$\mathcal{H}[\pi_\theta]$ è l'entropia media della policy (la stessa
$\mathcal{H}$ che la
{doc}`sezione sul controllo continuo <controllo-continuo>` definirà come
$-\mathbb{E}_{a\sim\pi}[\log\pi(a\mid s)]$) e $c_1, c_2$ sono due pesi fissi.
Il terzo termine impedisce alla policy di collassare troppo presto su un'unica
azione. È lo stesso termine che diventerà il tratto distintivo di SAC, ma qui
compare con un peso molto più piccolo e uno scopo più modesto.

Si potrebbe concludere che PPO si sia affermato perché il clipping è
«abbastanza corretto». La letteratura smentisce questa spiegazione a
posteriori, per due ragioni.

La prima ragione è che il confronto con TRPO non avviene fra un'euristica e un
teorema. Il teorema di miglioramento monotono su cui TRPO si fonda richiede
infatti il massimo della
KL su tutti gli stati e un coefficiente di penalità, mentre la formula di TRPO
che si implementa ne è già un rilassamento, basato sulla KL media. Anche TRPO,
nella forma in cui si usa, ha quindi già rinunciato alla garanzia.

La seconda ragione è che il miglioramento che PPO ottiene in pratica rispetto a
TRPO deriva in gran parte da altri fattori. Engstrom e colleghi
{cite}`engstrom2020implementation` isolano nove ottimizzazioni presenti
nell'implementazione di riferimento (normalizzazione e clipping delle
osservazioni, scalatura e clipping della ricompensa, clipping della value
function, inizializzazione ortogonale, annealing del passo di Adam, attivazioni
tanh, clipping globale del gradiente). Secondo i loro risultati sono queste, e
non l'obiettivo con clipping, a spiegare la maggior parte del miglioramento. Lo
studio indipendente di Andrychowicz e colleghi {cite}`andrychowicz2021what`,
condotto su più di 250.000 agenti addestrati, parte dalla stessa constatazione.
Questa seconda ragione insegna più della prima: in deep RL la distanza fra
l'algoritmo pubblicato e il codice che lo esegue è spesso maggiore di quella che
separa due algoritmi diversi.

`````

In sintesi, REINFORCE, l'actor-critic e PPO costituiscono la struttura
portante dei metodi a gradiente di policy: una policy che si aggiorna per
salita del gradiente, un critico che riduce la varianza della stima e un
obiettivo con clipping che scoraggia i passi lunghi senza vietarli.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- I metodi a gradiente di policy imparano direttamente a decidere. Invece di
  dare un voto a ogni mossa e poi scegliere la migliore, regolano la *tendenza*
  dell'agente, come si addestra un cane rendendo più probabili i comportamenti
  che gli hanno procurato un premio. È la strada naturale quando le mosse
  possibili non sono un elenco di poche voci.
- REINFORCE è il "prova e ricorda": si gioca una partita intera e, se è
  andata bene, si rende più probabile tutto ciò che si è fatto. È semplice, ma
  lento, e oscilla molto, perché il giudizio arriva solo alla fine.
- Actor-Critic affianca al giocatore un allenatore a bordo campo che commenta
  ogni mossa ("meglio del previsto", "peggio del previsto"): l'apprendimento
  diventa più rapido e più stabile, anche se, finché l'allenatore è inesperto, i
  suoi commenti sono imprecisi. A3C fa giocare molti attori in parallelo. PPO
  scoraggia i passi lunghi invece di vietarli: a chi si allontana troppo dalla
  strategia che ha giocato le partite toglie il premio, non la possibilità. È
  diffuso perché è semplice da programmare, ma i suoi risultati dipendono molto
  dai dettagli dell'implementazione.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- I metodi a gradiente di policy apprendono direttamente
  $\pi_\theta(a\mid s)$, e per questo si adattano ad azioni continue e a
  strategie stocastiche.
- REINFORCE aumenta la probabilità delle azioni seguite da ritorni alti,
  ma soffre di varianza elevata.
- Actor-Critic aggiunge un critico $V_\phi(s)$ che fornisce il *vantaggio*
  $A_t$, riducendo la varianza: la baseline non distorce (basta che non dipenda
  dall'azione), il bootstrapping sì. A3C parallelizza gli attori; PPO
  scoraggia i passi lunghi con il *clipping*, che è un'euristica del primo
  ordine e non un vincolo di trust region; il miglioramento misurato rispetto
  a TRPO viene in larga parte dalle ottimizzazioni di implementazione
  {cite}`engstrom2020implementation`.
```
`````

Una policy, però, non deve necessariamente decidere da sola: può guidare la
{doc}`ricerca ad albero Monte Carlo <mcts-alphago>`, ed è questa combinazione a
portare ad AlphaGo. PPO tornerà poi in un contesto diverso, l'allineamento dei
modelli linguistici, trattato nella {doc}`sezione sul post-addestramento
</Transformers/post-training>`.
