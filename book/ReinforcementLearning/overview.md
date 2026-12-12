---
titolo_ricerca: "Reinforcement learning: imparare per tentativi"
descrizione: "Che cos'è il reinforcement learning: agente, ambiente e
  ricompensa, la differenza dall'apprendimento supervisionato e il dilemma fra
  esplorare e sfruttare."
---
# Reinforcement Learning: imparare per tentativi

```{image} ../figures/aperture/reinforcement-learning.png
:class: pt-apertura only-light
:width: 100%
:alt: Un bambino muove il primo passo con le braccia aperte per stare in equilibrio, e dietro di lui una fila di piccole impronte irregolari.
```

```{image} ../figures/aperture/reinforcement-learning-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un bambino muove il primo passo con le braccia aperte per stare in equilibrio, e dietro di lui una fila di piccole impronte irregolari.
```

Nessuno insegna a un bambino a camminare elencandogli la sequenza esatta delle
contrazioni muscolari. Il bambino prova, oscilla, cade, si rialza, fa un passo
e cade di nuovo. A ogni tentativo il mondo gli restituisce un giudizio, anche
se nessuno lo pronuncia: un tonfo doloroso, oppure un metro guadagnato verso il
divano. Settimana dopo settimana, quei giudizi danno forma a un modo di
muoversi che nessun manuale ha mai descritto. Il **reinforcement learning**
(apprendimento per rinforzo, spesso abbreviato in RL) consiste in questo:
imparare a comportarsi dalle conseguenze delle proprie azioni, senza esempi già
etichettati.

Il nome è già comparso in fondo al {doc}`capitolo sulla ricerca
</Ricerca/quando-il-mondo-non-si-conosce>`, come la via che resta quando le
regole del mondo non si possono più consultare. Il bambino si trova in questa
condizione: non può provare un passo nella propria testa per vedere dove lo
porta, ma deve compierlo davvero, e solo dopo scopre che cosa succede.

## Agente, ambiente, ricompensa

Il problema ha tre protagonisti. L’**agente** (*agent*) è chi prende le
decisioni, come il bambino, un robot o un programma che gioca a scacchi.
L’**ambiente** (*environment*) è tutto il resto, cioè il mondo con cui
l'agente interagisce senza poterlo controllare. La **ricompensa** (*reward*) è
un numero che l'ambiente restituisce dopo ogni azione, per indicare quanto è
andata bene.

A ogni passo l'agente osserva la situazione in cui si trova e compie
un’azione. Questa situazione si chiama **stato** (*state*), ed è la
descrizione del mondo su cui l'agente basa la propria scelta. In risposta
all'azione l'ambiente passa a un nuovo stato e consegna all'agente una
ricompensa; poi il ciclo ricomincia ({numref}`fig-rl-ciclo`). L'agente non
cerca di rendere massima la ricompensa del momento, ma la somma di tutte
quelle che riceverà da qui alla fine. Questa somma si chiama **ritorno**
(*return*).

Nel ritorno, però, le ricompense lontane possono pesare meno di quelle vicine:
ogni passo di attesa le moltiplica per uno stesso numero $\gamma$, compreso fra
zero e uno, detto **fattore di sconto** (*discount factor*). Se $\gamma$ è
minore di uno e le ricompense non crescono senza limite, la somma resta un
numero finito anche in una partita che non finisce mai, come dimostra il
calcolo della sezione {doc}`MDP e funzioni valore <mdp-valore>`.

```{figure} ../figures/rl-ciclo-interazione.svg
:name: fig-rl-ciclo
:alt: Due riquadri, Agente e Ambiente, collegati da due frecce che formano un anello. La freccia superiore va dall'Agente all'Ambiente ed è etichettata Azione. La freccia inferiore torna dall'Ambiente all'Agente ed è etichettata Nuovo stato e Ricompensa.
:width: 90%

Il ciclo di interazione del reinforcement learning: l'agente compie un'azione,
l'ambiente risponde con un nuovo stato e una ricompensa, e l'anello si richiude.
Accanto a ogni etichetta il disegno riporta una lettera con un piccolo indice
in basso: la lettera è l'iniziale della grandezza ($a$ per azione, $s$ per
stato, $r$ per ricompensa), e l'indice è il numero del passo. L'azione si
compie al passo $t$; lo stato nuovo e la ricompensa arrivano subito dopo, al
passo $t+1$.
```

Prima di qualunque algoritmo c'è una domanda: chi decide la ricompensa? Non la
decide l'agente, e nemmeno il mondo: la scrive chi imposta il problema. In un
videogioco il punteggio esiste già, e si usa quello. Per un robot che deve
imparare a camminare, invece, qualcuno deve stabilire che una caduta vale $-5$
e un metro guadagnato vale $+1$. La scelta della ricompensa è una decisione di
progetto delicata, perché [un agente ottimizza i numeri che riceve, non le
intenzioni di chi li ha scritti]{.pt-matita}. Se lo si premia per la velocità,
ad esempio, l'agente può imparare a buttarsi in avanti e a cadere in fretta.

Chi imposta il problema può anche aggiungere premi intermedi, per guidare
l'agente invece di lasciarlo cercare senza indicazioni. La tecnica si chiama
*reward shaping*, cioè «dare forma alla ricompensa», e va usata con cautela: un
premio intermedio può cambiare quale sia il comportamento migliore, senza che
nessuno se ne accorga. Se un robot riceve un premio per ogni passo che lo
avvicina all'uscita, ad esempio, e allontanarsi non gli costa nulla, può
scoprire che gli conviene andare avanti e indietro davanti alla porta, perché
a ogni avvicinamento il premio si ripete. Esiste una sola forma di premio
aggiuntivo che lascia invariata la strategia migliore in qualunque problema
{cite}`ng1999policy`, e la descrive la sezione su {doc}`esplorazione e
ricompensa </DeepReinforcementLearning/esplorazione-e-ricompensa>`.

La regola con cui l'agente sceglie l'azione in ogni stato si chiama
**policy** e si indica con $\pi$. Nel reinforcement learning imparare vuol
dire trovare una policy che renda massimo il ritorno medio.

`````{tab} Elementare

In un videogioco guardi lo schermo, premi un tasto e il gioco risponde: compare
una schermata nuova, e il punteggio sale o scende di qualche punto. Lo schermo
è lo stato, il tasto è l'azione, i punti sono la ricompensa. Il numero che vuoi
far crescere è il totale che avrai a fine partita, cioè il ritorno: i punti di
questo istante contano solo per quanto aggiungono al totale.

L'agente insegue soltanto quel totale, quindi tutto ciò che gli si chiede va
espresso in punti. Se lo si vuole veloce e anche prudente, velocità e prudenza
vanno combinate in un punteggio solo, e quanto debba contare l'una rispetto
all'altra lo decide chi imposta il gioco.

Nel totale i punti lontani possono pesare meno di quelli vicini, nella misura
stabilita dal fattore di sconto: un numero fra zero e uno che chi imposta il
gioco fissa prima che la partita cominci. Con un fattore vicino a zero,
l'agente raccoglie le monete a portata di mano e ignora la chiave in fondo al
livello. Con un fattore vicino a uno, rinuncia alle monete e va a prendere la
chiave, perché dietro la porta che apre ci sono molte più monete.

Un fattore uguale a uno, però, crea un problema nei giochi senza traguardo,
quelli in cui si corre, si raccolgono monete e, finché non si sbaglia, si va
avanti per sempre. Con quel fattore un punto fra mille schermate conta quanto
un punto adesso, e la domanda "quanti punti prendo in tutto?" resta senza
risposta per chi gioca bene: la sua partita non finisce, e il totale non si
ferma su nessun numero. Nelle partite che prima o poi finiscono, invece, il
problema non si pone: i punti da sommare sono in numero finito, e il fattore si
può fissare a uno senza rischi.

Con l'esperienza l'agente si costruisce un voto per ogni schermata e per ogni
tasto: quanti punti gli porterà in tutto premere quel tasto in quella schermata
e poi giocare secondo le sue abitudini. Quelle abitudini ("in questa schermata
salto sempre") sono la policy, e voti e abitudini si migliorano a turno.

Si può partire da abitudini qualsiasi, anche scelte a caso. A ogni giro i voti
dicono quanti punti portano le abitudini del momento; poi le abitudini si
spostano verso i tasti con i voti più alti, e per le abitudini nuove si
ricalcolano i voti.

`````

`````{tab} Superiore

Formalmente l'interazione si descrive come un processo decisionale di Markov
(*Markov Decision Process*, MDP). A ogni passo $t$ l'agente osserva lo stato
$S_t$ e sceglie un'azione $A_t$ secondo la propria policy $\pi(a \mid s)$;
l'ambiente transita allora nello stato $S_{t+1}$ e restituisce una ricompensa
scalare $R_{t+1}$. Le lettere maiuscole indicano le variabili aleatorie, le
minuscole $s$, $a$, $r$ i valori che assumono. L'obiettivo è massimizzare non
la ricompensa immediata, ma il ritorno (*return*) scontato:

$$
G_t = \sum_{k=0}^{\infty} \gamma^{k}\, R_{t+1+k},
\qquad \gamma \in [0,1] .
$$

Questa formulazione si fonda su un'ipotesi, che Sutton e Barto chiamano
*ipotesi della ricompensa* (*reward hypothesis*), secondo cui ogni scopo si può
esprimere come massimizzazione del valore atteso della somma di un segnale
scalare {cite}`sutton2018reinforcement`. L'ipotesi può non valere:
obiettivi multipli o vincoli da rispettare vi rientrano soltanto se si sceglie
come combinarli in un numero solo, e questa scelta fa parte del progetto.

Nella formula del ritorno $\gamma$ è il fattore di sconto: quando è vicino a
$1$ l'agente è lungimirante e dà peso al futuro lontano, mentre quando è
vicino a $0$ è miope e tiene conto soltanto della ricompensa immediata. Nei
compiti **continui** (*continuing tasks*), che non terminano mai, la scelta
standard è $\gamma < 1$, perché senza sconto la somma infinita può non
convergere (basta una ricompensa costante diversa da zero); in alternativa, in
questi compiti si cambia criterio e si massimizza la ricompensa media per
passo. Nei compiti **episodici** (*episodic tasks*), che prima o poi terminano,
la somma ha un numero finito di termini, e il valore $\gamma = 1$ è ammesso e
molto usato.

Cercare la policy ottima $\pi^{*}$ equivale a massimizzare
$\mathbb{E}_\pi[G_t]$. Molti algoritmi lo fanno stimando funzioni valore come
$Q^\pi(s,a) = \mathbb{E}_\pi[G_t \mid S_t=s,\, A_t=a]$, cioè il ritorno atteso
partendo da $s$, eseguendo $a$ e seguendo poi $\pi$. A partire da queste stime
migliorano la policy, scegliendo in ogni stato l'azione con il valore
stimato più alto. Altri metodi, come il gradiente di policy, ottimizzano invece
$\pi$ direttamente.

`````

## Cosa lo distingue dall'apprendimento supervisionato

Nell'apprendimento supervisionato ogni esempio arriva con la sua risposta
corretta, cioè con la sua etichetta: questa foto è un gatto, quella casa vale
300 000 euro. Il programma deve soltanto imparare a imitare quelle risposte.
Nel reinforcement learning, invece, non c'è una risposta corretta da imitare,
perché nessuno la conosce.

`````{tab} Elementare

Nessuno dice mai all'agente "la mossa giusta era questa". L'agente riceve
soltanto una ricompensa, che dice *quanto è andata bene* e non *che cosa
avrebbe dovuto fare*. Il punto più difficile è il ritardo con cui la
ricompensa arriva. Negli scacchi, ad esempio, il punteggio resta a zero per
tutta la partita, e ti accorgi che una mossa era un errore trenta mosse dopo,
quando perdi. Quale mossa ringraziare per la vittoria, e quale incolpare per
la sconfitta? È il problema dell’**assegnazione del merito** (*credit
assignment*), la difficoltà centrale del campo.

C'è poi una seconda differenza, meno evidente ma altrettanto importante. Chi
impara a riconoscere i gatti riceve un mazzo di foto già pronto, e quel mazzo
resta lo stesso sia che risponda bene sia che risponda male. Chi impara a
giocare a scacchi, invece, costruisce il suo mazzo con le mosse che fa: se
apre sempre allo stesso modo, per anni vedrà le stesse posizioni e delle altre
non saprà niente. [Le partite su cui ci si allena, quindi, dipendono dal modo
in cui si gioca]{.pt-matita}, e cambiano appena quel modo cambia.

Aspettare la fine della partita per sapere quale mossa ringraziare è troppo
lento. Si può invece dare a ogni mossa, in ogni posizione, un voto provvisorio,
anche approssimativo: quanti punti ti aspetti di raccogliere da lì in avanti
se fai quella mossa. È lo stesso voto che nel capitolo sulla ricerca si dava
alle posizioni di mezzo, con una differenza: qui nessuno lo scrive a mano,
perché lo si impara giocando.

Dopo ogni mossa si sommano due cose: i punti guadagnati subito e il voto
migliore fra quelli delle mosse possibili nella posizione nuova. Questo secondo
voto si riduce con il fattore di sconto, perché i suoi punti arriveranno un
passo più tardi. Il voto della mossa appena fatta si sposta di poco verso
questo totale. Così nessuno deve aspettare l'ultima mossa, eppure il giudizio
finale, quando arriva, risale all'indietro di posizione in posizione fino
all'apertura.

`````

`````{tab} Superiore

I due problemi differiscono nella struttura del segnale e dei dati.
Nell'apprendimento supervisionato le coppie $(\mathbf{x}, y)$ sono
indipendenti, e l'etichetta $y$ fornisce direttamente il segnale di errore. Nel
RL il segnale è una ricompensa scalare, potenzialmente ritardata e sparsa, e i
dati non sono indipendenti: l'azione corrente influenza lo stato successivo, e
quindi [la distribuzione degli esempi dipende dalla policy
stessa]{.pt-matita}. L'assegnazione temporale del merito si affronta con i
metodi a differenze temporali (*temporal-difference*, TD) e con l'equazione di
Bellman, che scompone il ritorno nella ricompensa immediata più il valore
scontato dello stato successivo:

$$
Q^{*}(s,a) = \mathbb{E}\!\left[\, R_{t+1} + \gamma \max_{a'} Q^{*}(S_{t+1}, a')
\;\middle|\; S_t = s,\ A_t = a \,\right] .
$$

In sostanza, il *Q-learning* e le sue versioni profonde aggiornano $Q$
spostandolo verso il membro destro di questa uguaglianza.

`````

## Il dilemma esplorazione–sfruttamento

Nessun agente può sottrarsi a una scelta che tutti conosciamo bene: sfruttare
ciò che si sa già, oppure esplorare alternative che potrebbero rivelarsi
migliori.

`````{tab} Elementare

Hai un ristorante preferito che non ti delude mai. Quando in città ne apre uno
nuovo, lo provi o resti sul sicuro? Se scegli sempre il posto che conosci
(**sfruttamento**, *exploitation*), non scoprirai mai un locale migliore. Se
provi sempre posti nuovi (**esplorazione**, *exploration*), sprechi serate in
locali mediocri. Un buon agente fa entrambe le cose: [sfrutta quasi sempre ciò
che sa, ma ogni tanto azzarda]{.pt-matita}, perché soltanto azzardando può
scoprire ricompense che non sospettava.

Questa strategia ha un nome, **$\varepsilon$-greedy**, che si legge
"epsilon-greedy". *Greedy* in inglese vuol dire "avido", ed è avido chi sceglie
sempre l'opzione che in quel momento sembra la migliore; $\varepsilon$
(epsilon) è invece la piccola probabilità con cui si azzarda, ad esempio una
volta su dieci.

Il valore giusto di questa probabilità dipende da quanto conosci la città.
Appena ti sei trasferito non hai ancora un preferito da difendere, e i giudizi
che ti sei fatto valgono poco: conviene quindi provare quasi ogni sera un posto
diverso. Dopo un anno di cene i giudizi sono solidi, e continuare a scegliere a
caso una sera su dieci diventa uno spreco di serate. Per questo la probabilità
di azzardare parte alta e si abbassa man mano che si impara.

L'azzardo, inoltre, si può distribuire meglio che con un sorteggio. Quando
rinunci al solito posto, conviene scegliere più spesso i locali che promettono
di più, invece di trattarli tutti allo stesso modo. E fra due posti che finora
sono sembrati ugualmente buoni conviene tornare in quello provato meno volte,
perché lì una sorpresa è ancora possibile.

`````

`````{tab} Superiore

Il compromesso fra esplorazione e sfruttamento si formalizza con strategie come
**$\varepsilon$-greedy**: con probabilità $1-\varepsilon$ l'agente sceglie
l'azione stimata migliore, con probabilità $\varepsilon$ ne sceglie una a caso.

$$
A_t =
\begin{cases}
\arg\max_a Q(S_t, a) & \text{con probabilità } 1-\varepsilon, \\
\text{azione casuale} & \text{con probabilità } \varepsilon .
\end{cases}
$$

In pratica [$\varepsilon$ parte alto e decresce nel tempo]{.pt-matita}: in
questo modo l'agente esplora molto all'inizio, quando le stime di $Q$ sono
ancora grossolane, e sfrutta sempre di più man mano che le stime diventano
affidabili. Strategie più raffinate non affidano l'esplorazione a
un'estrazione uniforme: la regola *softmax* distribuisce la probabilità in base
ai valori stimati, assegnando più peso alle azioni che promettono di più,
mentre *Upper Confidence Bound* e i bonus di curiosità privilegiano le azioni
la cui stima è più incerta.

`````

## Da TD-Gammon in poi

Il RL non è un'idea nuova, ma i momenti che ne hanno mostrato la potenza sono
stati pochi. Uno di questi risale ai primi anni Novanta, quando all'IBM Gerald
Tesauro costruì **TD-Gammon** {cite}`tesauro1995temporal`, un programma che
imparò a giocare a backgammon (il gioco da tavolo con le pedine e i dadi)
quasi al livello dei campioni umani.

Il programma usava una rete neurale per stimare, in ogni posizione, la
probabilità di vincere. Dopo ogni mossa, la stima della posizione appena
lasciata veniva avvicinata a quella della posizione nuova: si tratta
dell'apprendimento per differenze temporali, nella variante TD($\lambda$)
ricostruita nella sezione sul {doc}`Q-learning e le differenze temporali
<q-learning>`.

TD-Gammon giocava contro sé stesso, muovendo per entrambe le parti, e l'unico
segnale che riceveva dall'esterno era l'esito della partita. Nessuno gli diceva
quale mossa fosse buona; alla fine, però, una delle due parti aveva vinto, e
questo giudizio bastava per stabilire quali stime correggere. Le versioni
migliori si allenarono su un milione e mezzo di partite, da cui emersero
aperture che in seguito i maestri adottarono.

Le due tappe successive sono il DQN, che nel 2015 ha imparato a giocare ai
videogiochi Atari guardando soltanto i pixel dello schermo, e AlphaGo, che nel
2016 ha battuto Lee Sedol al Go. Entrambi richiedono reti profonde al posto
delle tabelle dei metodi classici, e aprono il
{doc}`capitolo sul Deep Reinforcement Learning
</DeepReinforcementLearning/overview>`.

## Dai bandit ai valori degli stati

Cominciamo da una versione del problema ridotta al solo dilemma fra
esplorazione e sfruttamento: i bandit a più braccia, in cui lo stato non cambia
mai e l'unica domanda è quale leva tirare. Poi reintroduciamo lo stato che
cambia, e con esso la domanda su cui si regge tutto il resto: quanto vale
trovarsi in un certo stato, cioè quanta ricompensa ci si può aspettare di
raccogliere da lì in avanti.

Dopo i bandit, tre metodi rispondono a questa domanda, ordinati secondo ciò che
devono sapere prima di cominciare. Il primo richiede la mappa del mondo, cioè
dove porta ogni azione e quale ricompensa dà, e con la mappa a disposizione
calcola i valori senza giocare nemmeno una partita. Si tratta quindi ancora di
pianificazione, come nel capitolo sulla ricerca, e i suoi calcoli sono quelli
che gli altri due metodi ripetono senza la mappa.

Il secondo non ha bisogno di sapere niente: gioca partite intere e fa
la media dei risultati. Il terzo non aspetta nemmeno la fine della partita e
corregge le stime a ogni passo; su questa idea si basa l'algoritmo più famoso
del campo, il Q-learning. Tutti e tre i metodi riempiono la stessa struttura:
una grande tabella con una casella per ogni stato, o per ogni coppia di stato e
azione, in cui si scrive quanto vale.

La tabella, però, diventa impraticabile appena gli stati possibili sono molti,
e va sostituita da qualcosa che sappia stimare il valore di stati mai visti
prima: reti neurali che stimano quei valori, o direttamente la policy. Il
capitolo sul
{doc}`deep reinforcement learning </DeepReinforcementLearning/overview>` è
dedicato a questo passaggio, e ricostruisce proprio l'agente che ha imparato a
giocare a partire dai pixel. Tutti questi metodi affrontano da angolazioni
diverse una domanda sola: come si impara a decidere quando l'unico maestro è
l'esperienza.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Ci sono tre protagonisti: chi decide (l'agente), il mondo che risponde
  (l'ambiente) e un punteggio che dice quanto è andata bene (la ricompensa).
  L'agente agisce, il mondo cambia e assegna i punti, e il ciclo ricomincia.
- Nessuno dice mai quale fosse la mossa giusta: il punteggio dice *quanto* è
  andata bene, non *che cosa* si doveva fare. Spesso arriva tardi, molte mosse
  dopo quella che lo ha meritato, e capire quale mossa ringraziare è la
  difficoltà centrale.
- Si vuole far crescere il totale da qui alla fine (il ritorno), non il
  punteggio del momento. Di solito i punti lontani contano meno di quelli
  vicini, e nei giochi che non finiscono mai questa è la scelta normale, perché
  senza sconto il totale può non fermarsi su nessun numero.
- A stabilire i punti è chi imposta il problema, non il mondo: numeri scelti
  male insegnano all'agente il comportamento sbagliato.
- Bisogna sempre scegliere fra tornare dove si sa di stare bene e provare
  qualcosa di nuovo (il dilemma del ristorante): un buon agente sceglie quasi
  sempre ciò che conosce, e ogni tanto fa una prova a caso.
- Tre risultati storici: TD-Gammon a backgammon, DQN sui vecchi videogiochi
  Atari, AlphaGo al Go nel 2016.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il RL si regge su tre elementi: un agente che decide, un ambiente che
  risponde, una ricompensa che valuta. Il ciclo azione → nuovo stato +
  ricompensa si ripete.
- A differenza dell'apprendimento supervisionato non ci sono etichette, ma un
  segnale scalare spesso ritardato, da cui nasce il problema dell'assegnazione
  del merito.
- L'obiettivo è massimizzare il ritorno scontato $G_t$, non la ricompensa
  immediata. Il fattore $\gamma$ regola quanto conta il futuro; nei compiti
  continui si sceglie di norma $\gamma < 1$, perché senza sconto la somma può
  non convergere (in alternativa si massimizza la ricompensa media per passo).
- Ogni agente deve bilanciare esplorazione e sfruttamento (per esempio
  con $\varepsilon$-greedy).
- La funzione di ricompensa è una scelta di progetto, non un dato
  dell'ambiente: l'agente ottimizza ciò che è scritto, anche quando differisce
  da ciò che si intendeva. Che ogni scopo stia in un segnale scalare è
  un'ipotesi (la *reward hypothesis*).
- Tappe simbolo: TD-Gammon (backgammon), DQN sui giochi Atari,
  AlphaGo (Go, 2016).
```

`````
