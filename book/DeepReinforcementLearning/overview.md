---
titolo_ricerca: "Deep reinforcement learning: reti che imparano a decidere"
descrizione: "Che cos'è il deep reinforcement learning: una rete al posto della
  tabella, da Atari ad AlphaGo, e il prezzo di un addestramento instabile."
---
# Deep Reinforcement Learning

```{image} ../figures/aperture/deep-reinforcement-learning.png
:class: pt-apertura only-light
:width: 100%
:alt: Un muro di mattoncini con un tunnel scavato su un lato, la pallina che rimbalza dietro il muro e la racchetta in basso.
```

```{image} ../figures/aperture/deep-reinforcement-learning-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un muro di mattoncini con un tunnel scavato su un lato, la pallina che rimbalza dietro il muro e la racchetta in basso.
```

Nel 2013 DeepMind, un laboratorio londinese allora poco noto, pubblica un
risultato che sembra poco più di un passatempo e che si rivelerà uno
spartiacque. Una rete neurale impara a giocare a *Breakout*, il classico gioco
dei mattoncini dell'Atari 2600, guardando soltanto i pixel dello schermo e il
punteggio: nessuno le ha spiegato le regole, né che cosa siano la pallina e la
racchetta. Due anni dopo DeepMind riprende lo stesso metodo con una rete più
grande, qualche accorgimento in più e un addestramento cinque volte più lungo.
La rete che ne esce non si limita a giocare bene: scopre da sola la tattica di
scavare un tunnel su un lato del muro, così che la pallina rimbalzi dietro i
mattoni. Il punteggio non conteneva alcuna indicazione di questa tattica.

L'aggettivo *deep* del titolo, cioè «profondo», è quello che si usa per le reti
formate da molti strati sovrapposti, le reti del {doc}`capitolo sul deep
learning </DeepLearning/overview>`. Nel **deep reinforcement learning** (o deep
RL) una rete di questo tipo prende il posto della tabella in cui, nel
{doc}`capitolo sul reinforcement learning </ReinforcementLearning/overview>`,
l'agente registrava i valori: una riga per ogni situazione e, in ciascuna
riga, un valore per ogni mossa possibile in quella situazione.

## Quando la tabella diventa impossibile

In un labirinto di cento caselle una tabella funziona benissimo: bastano cento
righe, che stanno tutte su un foglio. Il caso cambia del tutto se l'agente
gioca guardando lo schermo, come farebbe una persona.

`````{tab} Elementare

La tabella del labirinto era un elenco con una riga per ogni casella, e in ogni
riga un voto per ciascuna mossa. Davanti allo schermo di un televisore
servirebbe invece una riga per ogni schermata che il gioco può mostrare.

La {doc}`sezione sugli MDP </ReinforcementLearning/mdp-valore>` ha già contato
le schermate possibili: con una griglia di 84 quadretti per lato e 256
sfumature di grigio per ogni quadretto, il loro numero ha quasi
diciassettemila cifre. Per confronto, gli atomi dell'universo sono un 1 seguito
da ottanta zeri. Anche se ogni atomo tenesse un registro da un miliardo di
righe, l'elenco resterebbe quasi tutto da scrivere.

C'è poi il problema dei dati. Per scrivere il voto di una riga bisogna aver
incontrato quella schermata almeno una volta durante il gioco, e basta che la
pallina si sposti di un quadretto perché la schermata sia diversa, con una sua
riga da riempire. Chi giocasse otto ore al giorno per cinquant'anni, a sessanta
schermate al secondo, vedrebbe scorrere una trentina di miliardi di schermate:
abbastanza per riempire soltanto una parte trascurabile dell'elenco.

In definitiva, [l'idea di dare un voto a ogni mossa resta valida; l'elenco
invece non funziona]{.pt-matita}: non si potrebbe né scrivere né riempire
giocando.

`````

`````{tab} Superiore

Nell'esperimento originale ogni fotogramma di gioco è ridotto a $84\times84$
pixel con $256$ livelli di grigio, e ammette quindi $256^{7056}$ configurazioni
distinte: è il numero di quasi diciassettemila cifre già incontrato nella
{doc}`sezione sugli MDP </ReinforcementLearning/mdp-valore>`. Lo stato fornito
alla rete, tuttavia, era una pila di quattro fotogrammi consecutivi,
perché da un'immagine ferma non si ricava il movimento; ne segue che

$$
|\mathcal{S}| = 256^{\,4\times 84\times 84} = 256^{28224},
$$

un numero di quasi sessantottomila cifre, da confrontare con i $\sim 10^{80}$
atomi dell'universo osservabile. Una $Q$-table richiederebbe una cella per ogni
coppia formata da uno stato $s$ e un'azione $a$, e non esisteranno mai né la
memoria per contenerla né i dati per visitare tutte le coppie. [Il problema,
quindi, riguarda la rappresentazione e non l'algoritmo]{.pt-matita}:
l'enumerazione esplicita degli stati non è praticabile su spazi di questa
dimensione.

`````

## L'idea: una rete al posto della tabella

Se il valore di ogni schermata non si può *elencare*, [lo si calcola sul
momento con una funzione che generalizza]{.pt-matita}, cioè che sa dare un
valore anche a una schermata mai vista, perché questa somiglia a schermate già
viste. In altri termini, schermate simili ricevono valori simili. Per le
immagini la scelta naturale è una rete convoluzionale, il tipo di rete
progettato apposta per elaborarle. La rete riceve i pixel e restituisce il
valore $Q(s,a)$ di ciascuna azione ({numref}`fig-drl-pixel-to-q`).

```{figure} ../figures/drl-pixel-to-q.svg
:name: fig-drl-pixel-to-q
:alt: I pixel dello schermo di gioco entrano in una rete neurale convoluzionale che produce un valore Q per ogni azione possibile; l'azione col valore più alto viene scelta.
:width: 90%

Dai pixel alla decisione. La rete riceve lo schermo grezzo e, con un solo
passaggio, restituisce il valore $Q(s,a)$ di ciascuna azione $a$ nella
situazione $s$, cioè quanto conviene eseguirla in quella situazione; si
sceglie l'azione con il valore più alto.
```

`````{tab} Elementare

Al posto dell'elenco con una riga per ogni immagine addestriamo un "occhio
esperto", che guarda lo schermo e sul momento dà un voto a ciascuna mossa
possibile ("vai a sinistra: 3", "resta fermo: 1", "vai a destra: 8"). Poi si
sceglie la mossa con il voto più alto. Questo occhio ha visto molte partite, e
sa dare un voto sensato anche a una schermata mai vista prima, perché quella
schermata somiglia ad altre che conosce; l'elenco, al contrario, sapeva
soltanto ricordare le schermate già incontrate.

L'occhio impara giocando. Dà un voto a una mossa, la esegue e guarda che cosa
succede: il voto giusto per quella mossa si ottiene sommando i punti arrivati
subito e il voto più alto che l'occhio dà a una mossa nella schermata comparsa
dopo. Questo secondo voto non si conta per intero, perché riguarda punti ancora
da venire, e la quota con cui si conta si stabilisce una volta per tutte.

Supponiamo, ad esempio, che l'occhio abbia dato 8 a "vai a destra". Si esegue
la mossa: arriva 1 punto, e nella schermata che compare la mossa migliore
riceve 5. Se quel 5 si conta al novanta per cento, il voto giusto era
1 + 4,5 = 5,5, e l'8 era troppo ottimista di due punti e mezzo. Questi due
punti e mezzo sono l'errore, e l'occhio si corregge per ridurlo.

Gli errori grandi pesano più che in proporzione, perché contano con il loro
quadrato (un errore doppio pesa quattro volte), e quindi l'occhio li corregge
per primi. Oltre una certa misura, però, un errore conta soltanto in
proporzione alla sua grandezza, così che un unico voto molto sbagliato non
trascini con sé tutti gli altri. L'occhio, poi, non si corregge dopo ogni
singolo errore: si corregge sulla media degli errori di molte mosse giocate.

Infine, per il voto della schermata successiva l'occhio non interroga sé stesso
com'è adesso, ma una propria copia di qualche tempo prima, messa da parte e
lasciata com'era.

Esiste anche una seconda strada: invece di dare un voto a ogni mossa e
scegliere quella con il voto più alto, si allena direttamente la mano che
sceglie, spingendola verso le mosse che nelle partite hanno portato più punti.

`````

`````{tab} Superiore

Parametrizziamo la funzione valore con una rete di pesi $\theta$, che
indichiamo con $Q(s,a;\theta)$, e addestriamo la rete minimizzando lo scarto
quadratico dal *target* di Bellman:

$$
\mathcal{L}(\theta) = \mathbb{E}\Big[\big(r + \gamma \max_{a'} Q(s',a';\theta^{-})
- Q(s,a;\theta)\big)^2\Big] ,
$$

dove $r$ è la ricompensa ottenuta, $\gamma \in [0,1)$ il fattore di sconto,
$s'$ lo stato successivo e $\theta^{-}$ i pesi di una copia "congelata" della
rete. Questo è l'algoritmo **Deep Q-Network** (DQN). Mnih e colleghi, nella
loro implementazione, troncano lo scarto all'intervallo $[-1,1]$ nel calcolo
del gradiente (*clipping*): la perdita resta quadratica per scarti di modulo
minore dell'unità e diventa lineare oltre, il che equivale alla perdita di
Huber.

In alternativa si può parametrizzare direttamente la *policy*
$\pi_\theta(a\mid s)$ e ottimizzarla per salita del gradiente della ricompensa
attesa, con i metodi detti a gradiente di policy (*policy gradient*).

`````

## La svolta: da Atari a AlphaGo

```{figure} ../figures/dqn-atari-2015.svg
:name: fig-dqn-atari
:alt: "Ciclo di DQN: i pixel dello schermo del gioco entrano in una rete che stima il valore Q di ciascuna azione possibile; si sceglie l'azione col valore più alto, l'emulatore la esegue e restituisce la ricompensa. La transizione appena vissuta non viene usata subito: un percorso tratteggiato la porta in un blocco a parte, la memoria delle esperienze, da cui si ripescano a caso i ricordi con cui si addestra la rete."
:width: 100%

Dai pixel all'azione, senza nulla nel mezzo. Alla rete non si dice che cosa
siano una navicella o un mattoncino: riceve lo schermo grezzo, come lo vede una
persona.
```

La memoria di replay (*experience replay*), che compare nella
{numref}`fig-dqn-atari`, è uno dei due accorgimenti che rendono stabile
l'intero metodo, e la {doc}`sezione su DQN <dqn>` la descrive per esteso. In
sintesi, se la rete si addestra sui fotogrammi nell'ordine in cui arrivano,
riceve esempi consecutivi e quindi quasi identici fra loro. Estratti a caso
dalla memoria, gli esempi si rimescolano, e la rete torna a vedere situazioni
diverse l'una dall'altra.

Il lavoro del 2013, *Playing Atari with Deep Reinforcement Learning* (Mnih e
colleghi), diventa nel 2015 un articolo su *Nature*, *Human-level control
through deep reinforcement learning*. Nell'articolo un'unica architettura,
senza adattamenti specifici per i singoli giochi, raggiunge su 49 titoli Atari
un livello paragonabile a quello di un collaudatore umano professionista, e in
ventinove di essi supera il 75% del punteggio umano. Ci riesce avendo come
guida soltanto lo schermo e un punteggio povero di indicazioni, che nei giochi
Atari arriva solo di tanto in tanto e non spiega mai perché è arrivato.

L'anno dopo arriva il risultato che raggiunge il grande pubblico. L'articolo su
*Nature* del gennaio 2016 (Silver e colleghi) presenta AlphaGo e la sua
vittoria per 5 a 0 sul campione europeo Fan Hui. Due mesi più tardi, a Seul,
una versione migliorata dello stesso programma batte per 4 a 1 Lee Sedol, uno
dei più forti giocatori al mondo. Il Go, un gioco con più configurazioni che
atomi nell'universo, era stato a lungo considerato fuori dalla portata delle
macchine, e con questi risultati il deep RL smette di essere una curiosità da
laboratorio.

AlphaGo affianca alle sue reti neurali una *ricerca ad albero Monte Carlo*
(MCTS, dall'inglese *Monte Carlo tree search*), che prima di ogni mossa esplora
le continuazioni più promettenti della partita; la {doc}`sezione su MCTS e
AlphaGo <mcts-alphago>` la sviluppa per intero.

## Il prezzo: un addestramento che balla, e milioni di partite

Nonostante questi successi, il deep RL è notoriamente difficile da addestrare.

`````{tab} Elementare

Le difficoltà principali sono due. La prima è l'instabilità dell'addestramento:
la rete [si corregge inseguendo un numero che calcola lei stessa]{.pt-matita},
e quel numero si sposta a ogni correzione. È come inseguire la tua ombra, che
si sposta ogni volta che ti muovi. Può bastare un piccolo ritocco alla
velocità con cui la rete si corregge perché i suoi voti, invece di assestarsi,
crescano senza fermarsi. Contro questo effetto serve la rete-target, una copia
congelata della rete; la memoria di replay cura un altro difetto, la
somiglianza fra esperienze consecutive.

La seconda difficoltà è la quantità enorme di partite necessaria. L'agente
impara per tentativi, e gliene servono milioni, cioè settimane di gioco. In un
videogioco simulato è accettabile; con un robot vero, che si può rompere, lo è
molto meno.

`````

`````{tab} Superiore

I campioni, tratti da fotogrammi consecutivi, sono fortemente correlati, e il
*target* $r + \gamma \max_{a'} Q(s',a';\theta)$ si sposta
insieme ai pesi che stiamo aggiornando. [La combinazione di approssimazione di
funzione, bootstrapping e apprendimento off-policy è la cosiddetta triade
fatale (*deadly triad*), che può causare la divergenza]{.pt-matita}. DQN ne
contiene gli effetti con due accorgimenti: l’experience replay, che estrae a
caso le transizioni da un buffer di esperienze passate e così le decorrela, e
la rete-target $\theta^{-}$, aggiornata di rado, che stabilizza il bersaglio.

Resta il problema del numero di campioni necessari. La versione di *Nature*,
ad esempio, usava $50$ milioni di passi dell'agente per ciascun titolo, cioè
$200$ milioni di fotogrammi dell'emulatore, poiché ogni azione è ripetuta per
quattro fotogrammi: circa $38$ giorni di gioco. In generale, l'efficienza nei
campioni (*sample efficiency*) è tuttora un problema di ricerca aperto.

`````

## Una libertà in più, un contenimento in più

Ciascuno dei metodi di questo capitolo nasce per rimediare a una fragilità del
precedente, e il rimedio ha quasi sempre la stessa forma: [si concede
all'agente una libertà in più, e subito dopo occorre trovare il modo di
contenerla]{.pt-matita}.

Si comincia da DQN: la libertà in più è la rete al posto della tabella, e a
contenerla sono la memoria di replay e la rete-target, i due accorgimenti che
rendono molto meno probabile la divergenza della rete.

Con il passo successivo si cambia famiglia di metodi. Invece di stimare il
valore di ogni azione e scegliere la migliore, si impara direttamente la
policy, cioè la regola che dice che cosa fare: sono i metodi a **gradiente di
policy**. In questi metodi la policy prende il nome di attore, e di solito le
si affianca un critico che ne giudica le mosse una per una (REINFORCE, nella
sua forma più semplice, ne fa a meno). La famiglia arriva fino a PPO, uno
degli algoritmi più usati, progettato per mantenere ogni aggiornamento vicino
alla policy da cui è partito.

Una rete di policy orienta anche la ricerca ad albero di AlphaGo, suggerendo
quali mosse esplorare: nella versione del 2016 questa rete è addestrata sulle
partite umane, e il gradiente di policy ne affina una copia. Dalla stessa
famiglia viene la fase finale dell'addestramento degli assistenti
conversazionali, quella che li avvicina alle risposte preferite dalle persone.

I gradienti di policy tornano utili subito dopo, nel controllo continuo. Con un
braccio robotico o uno sterzo l'azione è una quantità da dosare, non una
scelta fra le poche voci di un menu, e il metodo di DQN, che sceglie l'azione
di valore più alto fra quelle possibili, non si applica più.

I metodi successivi affrontano tutti lo stesso problema, cioè il costo della
raccolta di esperienza. Nel RL basato su modello l'agente prova le mosse su un
proprio modello dell'ambiente prima di eseguirle nel mondo reale; il rischio è
che questo modello non sia del tutto affidabile. L’imitazione evita i
tentativi e gli errori osservando qualcuno che sa già svolgere il compito, e
vedremo perché questo non basta.

L’offline RL impara da un archivio di esperienze raccolte da altri, senza mai
agire in prima persona. È l'unica strada quando sbagliare è pericoloso, in
terapia intensiva come al volante, ma impone all'agente di diffidare di tutto
ciò che l'archivio non contiene.

Il reinforcement learning gerarchico affianca alle mosse elementari le
*opzioni*, pezzi di comportamento che si richiamano per nome e si riutilizzano
per obiettivi diversi. Quando sono adatte al compito, le opzioni riducono
l'esperienza necessaria per imparare; un'opzione, però, una volta avviata
segue il proprio percorso, e può oltrepassare la scorciatoia che l'agente,
procedendo una mossa alla volta, avrebbe trovato.

L'ultimo ostacolo riguarda l'esplorazione e la ricompensa: che cosa fare quando
la ricompensa arriva così di rado che l'agente non ha nulla da inseguire, e che
cosa succede quando l'agente ottimizza *troppo* bene una ricompensa scritta
male. Questa seconda insidia prende il nome di *reward hacking*, e collega il
deep RL al {doc}`problema dell'allineamento
</AIResponsabile/allineamento-e-governance>`, trattato nel capitolo sull'AI
responsabile.
